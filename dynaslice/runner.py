#!/usr/bin/env python3
"""DynaSlice CLI and Python inference runner for NVIDIA Jetson Orin Nano.

Packed DynaSlice weights + custom CUDA batch-1 decode engine (one CUDA graph per token).

CLI:
    python3 dynaslice/runner.py --weights-dir ./weights --prompt "..." --max-new-tokens 128

Python API:
    from dynaslice import load, generate
    model = load("./weights")
    text, stats = generate(model, prompt, max_new_tokens=128, on_token=print_piece)

Notes:
- Greedy decoding only (GPU argmax). Batch size 1.
- Context length = prompt + generated tokens <= max_ctx (capped by the attention kernel's
  48 KB shared memory limit: 1,408 tokens for Qwen/Qwen2.5-3B).
- Expected files in weights_dir: body.pt (packed DynaSlice body), dense.pt (FP16 embedding,
  norms, tied LM head), config.json, generation_config.json, and tokenizer files.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Set, Tuple

ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENGINE_DIR.parent
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "weights"

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))


class Tegrastats:
    """Whole-board power (VDD_IN, watts) sampled by tegrastats; silently empty if unavailable."""

    def __init__(self, interval_ms: int = 100):
        self.interval_ms = interval_ms
        self.samples: list[float] = []
        self._proc: Optional[subprocess.Popen[str]] = None
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            match = re.search(r"VDD_IN\s+(\d+)mW", line)
            if match:
                self.samples.append(float(match.group(1)) / 1000.0)

    def __enter__(self) -> "Tegrastats":
        try:
            has_sudo = subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0
            prefix = ["sudo", "-n"] if has_sudo else []
            self._proc = subprocess.Popen(
                prefix + ["tegrastats", "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        except OSError:
            self._proc = None
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()
            if self._thread is not None:
                self._thread.join(timeout=2)


class _NullMeter:
    samples: list[float] = []

    def __enter__(self) -> "_NullMeter":
        return self

    def __exit__(self, *exc: Any) -> None:
        pass


class Model:
    """Loaded DynaSlice engine, tokenizer, config, EOS ids, and context cap."""

    def __init__(self, eng: Any, tok: Any, cfg: Any, eos: Set[int], max_ctx: int):
        self.eng = eng
        self.tok = tok
        self.cfg = cfg
        self.eos = eos
        self.max_ctx = max_ctx


def resolve_weights_dir(weights_dir: Optional[Path | str] = None) -> Path:
    """Resolve model weights directory (explicit arg -> repo/weights -> dynaslice/)."""
    if weights_dir is not None:
        return Path(weights_dir).resolve()
    for candidate in (DEFAULT_WEIGHTS_DIR, ENGINE_DIR):
        if any((candidate / f).exists() for f in ("body.pt", "dense.pt", "config.json")):
            return candidate.resolve()
    return DEFAULT_WEIGHTS_DIR.resolve()


def ctx_limit(cfg: Any) -> int:
    """Longest context the attention kernel can launch under the 48 KB shared memory limit.

    Shared memory requirement: 4 * grp * (head_dim + Lmax) bytes <= 48 KB
    (equals 1,408 tokens for Qwen/Qwen2.5-3B).
    """
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    grp = cfg.num_attention_heads // cfg.num_key_value_heads
    return 48 * 1024 // (4 * grp) - head_dim


def load(
    weights_dir: Optional[Path | str] = None,
    max_ctx: Optional[int] = None,
    *,
    bundle_dir: Optional[Path | str] = None,
) -> Model:
    """Load model weights onto GPU, build/cache CUDA kernels, and capture the decode CUDA graph."""
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from engine import PROJS, Engine

    target_dir = resolve_weights_dir(weights_dir if weights_dir is not None else bundle_dir)
    cfg = AutoConfig.from_pretrained(str(target_dir))
    lim = ctx_limit(cfg)
    resolved_max_ctx = min(max_ctx or lim, lim)
    tok = AutoTokenizer.from_pretrained(str(target_dir))

    dense = torch.load(target_dir / "dense.pt", map_location="cuda")
    # Load body on CPU first so Engine packs each projection onto GPU (matches benchmark path)
    body = torch.load(target_dir / "body.pt")
    lm_head_w = dense.get("lm_head.weight", dense["model.embed_tokens.weight"])
    head_spec = {"kind": "f16", "W": lm_head_w, "M": lm_head_w.shape[0], "D": lm_head_w.shape[1]}

    eng = Engine(cfg, dense, body["layers"], head_spec, resolved_max_ctx)
    del body

    projs = [layer[p] for layer in eng.layers for p in PROJS]
    eng.stored_bits = 8.0 * sum(p.stored_bytes() for p in projs) / sum(p.M * p.D for p in projs)
    eng.capture()

    gen_cfg_path = target_dir / "generation_config.json"
    gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.exists() else {}
    eos_raw = gen_cfg.get("eos_token_id", tok.eos_token_id)
    eos = set(eos_raw if isinstance(eos_raw, list) else [eos_raw]) - {None}
    return Model(eng, tok, cfg, eos, resolved_max_ctx)


def generate(
    model: Model,
    prompt: str,
    max_new_tokens: int = 128,
    on_token: Optional[Callable[[str], Any]] = None,
    stop: Optional[Iterable[str]] = None,
    power: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """Run batch-1 greedy decoding. Streams incremental text pieces to on_token(piece)."""
    import torch

    eng = model.eng
    stop_list = list(stop) if stop else None
    ids = model.tok(prompt, return_tensors=None)["input_ids"]
    n_new = min(max_new_tokens, model.max_ctx - len(ids))
    assert n_new > 0, f"prompt of {len(ids)} tokens leaves no room in max_ctx={model.max_ctx}"

    eng.reset(0)
    torch.cuda.synchronize()
    t0 = time.time()
    for tok_id in ids[:-1]:  # token-by-token prefill through the captured CUDA graph
        eng.tok.fill_(tok_id)
        eng.replay()
    eng.tok.fill_(ids[-1])
    torch.cuda.synchronize()
    t_prefill = time.time() - t0

    eng.meter.zero_()  # meter only generated decode tokens
    out_ids: list[int] = []
    text = ""
    meter_ctx: Any = Tegrastats() if power else _NullMeter()
    with meter_ctx as ts:
        t1 = time.time()
        for _ in range(n_new):
            eng.replay()
            tok_id = int(eng.tok)  # syncs stream; graph already wrote next input token
            if tok_id in model.eos:
                break
            out_ids.append(tok_id)
            decoded = model.tok.decode(out_ids, skip_special_tokens=True)
            piece, text = decoded[len(text):], decoded
            if on_token is not None:
                on_token(piece)
            if stop_list and any(s in text for s in stop_list):
                break
        torch.cuda.synchronize()
        t_dec = time.time() - t1

    n_tok = max(len(out_ids), 1)
    metered = eng.metered(n_tok)
    samples = getattr(ts, "samples", None) or []
    median_w = sorted(samples)[len(samples) // 2] if samples else None

    stats: Dict[str, Any] = {
        "prompt_tokens": len(ids),
        "new_tokens": len(out_ids),
        "prefill_s": round(t_prefill, 3),
        "decode_tok_s": round(len(out_ids) / t_dec, 2) if out_ids else None,
        "body_read_bits_per_w": round(metered["body_read_bits_per_w"], 4),
        "all_read_bits_per_w": round(metered["all_read_bits_per_w"], 4),
        "stored_bits_per_body_w": round(eng.stored_bits, 3),
        "vdd_in_w": round(median_w, 2) if median_w else None,
        "j_per_tok": round(median_w * t_dec / n_tok, 4) if median_w else None,
        "gpu_peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "max_ctx": model.max_ctx,
        "process_peak_rss_MB": _vmhwm_mb(),
        "system_used_MB": _sys_used_mb(),
    }
    return text, stats


def _sys_used_mb() -> Optional[int]:
    """Whole-board DRAM usage in MB (CPU and GPU share unified DRAM on Jetson/Tegra)."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            mem = {line.split(":")[0]: int(line.split()[1]) for line in fh}
        return (mem["MemTotal"] - mem["MemAvailable"]) // 1024
    except OSError:
        return None


def _vmhwm_mb() -> Optional[int]:
    """Peak resident set size (VmHWM) of the current process in MB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            return next((int(line.split()[1]) // 1024 for line in fh if line.startswith("VmHWM")), None)
    except OSError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="DynaSlice greedy decode CLI runner")
    ap.add_argument("--prompt", required=True, help="Input prompt text")
    ap.add_argument("--weights-dir", type=Path, default=None, help="Directory holding body.pt, dense.pt, and tokenizer")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-ctx", type=int, default=None, help="Override max_ctx (capped by kernel limit 1408)")
    ap.add_argument("--stop", action="append", help="Stop once this string appears (repeatable)")
    ap.add_argument("--no-power", action="store_true", help="Skip tegrastats power sampling")
    ap.add_argument("--json-out", type=Path, help="Optional JSON output path for {prompt, text, stats}")
    args = ap.parse_args()

    t0 = time.time()
    model = load(weights_dir=args.weights_dir, max_ctx=args.max_ctx)
    load_s = time.time() - t0

    sys.stdout.write(args.prompt)
    text, stats = generate(
        model,
        args.prompt,
        args.max_new_tokens,
        on_token=lambda piece: (sys.stdout.write(piece), sys.stdout.flush()),
        stop=args.stop,
        power=not args.no_power,
    )
    stats["load_s"] = round(load_s, 1)
    print(f"\n\n[stats] {json.dumps(stats)}", flush=True)
    if args.json_out:
        args.json_out.write_text(
            json.dumps({"prompt": args.prompt, "text": text, "stats": stats}, indent=1),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
