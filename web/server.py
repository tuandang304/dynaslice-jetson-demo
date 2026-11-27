#!/usr/bin/env python3
"""DynaSlice Edge LLM Demo Web Server.

Zero-dependency Python standard library HTTP + SSE server:
- Connects directly to `dynaslice/runner.py` (`load()` and `generate(..., on_token=...)`)
  when running on NVIDIA Jetson Orin Nano with the complete model weights + CUDA PyTorch venv.
- Automatically falls back to an honest Simulation / Replay Mode grounded in
  `dynaslice/smoke.json` and `dynaslice/bundle_manifest.json` when CUDA or heavy model weights
  (`dense.pt`, tokenizer, config) are absent on the current host.

Usage:
    ./start.sh --port 8080
    python3 web/server.py --weights-dir ./weights --host 0.0.0.0 --port 8080 --preload
    python3 web/server.py --simulate --port 8080
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import mimetypes
import platform
import queue
import random
import re
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
REPO_ROOT = WEB_DIR.parent
DEFAULT_ENGINE_DIR = REPO_ROOT / "dynaslice"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "weights"

ENGINE_REQUIRED_FILES = ["runner.py", "engine.py", "kernels.cu"]
WEIGHTS_REQUIRED_FILES = ["body.pt", "dense.pt", "config.json", "tokenizer.json"]
SUPPORTED_DECODERS = ("greedy", "top_p", "top_k", "temperature", "min_p")

DECODER_SPECS = [
    {
        "id": "greedy",
        "name": "Greedy (Argmax)",
        "desc_vi": "Chọn token có logit cao nhất ngay trên GPU trong CUDA Graph — nhanh nhất, tái lập 100%.",
        "desc_en": "On-GPU argmax inside the CUDA Graph — fastest, 100% deterministic benchmark baseline.",
    },
    {
        "id": "top_p",
        "name": "Top-P (Nucleus)",
        "desc_vi": "Lấy mẫu trong tập nhỏ nhất các token có tổng xác suất tích lũy ≥ p (tùy chọn kèm Top-K & Temperature).",
        "desc_en": "Samples from the smallest token set whose cumulative probability ≥ p (with optional Top-K & Temperature).",
    },
    {
        "id": "top_k",
        "name": "Top-K",
        "desc_vi": "Chỉ giữ K token có xác suất cao nhất rồi lấy mẫu theo Temperature — rất nhẹ trên Jetson.",
        "desc_en": "Keeps only the top K logits before softmax sampling — ultra-low overhead on Jetson.",
    },
    {
        "id": "min_p",
        "name": "Min-P",
        "desc_vi": "Lọc động các token có xác suất ≥ min_p × p_max, tự thích nghi theo độ tự tin của mô hình.",
        "desc_en": "Dynamically keeps tokens with prob ≥ min_p × p_max, adapting to model confidence.",
    },
    {
        "id": "temperature",
        "name": "Temperature",
        "desc_vi": "Chia toàn bộ logits cho Temperature T rồi lấy mẫu multinomial trên toàn từ điển.",
        "desc_en": "Scales full vocabulary logits by Temperature T and samples via multinomial.",
    },
]

# Published quality evaluation table (greedy, 256 new tokens, 3 calibration seeds)
QUALITY_BENCHMARKS = {
    "protocol": "Greedy decoding, 256 max new tokens, 3 calibration seeds (bundle is seed 0)",
    "tasks": [
        {
            "id": "gsm8k",
            "name": "GSM8K",
            "items": 300,
            "category": "Math Reasoning",
            "dynaslice_mean": 65.22,
            "dynaslice_sd": 2.41,
            "fp16": 74.00,
            "unit": "%",
        },
        {
            "id": "humaneval",
            "name": "HumanEval",
            "items": 164,
            "category": "Python Code Generation",
            "dynaslice_mean": 34.55,
            "dynaslice_sd": 2.88,
            "fp16": 35.98,
            "unit": "%",
        },
    ],
}

HARDWARE_PROFILE = {
    "board": "NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super",
    "short_board": "Jetson Orin Nano Super",
    "arch": "Ampere sm_87",
    "power_mode": "NV Power Mode: MAXN_SUPER 2",
    "clocks": "Locked via sudo jetson_clocks (gdm stopped during bench)",
    "software": "venv ~/.cache/dynaslice-venv (torch 2.12+cu132, transformers 5.22.1, CUDA 13.2)",
    "dram_total_MB": 8192,
    "max_ctx": 1408,
    "smem_limit_KB": 48,
    "decoding": "Batch-1 CUDA Graph (Greedy / Top-P / Top-K / Min-P / Temperature)",
    "model_note": (
        "Qwen/Qwen2.5-3B is a base model (not instruct-tuned). "
        "Prompt templates or few-shot wrappers are recommended for Q&A."
    ),
}

PRESETS = [
    {
        "id": "smoke_natalia",
        "label_vi": "Smoke Test: Natalia Clips (Đã kiểm chứng)",
        "label_en": "Smoke Test: Natalia Clips (Verified)",
        "category": "math",
        "template_mode": "math_qa",
        "verified": True,
        "input": (
            "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
            "clips in May. How many clips did Natalia sell altogether in April and May?"
        ),
        "max_new_tokens": 128,
        "stop": ["[Question]", "Question:"],
    },
    {
        "id": "gsm8k_bakery",
        "label_vi": "GSM8K: Tiệm bánh (Toán đố)",
        "label_en": "GSM8K: Bakery Revenue",
        "category": "math",
        "template_mode": "math_qa",
        "verified": False,
        "input": (
            "A bakery makes 240 croissants every morning. They sell 75% of them before noon at "
            "$3 each, and sell the remaining croissants in the afternoon at $2 each. "
            "How much money does the bakery make in total?"
        ),
        "max_new_tokens": 128,
        "stop": ["Question:", "[Question]"],
    },
    {
        "id": "humaneval_close",
        "label_vi": "HumanEval: Python Code",
        "label_en": "HumanEval: Python Code",
        "category": "code",
        "template_mode": "code",
        "verified": False,
        "input": (
            "from typing import List\n\n"
            "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
            "    \"\"\"Check if in given list of numbers, are any two numbers closer to each other\n"
            "    than given threshold.\n"
            "    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n"
            "    False\n"
            "    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n"
            "    True\n"
            "    \"\"\"\n"
        ),
        "max_new_tokens": 128,
        "stop": ["\ndef ", "\nclass ", "\nif __name__"],
    },
    {
        "id": "fewshot_edge",
        "label_vi": "Few-Shot Q&A: Kiến trúc DynaSlice",
        "label_en": "Few-Shot Q&A: Edge Quantization",
        "category": "qa",
        "template_mode": "few_shot",
        "verified": False,
        "input": "Why is single-batch LLM decoding memory-bandwidth bound on edge GPUs like the Jetson Orin Nano?",
        "max_new_tokens": 128,
        "stop": ["\nQuestion:", "\nQ:"],
    },
    {
        "id": "raw_completion",
        "label_vi": "Raw Base: Viết tiếp văn bản kỹ thuật",
        "label_en": "Raw Base: Technical Continuation",
        "category": "raw",
        "template_mode": "raw",
        "verified": False,
        "input": "To reduce DRAM bandwidth during batch-1 autoregressive decoding on embedded GPUs, dynamic bit-plane quantization",
        "max_new_tokens": 96,
        "stop": [],
    },
]


class _UserAbortError(Exception):
    """Raised inside on_token callback to cleanly stop generation mid-stream."""


def _safe_read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    chunks = re.findall(r"\w+|[^\w\s]|\s+", text)
    return max(1, int(round(len(chunks) * 0.62)))


def _tokenize_pieces(text: str) -> List[str]:
    """Split text into realistic BPE-like streaming pieces."""
    raw = re.findall(r"\s*\S+|\s+", text)
    pieces: List[str] = []
    for chunk in raw:
        if len(chunk) > 8 and not chunk.isspace():
            mid = len(chunk) // 2
            pieces.append(chunk[:mid])
            pieces.append(chunk[mid:])
        else:
            pieces.append(chunk)
    return pieces


def _get_local_ips() -> List[str]:
    ips: List[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass
    return ips


class DynaSliceRuntime:
    """Manages either the live Jetson CUDA engine (`dynaslice/runner.py`) or simulation mode."""

    def __init__(
        self,
        engine_dir: Path,
        weights_dir: Path,
        force_simulate: bool = False,
        max_ctx: Optional[int] = None,
    ):
        self.engine_dir = engine_dir.resolve()
        self.weights_dir = weights_dir.resolve()
        self.requested_max_ctx = max_ctx

        self.manifest = _safe_read_json(self.engine_dir / "bundle_manifest.json")
        self.smoke = _safe_read_json(self.engine_dir / "smoke.json")

        self.diagnostics = self._probe_environment()
        self.can_run_live = bool(self.diagnostics["can_run_live"])
        self.mode = "live" if (self.can_run_live and not force_simulate) else "simulation"

        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._abort_event = threading.Event()
        self._generating = False

        self._runner_mod: Any = None
        self._model: Any = None
        self.model_state = "ready" if self.mode == "simulation" else "idle"
        self.load_s: Optional[float] = (
            self.smoke.get("stats", {}).get("load_s") if self.mode == "simulation" else None
        )
        self.load_error: Optional[str] = None
        self.load_started_at: Optional[float] = None
        self.max_ctx: int = int(self.smoke.get("stats", {}).get("max_ctx") or HARDWARE_PROFILE["max_ctx"])

    def _find_weight_file(self, filename: str) -> Optional[Path]:
        for base in (self.weights_dir, self.engine_dir):
            candidate = base / filename
            if candidate.exists():
                return candidate
        return None

    def _probe_environment(self) -> Dict[str, Any]:
        missing_engine = [f for f in ENGINE_REQUIRED_FILES if not (self.engine_dir / f).exists()]
        missing_weights = [f for f in WEIGHTS_REQUIRED_FILES if self._find_weight_file(f) is None]
        missing_files = missing_engine + missing_weights

        torch_ok = False
        torch_version = None
        cuda_ok = False
        gpu_name = None
        transformers_ok = False

        try:
            import torch  # type: ignore

            torch_ok = True
            torch_version = getattr(torch, "__version__", "unknown")
            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            pass

        try:
            import transformers  # noqa: F401  # type: ignore

            transformers_ok = True
        except Exception:
            pass

        reasons: List[str] = []
        if missing_files:
            reasons.append(f"Missing files: {', '.join(missing_files)}")
        if not torch_ok:
            reasons.append("PyTorch not installed in current Python environment")
        elif not cuda_ok:
            reasons.append("CUDA GPU not available")
        if not transformers_ok:
            reasons.append("transformers library not installed")

        return {
            "host_arch": platform.machine(),
            "host_os": f"{platform.system()} {platform.release()}",
            "python_version": platform.python_version(),
            "torch_available": torch_ok,
            "torch_version": torch_version,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "transformers_available": transformers_ok,
            "missing_files": missing_files,
            "reasons": reasons,
            "can_run_live": len(reasons) == 0,
        }

    def get_status(self) -> Dict[str, Any]:
        load_elapsed = None
        if self.model_state == "loading" and self.load_started_at is not None:
            load_elapsed = round(time.time() - self.load_started_at, 1)
        return {
            "mode": self.mode,
            "can_run_live": self.can_run_live,
            "model_state": self.model_state,
            "generating": self._generating,
            "load_s": self.load_s,
            "load_elapsed_s": load_elapsed,
            "load_error": self.load_error,
            "max_ctx": self.max_ctx,
            "engine_dir": str(self.engine_dir),
            "weights_dir": str(self.weights_dir),
            "diagnostics": self.diagnostics,
        }

    def get_project_info(self) -> Dict[str, Any]:
        manifest_files = self.manifest.get("files", {})
        file_inventory = []
        for fname, expected_sha in manifest_files.items():
            # Map legacy manifest name run_demo.py -> dynaslice/runner.py
            lookup_names = [fname] + (["runner.py"] if fname == "run_demo.py" else [])
            found_path: Optional[Path] = None
            for candidate_name in lookup_names:
                for base in (self.weights_dir, self.engine_dir):
                    p = base / candidate_name
                    if p.exists():
                        found_path = p
                        break
                if found_path is not None:
                    break

            display_name = "runner.py (was run_demo.py)" if fname == "run_demo.py" else fname
            location = None
            if found_path is not None:
                try:
                    location = str(found_path.relative_to(REPO_ROOT))
                except ValueError:
                    location = str(found_path)

            file_inventory.append(
                {
                    "name": display_name,
                    "location": location,
                    "sha256": expected_sha,
                    "present": found_path is not None,
                    "size_bytes": found_path.stat().st_size if found_path is not None else None,
                }
            )

        return {
            "model": self.manifest.get("model", "Qwen/Qwen2.5-3B"),
            "method": self.manifest.get("method", "dynaslice_v2_222_lagr"),
            "seed": self.manifest.get("seed", 0),
            "read_bit_budget": self.manifest.get("read_bit_budget", 2.5),
            "stored_bits_per_body_weight": self.manifest.get("stored_bits_per_body_weight", 4.643),
            "measured_body_read_bits_per_w": self.manifest.get("measured_body_read_bits_per_w", 2.4279),
            "quantized_on": self.manifest.get("quantized_on", "Tesla T4"),
            "calibration": self.manifest.get("calibration", "64x512 WikiText-2 train"),
            "calib_hash": self.manifest.get("calib_hash", "3d186c9e66d75e26"),
            "engine_commit": self.manifest.get("engine_commit", "25ae0f405a30f3f5d576dcdf29648a7a3fb92747"),
            "code_hash": self.manifest.get("code_hash", "d838ebd17c"),
            "offdevice_info": self.manifest.get("offdevice_manifest", {}).get("info", {}),
            "offdevice_env": self.manifest.get("offdevice_manifest", {}).get("env", {}),
            "bench": self.manifest.get("bench", {}),
            "smoke": self.smoke or self.manifest.get("smoke", {}),
            "quality": QUALITY_BENCHMARKS,
            "hardware": HARDWARE_PROFILE,
            "files": file_inventory,
            "presets": PRESETS,
            "decoders": DECODER_SPECS,
        }

    def ensure_loaded(self) -> Tuple[bool, Optional[str]]:
        if self.mode == "simulation":
            self.model_state = "ready"
            return True, None
        with self._load_lock:
            if self._model is not None:
                self.model_state = "ready"
                return True, None
            self.model_state = "loading"
            self.load_error = None
            self.load_started_at = time.time()
            try:
                engine_str = str(self.engine_dir)
                if engine_str not in sys.path:
                    sys.path.insert(0, engine_str)
                spec = importlib.util.spec_from_file_location(
                    "dynaslice_runner", str(self.engine_dir / "runner.py")
                )
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"Cannot load runner.py from {self.engine_dir}")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self._runner_mod = mod

                t0 = time.time()
                self._model = mod.load(weights_dir=self.weights_dir, max_ctx=self.requested_max_ctx)
                self.load_s = round(time.time() - t0, 1)
                self.max_ctx = int(self._model.max_ctx)
                self.model_state = "ready"
                return True, None
            except Exception as exc:
                self.model_state = "error"
                self.load_error = f"{type(exc).__name__}: {exc}"
                return False, self.load_error
            finally:
                self.load_started_at = None

    def request_stop(self) -> None:
        self._abort_event.set()

    def stream_generate(
        self,
        prompt: str,
        max_new_tokens: int,
        stop: Optional[List[str]],
        power: bool,
        template_mode: str,
        decode_cfg: Dict[str, Any],
        emit_fn,
    ) -> None:
        if not self._lock.acquire(blocking=False):
            emit_fn("error", {"message": "Engine is busy with another Batch-1 generation. Wait or click Stop."})
            return

        self._generating = True
        self._abort_event.clear()
        try:
            if self.mode == "live":
                self._generate_live(prompt, max_new_tokens, stop, power, decode_cfg, emit_fn)
            else:
                self._generate_simulated(prompt, max_new_tokens, stop, power, template_mode, decode_cfg, emit_fn)
        except Exception as exc:
            emit_fn("error", {"message": f"{type(exc).__name__}: {exc}"})
        finally:
            self._generating = False
            self._abort_event.clear()
            self._lock.release()

    def _generate_live(
        self,
        prompt: str,
        max_new_tokens: int,
        stop: Optional[List[str]],
        power: bool,
        decode_cfg: Dict[str, Any],
        emit_fn,
    ) -> None:
        if self._model is None:
            emit_fn(
                "status",
                {"phase": "loading", "message": "Loading DynaSlice weights, CUDA kernels & CUDA graph (~37s)..."},
            )
            ok, err = self.ensure_loaded()
            if not ok:
                emit_fn("error", {"message": f"Model load failed: {err}"})
                return

        model = self._model
        mod = self._runner_mod
        ids = model.tok(prompt, return_tensors=None)["input_ids"]
        prompt_tokens = len(ids)
        if prompt_tokens >= model.max_ctx:
            emit_fn(
                "error",
                {
                    "message": (
                        f"Prompt has {prompt_tokens} tokens, exceeding max_ctx={model.max_ctx} "
                        "(48 KB attention kernel shared memory cap)."
                    )
                },
            )
            return

        n_new_cap = min(max_new_tokens, model.max_ctx - prompt_tokens)
        emit_fn(
            "status",
            {
                "phase": "prefill",
                "prompt_tokens": prompt_tokens,
                "max_new_tokens": n_new_cap,
                "decoder": decode_cfg["decoder"],
            },
        )

        t_decode_start: Optional[float] = None
        t_last_tok: Optional[float] = None
        tok_count = 0
        pieces: List[str] = []

        def on_token(piece: str) -> None:
            nonlocal t_decode_start, t_last_tok, tok_count
            now = time.time()
            if t_decode_start is None:
                t_decode_start = now
                t_last_tok = now
                emit_fn("status", {"phase": "decoding", "prompt_tokens": prompt_tokens, "decoder": decode_cfg["decoder"]})
            tok_count += 1
            pieces.append(piece)
            elapsed = max(now - t_decode_start, 1e-4)
            dt = max(now - (t_last_tok or now), 1e-4)
            t_last_tok = now
            avg_tps = tok_count / elapsed if tok_count > 1 else 0.0
            inst_tps = 1.0 / dt if tok_count > 1 else avg_tps
            emit_fn(
                "token",
                {
                    "piece": piece,
                    "token_index": tok_count,
                    "elapsed_s": round(elapsed, 3),
                    "avg_tok_s": round(avg_tps, 2),
                    "inst_tok_s": round(min(inst_tps, 120.0), 2),
                },
            )
            if self._abort_event.is_set():
                raise _UserAbortError()

        stopped_by = "eos"
        try:
            text, stats = mod.generate(
                model,
                prompt,
                max_new_tokens=n_new_cap,
                on_token=on_token,
                stop=stop or None,
                power=power,
                decoder=decode_cfg["decoder"],
                temperature=decode_cfg["temperature"],
                top_k=decode_cfg["top_k"],
                top_p=decode_cfg["top_p"],
                min_p=decode_cfg["min_p"],
                repetition_penalty=decode_cfg["repetition_penalty"],
                seed=decode_cfg["seed"],
            )
            if self.load_s is not None:
                stats["load_s"] = self.load_s
            if stop and any(s in text for s in stop):
                stopped_by = "stop_string"
            elif stats.get("new_tokens", 0) >= n_new_cap:
                stopped_by = "max_tokens"
            emit_fn("done", {"text": text, "stats": stats, "stopped_by": stopped_by, "simulated": False})
        except _UserAbortError:
            import torch  # type: ignore

            elapsed = max(time.time() - (t_decode_start or time.time()), 1e-4)
            n = max(tok_count, 1)
            met = model.eng.metered(n)
            partial_stats = {
                "decoder": decode_cfg["decoder"],
                "temperature": None if decode_cfg["decoder"] == "greedy" else decode_cfg["temperature"],
                "top_k": decode_cfg["top_k"] if decode_cfg["decoder"] in ("top_k", "top_p") and decode_cfg["top_k"] > 0 else None,
                "top_p": decode_cfg["top_p"] if decode_cfg["decoder"] == "top_p" else None,
                "min_p": decode_cfg["min_p"] if decode_cfg["decoder"] == "min_p" else None,
                "repetition_penalty": decode_cfg["repetition_penalty"],
                "seed": decode_cfg["seed"] if decode_cfg["decoder"] != "greedy" else None,
                "prompt_tokens": prompt_tokens,
                "new_tokens": tok_count,
                "prefill_s": None,
                "decode_tok_s": round(tok_count / elapsed, 2) if tok_count else None,
                "body_read_bits_per_w": round(met["body_read_bits_per_w"], 4),
                "all_read_bits_per_w": round(met["all_read_bits_per_w"], 4),
                "stored_bits_per_body_w": round(model.eng.stored_bits, 3),
                "vdd_in_w": None,
                "j_per_tok": None,
                "gpu_peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "max_ctx": model.max_ctx,
                "process_peak_rss_MB": mod._vmhwm_mb(),
                "system_used_MB": mod._sys_used_mb(),
                "load_s": self.load_s,
            }
            emit_fn(
                "done",
                {
                    "text": "".join(pieces),
                    "stats": partial_stats,
                    "stopped_by": "user_abort",
                    "simulated": False,
                },
            )

    def _pick_simulated_response(
        self, prompt: str, template_mode: str, decode_cfg: Dict[str, Any]
    ) -> Tuple[str, bool]:
        decoder = decode_cfg["decoder"]
        is_pure_greedy = decoder == "greedy" and float(decode_cfg["repetition_penalty"]) == 1.0
        smoke_prompt = (self.smoke.get("prompt") or "").strip()
        smoke_text = self.smoke.get("text") or ""
        norm_prompt = re.sub(r"\s+", " ", prompt.strip())
        norm_smoke = re.sub(r"\s+", " ", smoke_prompt)

        if smoke_prompt and (norm_prompt == norm_smoke or "Natalia sold clips to 48 of her friends" in prompt):
            if is_pure_greedy:
                return smoke_text, True
            variants = [
                (
                    " In April, Natalia sold 48 clips. In May, she sold half as many: 48 / 2 = 24 clips. "
                    "Adding both months together gives 48 + 24 = 72 clips in total. The answer is 72. [Question]"
                ),
                (
                    " Step 1: April sales = 48 clips. Step 2: May sales = 0.5 * 48 = 24 clips. "
                    "Step 3: Total clips sold across April and May = 48 + 24 = 72. Final answer: 72. [Question]"
                ),
                (
                    " Half of 48 is 24, so Natalia sold 24 clips in May. Altogether, she sold 48 + 24 = 72 clips "
                    "over the two months. Therefore, the answer is 72. [Question]"
                ),
            ]
            seed_val = decode_cfg["seed"] if decode_cfg["seed"] is not None else int(time.time() * 1000)
            pick = random.Random(seed_val + hash(decoder)).choice(variants)
            return pick, False

        p_lower = prompt.lower()
        if "croissants" in p_lower and "240" in p_lower:
            if is_pure_greedy:
                return (
                    " The bakery sells 240 * 75% = 180 croissants before noon at $3 each, earning 180 * $3 = $540. "
                    "There are 240 - 180 = 60 croissants left for the afternoon, earning 60 * $2 = $120. "
                    "In total, the bakery makes $540 + $120 = $660. The answer is 660.\n\nQuestion: Next problem",
                    False,
                )
            return (
                " Morning revenue: 0.75 × 240 = 180 croissants × $3 = $540. "
                "Afternoon revenue: remaining 60 croissants × $2 = $120. "
                "Combined daily total = $540 + $120 = $660. Answer: 660.\n\nQuestion:",
                False,
            )

        if "has_close_elements" in p_lower or template_mode == "code":
            if "has_close_elements" in p_lower:
                if is_pure_greedy:
                    return (
                        "    for idx, elem in enumerate(numbers):\n"
                        "        for idx2, elem2 in enumerate(numbers):\n"
                        "            if idx != idx2:\n"
                        "                distance = abs(elem - elem2)\n"
                        "                if distance < threshold:\n"
                        "                    return True\n\n"
                        "    return False\n",
                        False,
                    )
                return (
                    "    ordered = sorted(numbers)\n"
                    "    for i in range(len(ordered) - 1):\n"
                    "        if ordered[i + 1] - ordered[i] < threshold:\n"
                    "            return True\n"
                    "    return False\n",
                    False,
                )
            return (
                "    result = []\n"
                "    for item in items:\n"
                "        if item is not None:\n"
                "            result.append(item)\n"
                "    return result\n",
                False,
            )

        if "memory-bandwidth bound" in p_lower or "jetson" in p_lower or "dynaslice" in p_lower:
            return (
                " During batch-1 autoregressive decoding, each generated token performs matrix-vector (GEMV) "
                "multiplications across all transformer layers with arithmetic intensity near 1 FLOP/weight. "
                "Consequently, loading weight matrices from unified DRAM dominates latency rather than GPU compute. "
                "DynaSlice mitigates this bottleneck by dynamically selecting 0, 2, 4, or 6 weight bit-planes per "
                "activation channel at runtime, cutting metered body weight reads to ~2.43 bits/weight and sustaining "
                "18.5-21.2 tok/s at ~0.80-0.85 J/token on Jetson Orin Nano Super.\n",
                False,
            )

        if template_mode == "math_qa" or ("question:" in p_lower and "answer:" in p_lower):
            nums = [int(x) for x in re.findall(r"\b\d+\b", prompt)][:4]
            if len(nums) >= 2:
                a, b = nums[0], nums[1]
                return (
                    f" Let's break down the steps from the given values ({a} and {b}). "
                    f"First we identify the intermediate quantity from {a} and {b}, giving {a + b} combined units. "
                    f"Double-checking the arithmetic yields {a + b}. The answer is {a + b}. "
                    f"(Simulated {decoder} decode — connect Jetson Orin Nano CUDA engine for live Qwen2.5-3B weights.)\n",
                    False,
                )
            return (
                " To solve this step by step, we extract the known quantities from the question, "
                "apply the arithmetic relations sequentially, and verify the final result. "
                f"(Simulated {decoder} decode — run on Jetson Orin Nano for live Qwen2.5-3B inference.)\n",
                False,
            )

        return (
            " selectively fetches only the most significant weight bit-planes for low-magnitude activations "
            "while preserving 4-bit and 6-bit precision for heavy-tail outlier channels. On the Jetson Orin Nano Super, "
            "capturing the entire decode step inside a single CUDA graph eliminates kernel-launch overhead and achieves "
            "18.53 tok/s at KV depth 512 with 2.4279 metered body read bits/weight and 0.8516 J/token.",
            False,
        )

    def _generate_simulated(
        self,
        prompt: str,
        max_new_tokens: int,
        stop: Optional[List[str]],
        power: bool,
        template_mode: str,
        decode_cfg: Dict[str, Any],
        emit_fn,
    ) -> None:
        smoke_stats = self.smoke.get("stats", {})
        bench = self.manifest.get("bench", {})
        decoder = decode_cfg["decoder"]
        response_text, is_verified_smoke = self._pick_simulated_response(prompt, template_mode, decode_cfg)

        prompt_tokens = int(smoke_stats.get("prompt_tokens", 42)) if is_verified_smoke else _estimate_tokens(prompt)
        if prompt_tokens >= self.max_ctx:
            emit_fn("error", {"message": f"Prompt (~{prompt_tokens} tokens) exceeds max_ctx={self.max_ctx}."})
            return

        n_new_cap = min(max_new_tokens, self.max_ctx - prompt_tokens)
        emit_fn(
            "status",
            {"phase": "prefill", "prompt_tokens": prompt_tokens, "max_new_tokens": n_new_cap, "decoder": decoder},
        )

        prefill_rate = float(bench.get("prefill_tok_by_tok_s", 26.89))
        measured_prefill_s = (
            float(smoke_stats.get("prefill_s", 1.899))
            if is_verified_smoke
            else round(prompt_tokens / prefill_rate, 3)
        )
        sim_prefill_wait = min(0.55, max(0.18, measured_prefill_s * 0.25))
        for _ in range(max(1, int(sim_prefill_wait / 0.05))):
            if self._abort_event.is_set():
                emit_fn("done", {"text": "", "stats": None, "stopped_by": "user_abort", "simulated": True})
                return
            time.sleep(0.05)

        emit_fn("status", {"phase": "decoding", "prompt_tokens": prompt_tokens, "decoder": decoder})

        depth_ratio = min(1.0, max(0.0, prompt_tokens / 512.0))
        # Sampling decoders incur a tiny (~0.4-1.0 ms/tok) post-graph logit sampling overhead on Jetson
        sampling_overhead_factor = 1.0 if decoder == "greedy" else 0.975
        target_tps = (
            float(smoke_stats.get("decode_tok_s", 21.16))
            if is_verified_smoke
            else (21.16 - depth_ratio * (21.16 - float(bench.get("tok_s", 18.53)))) * sampling_overhead_factor
        )

        pieces = _tokenize_pieces(response_text)
        rng_seed = decode_cfg["seed"] if decode_cfg["seed"] is not None else (42 + len(prompt))
        rng = random.Random(rng_seed)
        acc_text = ""
        emitted_count = 0
        stopped_by = "eos"
        t_start = time.time()
        t_prev = t_start

        for piece in pieces:
            if emitted_count >= n_new_cap:
                stopped_by = "max_tokens"
                break
            if self._abort_event.is_set():
                stopped_by = "user_abort"
                break

            time.sleep((1.0 / target_tps) * rng.uniform(0.86, 1.14))

            now = time.time()
            emitted_count += 1
            acc_text += piece
            elapsed = max(now - t_start, 1e-4)
            dt = max(now - t_prev, 1e-4)
            t_prev = now

            emit_fn(
                "token",
                {
                    "piece": piece,
                    "token_index": emitted_count,
                    "elapsed_s": round(elapsed, 3),
                    "avg_tok_s": round(emitted_count / elapsed, 2),
                    "inst_tok_s": round(1.0 / dt, 2),
                },
            )

            if stop and any(s and s in acc_text for s in stop):
                stopped_by = "stop_string"
                break

        decoder_meta = {
            "decoder": decoder,
            "temperature": None if decoder == "greedy" else decode_cfg["temperature"],
            "top_k": decode_cfg["top_k"] if decoder in ("top_k", "top_p") and decode_cfg["top_k"] > 0 else None,
            "top_p": decode_cfg["top_p"] if decoder == "top_p" else None,
            "min_p": decode_cfg["min_p"] if decoder == "min_p" else None,
            "repetition_penalty": decode_cfg["repetition_penalty"],
            "seed": decode_cfg["seed"] if decoder != "greedy" else None,
        }

        if is_verified_smoke and stopped_by != "user_abort" and not (stop and any(s in acc_text for s in stop)):
            stats = {**decoder_meta, **smoke_stats}
            if not power:
                stats["vdd_in_w"] = None
                stats["j_per_tok"] = None
        else:
            t_dec = max(time.time() - t_start, 1e-4)
            body_bits = round(float(bench.get("body_read_bits_per_w", 2.4279)) + rng.uniform(-0.04, 0.12), 4)
            all_bits = round(body_bits + 1.36, 4)
            vdd_w = round(16.98 - depth_ratio * (16.98 - 15.78) + rng.uniform(-0.25, 0.25), 2) if power else None
            decode_tps = round(emitted_count / t_dec, 2) if emitted_count else None
            j_per_tok = round(vdd_w / decode_tps, 4) if (vdd_w and decode_tps) else None
            stats = {
                **decoder_meta,
                "prompt_tokens": prompt_tokens,
                "new_tokens": emitted_count,
                "prefill_s": measured_prefill_s,
                "decode_tok_s": decode_tps,
                "body_read_bits_per_w": body_bits,
                "all_read_bits_per_w": all_bits,
                "stored_bits_per_body_w": float(self.manifest.get("stored_bits_per_body_weight", 4.643)),
                "vdd_in_w": vdd_w,
                "j_per_tok": j_per_tok,
                "gpu_peak_alloc_GB": float(smoke_stats.get("gpu_peak_alloc_GB", 2.29)),
                "max_ctx": self.max_ctx,
                "process_peak_rss_MB": int(smoke_stats.get("process_peak_rss_MB", 4916)),
                "system_used_MB": int(smoke_stats.get("system_used_MB", 5664)),
                "load_s": float(smoke_stats.get("load_s", 37.2)),
            }

        emit_fn(
            "done",
            {
                "text": acc_text,
                "stats": stats,
                "stopped_by": stopped_by,
                "simulated": True,
                "verified_smoke_replay": is_verified_smoke,
            },
        )


def make_handler(runtime: DynaSliceRuntime):
    class DemoHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if getattr(self, "path", "").startswith("/api/"):
                sys.stderr.write(f"[DynaSlice Web] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, fpath: Path) -> None:
            if not fpath.exists() or not fpath.is_file():
                self._send_json({"error": "Not found"}, status=404)
                return
            mime, _ = mimetypes.guess_type(str(fpath))
            mime = mime or "application/octet-stream"
            if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
                mime = f"{mime}; charset=utf-8"
            data = fpath.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            body = self.rfile.read(min(length, 2_000_000))
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path

            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                candidate = (STATIC_DIR / rel).resolve()
                if STATIC_DIR.resolve() not in candidate.parents and candidate != STATIC_DIR.resolve():
                    self._send_json({"error": "Forbidden"}, status=403)
                    return
                self._send_file(candidate)
                return
            if path == "/api/health":
                self._send_json({"ok": True, "mode": runtime.mode})
                return
            if path == "/api/status":
                self._send_json(runtime.get_status())
                return
            if path == "/api/project-info":
                self._send_json(runtime.get_project_info())
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path

            if path == "/api/model/load":
                ok, err = runtime.ensure_loaded()
                self._send_json({"ok": ok, "error": err, "status": runtime.get_status()}, status=200 if ok else 500)
                return

            if path == "/api/generate/stop":
                runtime.request_stop()
                self._send_json({"ok": True})
                return

            if path == "/api/generate":
                try:
                    req = self._read_json_body()
                except Exception as exc:
                    self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
                    return

                prompt = str(req.get("prompt", ""))
                if not prompt.strip():
                    self._send_json({"error": "Prompt cannot be empty."}, status=400)
                    return

                max_new_tokens = max(1, min(int(req.get("max_new_tokens", 128)), runtime.max_ctx - 1))
                raw_stop = req.get("stop")
                stop: List[str] = []
                if isinstance(raw_stop, list):
                    stop = [str(s) for s in raw_stop if isinstance(s, str) and s != ""]
                elif isinstance(raw_stop, str) and raw_stop:
                    stop = [raw_stop]
                power = bool(req.get("power", True))
                template_mode = str(req.get("template_mode", "raw"))

                decoder = str(req.get("decoder", "greedy")).strip().lower()
                if decoder not in SUPPORTED_DECODERS:
                    self._send_json(
                        {"error": f"Unsupported decoder '{decoder}'. Supported: {', '.join(SUPPORTED_DECODERS)}"},
                        status=400,
                    )
                    return

                raw_seed = req.get("seed")
                parsed_seed: Optional[int] = None
                if raw_seed is not None and str(raw_seed).strip() != "":
                    try:
                        parsed_seed = int(raw_seed)
                    except ValueError:
                        self._send_json({"error": "Seed must be an integer."}, status=400)
                        return

                decode_cfg = {
                    "decoder": decoder,
                    "temperature": max(0.0, min(2.5, float(req.get("temperature", 0.7)))),
                    "top_k": max(0, min(500, int(req.get("top_k", 40)))),
                    "top_p": max(0.05, min(1.0, float(req.get("top_p", 0.9)))),
                    "min_p": max(0.0, min(0.95, float(req.get("min_p", 0.05)))),
                    "repetition_penalty": max(1.0, min(2.0, float(req.get("repetition_penalty", 1.0)))),
                    "seed": parsed_seed,
                }

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-transform")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

                ev_queue: queue.Queue = queue.Queue()

                def emit(event_name: str, data: Dict[str, Any]) -> None:
                    ev_queue.put((event_name, data))

                def worker() -> None:
                    try:
                        runtime.stream_generate(
                            prompt, max_new_tokens, stop, power, template_mode, decode_cfg, emit
                        )
                    finally:
                        ev_queue.put(None)

                threading.Thread(target=worker, daemon=True).start()

                try:
                    while True:
                        try:
                            item = ev_queue.get(timeout=0.5)
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        if item is None:
                            break
                        event_name, payload = item
                        msg = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                        self.wfile.write(msg.encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    runtime.request_stop()
                return

            self._send_json({"error": "Not found"}, status=404)

    return DemoHTTPHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    ap = argparse.ArgumentParser(description="DynaSlice Edge LLM Demo Web Server")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0 for LAN / Jetson access)")
    ap.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    ap.add_argument("--engine-dir", type=Path, default=DEFAULT_ENGINE_DIR, help="Path to dynaslice engine directory")
    ap.add_argument(
        "--weights-dir",
        "--bundle-dir",
        dest="weights_dir",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR,
        help="Path to model weights & tokenizer directory (default: ./weights)",
    )
    ap.add_argument("--max-ctx", type=int, default=None, help="Override max_ctx (capped by kernel limit 1408)")
    ap.add_argument("--preload", action="store_true", help="Preload Jetson CUDA engine before serving requests")
    ap.add_argument("--simulate", action="store_true", help="Force Simulation / Replay mode even if CUDA is present")
    args = ap.parse_args()

    runtime = DynaSliceRuntime(
        engine_dir=args.engine_dir,
        weights_dir=args.weights_dir,
        force_simulate=args.simulate,
        max_ctx=args.max_ctx,
    )

    print("=" * 74)
    print("  DynaSlice Demo Console  |  Qwen/Qwen2.5-3B @ 2.5 read bits")
    print("=" * 74)
    print(f"  Engine dir : {runtime.engine_dir}")
    print(f"  Weights dir: {runtime.weights_dir}")
    print(f"  Mode       : {runtime.mode.upper()}")
    if runtime.mode == "simulation":
        for reason in runtime.diagnostics["reasons"]:
            print(f"    -> {reason}")
        print("  Note: Running Simulation / Replay mode from verified smoke.json & manifest.")
    else:
        print(f"  GPU        : {runtime.diagnostics['gpu_name']} (PyTorch {runtime.diagnostics['torch_version']})")
        if args.preload:
            print("  Preloading model, CUDA kernels & CUDA graph...")
            ok, err = runtime.ensure_loaded()
            if ok:
                print(f"  Engine ready in {runtime.load_s}s (max_ctx={runtime.max_ctx})")
            else:
                print(f"  Preload error: {err}")

    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"  Local URL  : http://127.0.0.1:{args.port}")
    for ip in _get_local_ips():
        print(f"  LAN URL    : http://{ip}:{args.port}")
    print("  Press Ctrl+C to stop.")
    print("=" * 74, flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down DynaSlice Demo Web Server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
