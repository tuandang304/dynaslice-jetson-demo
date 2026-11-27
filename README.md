# DynaSlice Jetson Demo (`Qwen/Qwen2.5-3B @ 2.5 read bits`)

Batch-1 greedy LLM decode engine and interactive web demo console for **DynaSlice** (`dynaslice_v2_222_lagr`, seed 0) running on **NVIDIA Jetson Orin Nano Super**.

- Packed dynamic bit-plane body (`0 / 2 / 4 / 6` read bits per channel selected at runtime via `prologue_ds_k` + `gemv_cm_k<0>`)
- FP16 embedding, RMSNorms, and tied LM head
- Entire single-token decode step captured inside **1 CUDA Graph** (`sm_87`)
- Zero-dependency Python HTTP + SSE web interface (`web/server.py`) with automatic **Live Jetson CUDA** ↔ **Simulation / Replay** mode detection

---

## Measured Results (Jetson Orin Nano Super)

Board: **NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super**, `NV Power Mode: MAXN_SUPER 2`, `sudo jetson_clocks`, CUDA 13.2 (`torch 2.12+cu132`, `transformers 5.22.1`), quantized off-device on Tesla T4 (`64×512` WikiText-2 train, `calib_hash: 3d186c9e66d75e26`).

| Metric | Value |
|---|---:|
| Decode throughput (benchmark, KV depth ~512) | **18.53 tok/s** (`53.97 ms/tok`, IQR `0.129 ms`) |
| Energy per token (whole-board `VDD_IN`) | **0.8516 J/token** (`15.78 W`) |
| Smoke test (128 new tokens) | **21.16 tok/s**, **0.8027 J/token** (`16.98 W`) |
| Body read bits / weight (metered) | **2.4279 bits/w** (budget `2.50`) |
| Stored bits / body weight (planes + scales + metadata) | **4.643 bits/w** |
| Peak GPU alloc / Process peak RSS / Board DRAM | **2.29 GB** / **4,916 MB** / **5,664 MB** |
| Cold load time (weights + kernels + CUDA graph) | **37.2 s** |
| Greedy / Teacher-forced argmax agreement vs PyTorch ref | **32/32** / **33/33** (`0/123,620` depth mismatches) |

### Downstream Quality (Greedy, 256 new tokens, 3 calibration seeds)

| Model | GSM8K (300 items) | HumanEval (164 items) |
|---|---:|---:|
| **Qwen2.5-3B DynaSlice@2.5** (mean ± SD, 3 seeds) | **65.22 ± 2.41%** | **34.55 ± 2.88%** |
| Qwen2.5-3B FP16 | 74.00% | 35.98% |

---

## Project Structure

```text
.
├── start.sh                       # Unified launcher (auto-activates Jetson venv if present)
├── dynaslice/                     # Core CUDA inference engine & verified benchmarks
│   ├── __init__.py                # Package exports (load, generate, Model, ctx_limit)
│   ├── engine.py                  # Batch-1 CUDA decode engine & bit-plane metering
│   ├── kernels.cu                 # Custom sm_87 CUDA kernels (prologue_ds_k, gemv_cm_k, attn_k)
│   ├── runner.py                  # CLI & Python API (load / generate / tegrastats)
│   ├── bundle_manifest.json       # Quantizer telemetry, Jetson bench results & SHA-256 manifest
│   └── smoke.json                 # Verified smoke-test output & telemetry
├── web/                           # Zero-dependency Web Demo Console (VI / EN)
│   ├── server.py                  # Python stdlib HTTP + SSE token streaming server
│   └── static/
│       ├── index.html             # 4-tab console: Studio, Benchmarks, Visualizer, Deploy
│       ├── styles.css             # Offline-ready dark hardware telemetry theme
│       └── app.js                 # SSE streaming, live sparkline, SVG charts & 128-ch simulator
└── weights/                       # Heavy model & tokenizer files (gitignored)
    ├── .gitkeep
    └── README.md                  # Required files transfer checklist & SHA-256 hashes
```

---

## Model Weights (Excluded from Git)

Heavy checkpoints are gitignored. Before running **Live CUDA inference** on another machine, place the following files into `weights/` (see [`weights/README.md`](weights/README.md) for exact SHA-256 hashes):

1. **`body.pt` (~1.61 GB)** — Custom DynaSlice quantized transformer body (must be transferred manually; not available on HuggingFace).
2. **`dense.pt` (~623 MB)** — FP16 embedding, RMSNorms, and tied LM head for `Qwen/Qwen2.5-3B`.
3. **Config & Tokenizer files (~15 MB total)** — `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` (from the bundle or `Qwen/Qwen2.5-3B` on HuggingFace).

Without these weights or a CUDA GPU, the Web UI still launches cleanly in **Simulation / Replay Mode** using verified data from `dynaslice/smoke.json` and `dynaslice/bundle_manifest.json`.

---

## Quick Start

### 1. Launch Web Demo UI

```bash
# On Jetson Orin Nano (auto-activates ~/.cache/dynaslice-venv and preloads CUDA Graph)
sudo jetson_clocks   # optional: lock clocks to match measured benchmarks
./start.sh --host 0.0.0.0 --port 8080 --preload

# On a laptop / dev machine (automatically runs in Simulation Mode)
./start.sh --port 8080
```

Open `http://127.0.0.1:8080` (or `http://<jetson-ip>:8080` from another device on the same LAN).

### 2. Run CLI Directly (Jetson)

```bash
source ~/.cache/dynaslice-venv/bin/activate
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST=8.7
python3 dynaslice/runner.py \
  --weights-dir ./weights \
  --decoder top_p --temperature 0.7 --top-p 0.9 --repetition-penalty 1.1 \
  --prompt "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Answer:" \
  --max-new-tokens 128 --stop "Question:"
```

### 3. Python API

```python
from dynaslice import load, generate

model = load("./weights")
text, stats = generate(
    model,
    prompt,
    max_new_tokens=128,
    decoder="top_p",          # greedy | top_p | top_k | min_p | temperature
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.1,
    on_token=print,
)
```

---

## Decoding Strategies & Technical Notes

- **Supported Decoders (all reusing the single-token CUDA Graph)**:
  - `greedy`: On-GPU `argmax` inside the CUDA Graph (zero extra overhead, 100% deterministic benchmark baseline).
  - `top_p` (Nucleus), `top_k`, `min_p`, `temperature`: Sample directly from the CUDA Graph's output `eng.logits` on GPU and feed the sampled token back into `eng.tok` before the next graph replay — zero changes required to `kernels.cu` or `engine.py`.
  - All decoders support optional `repetition_penalty` (`>= 1.0`) and reproducible `seed`.
  - *(Note: Multi-beam search is not used because the engine keeps a single Batch-1 KV cache inside the CUDA graph.)*
- **Base Model**: `Qwen/Qwen2.5-3B` is a pretrained base model, not an instruct/chat model. The Web UI provides prompt templates (`Math Q&A`, `Python Code`, `Few-Shot Q&A`, and `Raw Base`).
- **Context Cap**: `prompt + new_tokens <= max_ctx` (**1,408 tokens** cap determined by the GQA attention kernel's 48 KB shared memory limit).
- **First Start**: Compiles `dynaslice/kernels.cu` via PyTorch `load_inline` and caches the extension under `~/.cache/torch_extensions`.
