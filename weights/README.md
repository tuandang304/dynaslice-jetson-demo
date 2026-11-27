# Model Weights & Tokenizer Directory (`weights/`)

Heavy model checkpoints and tokenizer files are excluded from Git via `.gitignore`.
To run **live CUDA inference** on another machine (e.g. NVIDIA Jetson Orin Nano Super), copy the files below into this `weights/` directory.

## Required Files Checklist

| File | Approx. Size | Required? | Source | Expected SHA-256 |
|---|---:|---|---|---|
| `body.pt` | ~1.61 GB | **Mandatory** | Transfer directly from quantizer / Jetson bundle (custom DynaSlice quantized weights, **not** on HuggingFace) | `05e80f07508baeeafd7f69273e659248990f7328539bc6750887dc1931cf348d` |
| `dense.pt` | ~623 MB | **Mandatory** | Transfer from Jetson bundle (FP16 `embed_tokens`, RMSNorm weights & tied `lm_head` of `Qwen/Qwen2.5-3B`) | `d7a368c68c5f15ceb5b16fd638230cf6a924e27f4abaa4fad2c6f5781e28f664` |
| `config.json` | ~0.7 KB | **Mandatory** | Transfer from bundle or download from `Qwen/Qwen2.5-3B` | `27467e2fc311a7656c09a43ae9c3d408211e1f212bbddbc93c8596a06423826f` |
| `generation_config.json` | ~0.2 KB | Recommended | Transfer from bundle or download from `Qwen/Qwen2.5-3B` | `8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8` |
| `tokenizer.json` | ~11 MB | **Mandatory** | Transfer from bundle or download from `Qwen/Qwen2.5-3B` | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| `tokenizer_config.json` | ~7 KB | **Mandatory** | Transfer from bundle or download from `Qwen/Qwen2.5-3B` | `c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9` |
| `vocab.json` | ~2.8 MB | **Mandatory** | Transfer from bundle or download from `Qwen/Qwen2.5-3B` | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |
| `merges.txt` | ~1.7 MB | **Mandatory** | Transfer from bundle or download from `Qwen/Qwen2.5-3B` | `599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3` |

## Verify Integrity After Copying

```bash
cd weights
sha256sum body.pt dense.pt config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt
```

Compare against `dynaslice/bundle_manifest.json`.
