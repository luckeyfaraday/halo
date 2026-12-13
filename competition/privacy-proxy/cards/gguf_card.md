---
base_model: galerna/galerna-anon-1.0-8b
tags:
- gguf
- llama.cpp
- ministral
- privacy
- pii
- anonymization
---

# Galerna Anon 1.0 8B — GGUF

We trained [Galerna Anon 1.0 8B](https://huggingface.co/galerna/galerna-anon-1.0-8b) with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition** (`ft-mistral`). The [project writeup](https://huggingface.co/spaces/galerna/galerna-anon-writeup) describes training and evaluation of the source model.

Text-only GGUF builds of **Galerna Anon 1.0 8B** (`galerna/galerna-anon-1.0-8b`, Ministral 3 8B + Stage 1 SFT + Round 5 GRPO), converted with `llama.cpp` (`convert_hf_to_gguf.py`, vision tower dropped) and plain-quantised with `llama-quantize`.

## Files

| Quant | Filename | Size (GB) | Size (GiB) | Notes |
|---|---|---:|---:|---|
| Q8_0 | `galerna-anon-1.0-8b-Q8_0.gguf` | 9.03 | 8.41 | Highest fidelity; ~10.3 GB with 8k f16 KV cache |
| Q5_K_M | `galerna-anon-1.0-8b-Q5_K_M.gguf` | 6.06 | 5.64 | Suggested default from 12 GB; ~7.3 GB with 8k f16 KV cache |
| Q4_K_M | `galerna-anon-1.0-8b-Q4_K_M.gguf` | 5.20 | 4.84 | Smallest footprint; ~6.4 GB with 8k f16 KV cache |

## Quality

Parity check on 200 held-out documents (all 7 gated slices), run through the same shipped proxy and outbound guard as the BF16 model (`T=0.2`, `seed=0`, NVIDIA A10G):

| Model | Clean proxy | Round-trip | Leaks after guard | Decode (A10G, single stream) |
|---|---:|---:|---:|---:|
| BF16 (seed 0 / 3-seed mean) | 93.50% / 94.00% | 99.50% | 0 | — |
| Q8_0 | 94.50% | 99.50% | 0 | 50.8 tok/s |
| Q5_K_M | 94.50% | 99.50% | 0 | 69.7 tok/s |
| Q4_K_M | 93.00% | 99.00% | 0 | 78.1 tok/s |

Q4_K_M fits an 8 GB GPU at 8k context; Q5_K_M is the better choice from 12 GB. Full details: [writeup, Section 4.7](https://huggingface.co/spaces/galerna/galerna-anon-writeup).

## Chat Template

The embedded `tokenizer.chat_template` matches `galerna/galerna-anon-1.0-8b` (`chat_template.jinja`) byte-for-byte.

**Important:** Always pass the fixed `PRIVACY_PROXY_SYSTEM_PROMPT` as the `system` message. Ministral 3's default chat template injects the current calendar date whenever no system message is supplied.

## Usage

### llama.cpp (`llama-server`)

```bash
llama-server -m galerna-anon-1.0-8b-Q5_K_M.gguf -c 8192 -ngl 99 --host 127.0.0.1 --port 8080
```

### Ollama

```dockerfile
FROM ./galerna-anon-1.0-8b-Q5_K_M.gguf
PARAMETER num_ctx 8192
PARAMETER temperature 0
```

```bash
ollama create galerna-anon-1.0-8b -f Modelfile
```
