---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
tags:
  - halo
  - whitecircle-halo-competition
  - privacy
  - pii
  - anonymization
  - spanish
  - bilingual
  - lora
  - grpo
  - ministral-3
language:
  - es
  - en
pipeline_tag: text-generation
---

# Galerna Anon 1.0 8B

**Galerna Anon 1.0 8B** is a local round-trip privacy proxy post-trained with [Halo](https://github.com/whitecircle/halo) on [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) for the **White Circle Halo Competition** (`ft-mistral` track).

- **Team:** Galerna
- **Writeup & Round-trip demo:** [https://huggingface.co/spaces/galerna/galerna-anon-writeup](https://huggingface.co/spaces/galerna/galerna-anon-writeup) ([Round-trip demo](https://huggingface.co/spaces/galerna/galerna-anon-writeup/resolve/main/demo.html))
- **Laptop builds (GGUF):** [`galerna/galerna-anon-1.0-8b-GGUF`](https://huggingface.co/galerna/galerna-anon-1.0-8b-GGUF) (`Q8_0` / `Q5_K_M` / `Q4_K_M`; all 0 leaks on a 200-document parity check, see writeup Section 4.7)
- **Training dataset:** [`galerna/galerna-anon-training`](https://huggingface.co/datasets/galerna/galerna-anon-training)
- **Evaluation dataset:** [`galerna/galerna-anon-eval`](https://huggingface.co/datasets/galerna/galerna-anon-eval)
- **Agent trajectories:** [`galerna/galerna-anon-development-traces`](https://huggingface.co/datasets/galerna/galerna-anon-development-traces)
- **License:** Apache-2.0 (inherits base model license)

**Main benchmark results.** On our 1,420-document Spanish/English business evaluation (3 seeds, `T=0.2`), **Galerna Anon 1.0 8B** (`R5-s2`, `checkpoint-150`, behind our deterministic proxy and outbound guard) reaches **94.88% ± 0.15% clean proxy** with **0.0 readable leaks**, **0.0 blocked documents**, and **99.70% ± 0.04% round-trip restoration**. Under the same shipped proxy, base `Ministral-3-8B` scores `13.36%` zero-shot and `11.69%` 5-shot, and four real PII tools score `1.06%–14.86%`. In live end-to-end tests with `gpt-6.1-terra`, it restores **180/180** business tasks (`530/530` entity answers, `24/24` coreference challenges) with **0** outbound leaks. On messy, informal prose the gap is real: strict clean rate drops to **25.56% ± 1.27%** on OpenAI `messy-dev`, **14.72% ± 0.48%** on Google-generated messy text, and **4.45% ± 0.48%** on Mistral-generated messy text, with leaks on 51%–57% of documents driven mostly by informal or rural addresses. On 30 independent human-written Spanish stress texts, it leaks **0** person names and ties our rules-plus-GLiNER production redactor on covered leaks (**100 vs 100**), restores fewer answers (**24/30 vs 29/30**), blocks **2/30** texts, and merges more distinct people (**8 vs 2**), while winning on cross-mention entity linking (**16/92** multi-form entities split vs **68/98**).

## What it does

Galerna Anon replaces sensitive PII in Spanish, English, and bilingual business documents with coreference-consistent typed placeholders (`[PERSON_1]`, `[COMPANY_1]`, `[TAX_ID_1]`, `[IBAN_1]`, etc.) and emits a local reversible JSON vault inside `<anonymized>...</anonymized>` and `<vault>...</vault>` tags.

1. The local model anonymizes the prompt and builds a local JSON vault. Detection can miss identifying details.
2. Deterministic proxy grounding, unambiguous Spanish/English nickname and name-variant linking (`proxy/names.py`, `proxy/name_variants.py`, `enable_name_variants=True`), an anti-merge check (`proxy/anti_merge.py`, `enable_anti_merge=True`) that splits mismatched person spans and restores missing vault entries, and a fail-closed outbound guard (`proxy/outbound_guard.py`) verify zero readable leaks before any frontier API call.
3. The frontier model (e.g., `gpt-6.1-terra`) answers using the indexed placeholders.
4. A deterministic agreement-aware de-anonymizer restores the real entities locally.

## Claude Code and Codex

The separate Galerna Anon client can use the 8B GGUF model locally through Ollama or llama-server. In a proxied session it masks prompts and tool output, then restores names in replies and file writes. Its optional Model Context Protocol (MCP) server exposes file masking, restoration, placeholder metadata and status. Registering MCP alone does not intercept requests.

The [deployment walkthrough](https://huggingface.co/spaces/galerna/galerna-anon-writeup) includes a [Claude Code replay](https://huggingface.co/spaces/galerna/galerna-anon-writeup/resolve/main/claude-session.mp4). The replay uses the lightweight GLiNER mode with fictional records. The 8B results below come from separate evaluations.

## Training summary (Halo 1.3.0)

Shipped weights: **Round 5 Seed-2 (`R5-s2`, `checkpoint-150`)**, merged in BF16 onto `mistralai/Ministral-3-8B-Instruct-2512-BF16`.

- **Stage 1 — LoRA SFT (Halo 1.3.0 on Modal 1× H100):** 2 epochs over 23,129 rows (`sft_train_v1.jsonl`, including 1,800 general-retention rows), LoRA `r=64`, `alpha=128` on `language_model` projections only (Pixtral vision tower frozen), `lr=1e-4` cosine, `packing=true`, `max_length=4096`.
- **Stage 2 — Offline GRPO Round 1 (`checkpoint-203`, Halo 1.3.0 on HF Jobs 1× RTX 6000 PRO):** DAPO loss, `quantile_norm`, `kl_beta=0.02`, `lr=5e-6`, fixing comma-inverted signature splitting.
- **Stage 2 — Offline GRPO Round 5 Seed-2 (`checkpoint-150`, Halo 1.3.0 on HF Jobs 1× RTX 6000 PRO):** Reset to merged Round 1, `kl_beta=0.02`, frozen Round 4 deterministic reward with sub-perfect tie anchoring, selected by checkpoint sweep at step 150 before the step 300→450 long-document degeneration phase transition.

## Usage (merged BF16)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

model_id = "galerna/galerna-anon-1.0-8b"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto"
)
```

*Always pass the fixed date-free `PRIVACY_PROXY_SYSTEM_PROMPT` from `competition/privacy-proxy/proxy/prompts.py` with `add_special_tokens=False` (single-BOS), and run behind `prepare_proxy_output` + `guard_outbound` (`enable_name_variants=True` and `enable_anti_merge=True` by default, `enable_gliner_guard=False`).*

## Headline & robustness results

### Main 3-seed eval (`n=1,420/seed`) vs. 5-shot base and real PII tools (current shipped proxy)

| System | Clean proxy (1,420) | Round-trip clean | Leaks (before / after guard) | Blocked | `messy-dev` (120) |
|---|---:|---:|---:|---:|---:|
| Base `Ministral-3-8B` (0-shot, 3 seeds, under current proxy) | 13.36% ± 0.23% | 44.58% | 537.0 / 204.3 | 715.3 | 0.00% |
| Base `Ministral-3-8B` (5-shot, 1 seed, under current proxy) | 11.69% | 47.54% | 424 / 112 | 711 | 0.00% |
| Microsoft Presidio | 1.06% | 100.00% | 1,053 / 838 | 0 | 0.00% |
| GLiNER (standalone) | 14.86% | 99.86% | 941 / 787 | 0 | 0.00% |
| OpenMed privacy filter | 7.82% | 99.65% | 1,132 / 1,070 | 0 | 0.00% |
| Anonimizador (GLiNER + rules) | 12.46% | 100.00% | 762 / 740 | 0 | 1.67% |
| **Galerna Anon 1.0 8B (`R5-s2`, 3 seeds)** | **94.88% ± 0.15%** | **99.70% ± 0.04%** | **0.0 / 0.0** | **0.0** | **25.56% ± 1.27%** |

- **Entity linking on 1,420 docs:** `99.8%` honorific+surname (`1,507/1,510`), `100.0%` nickname/short-form (`63/63`), `100.0%` shared-surname separation (`46/46`, `0` merged) vs `0.5%–12.8%` honorific+surname for real PII tools after our pipeline.
- **General capability check (`n=20`):** `19/20` (`0` spurious tags) vs base `20/20`.
- **Live round-trip (`gpt-6.1-terra`):** `180/180` exact tasks, `530/530` entity answers, `900/900` slots, `24/24` coreference challenges, `0` outbound leaks.
- **Cross-generator messy text (3 seeds, `n=120` each):** `25.56% ± 1.27%` clean on OpenAI `gpt-6.1-terra` (`messy-dev`), `14.72% ± 0.48%` on Google `gemini-3.8-flash`, `4.45% ± 0.48%` on Mistral `mistral-large-2512` (leaks on `51%–57%` of docs across all three; round-trip `94.7%` / `93.3%` / `83.9%`; base scores `0.00%` clean on all three).
- **30 independent human-written Spanish stress texts (aggregate only):** **0** person names reach the cloud (`26` Tier 1 leaks with `0` DNI/NIF/NIE/CIF/IBAN/phone/email vs `97` Tier 2 context leaks, `123` total). Ties our Anonimizador (GLiNER+rules) on covered leaks (`100 vs 100`), restores fewer answers (`24/30 vs 29/30`), blocks `2/30` (`0/30` for Anonimizador), merges more distinct people (`8 vs 2`), and wins on cross-mention linking (`16/92` multi-form entities split vs `68/98`).
- **Guard defaults:** `enable_name_variants=True` and `enable_anti_merge=True` (both on by default) leave all 3-seed 1,420-doc numbers unchanged (`0.00` delta across 4,260 runs) and cut human-text `PERSON` leaks `3 → 0` and merged people `15 → 8` (caveat: developed while inspecting those 30 texts, pending confirmation on a fresh sealed batch). `enable_gliner_guard=False` was rejected (`−5.07 pp` on 1,420 docs for `0` extra synthetic catches).
- **External public benchmarks (R5-s2 3 seeds vs base 1 seed, current shipped proxy):**
  - `galerna/spanish-business-pii-bench` (600 docs, our own public in-domain bench): `86.7%` entity recall vs `58.1%` base, `45.9%` fully-clean docs vs `5.0%`, `94.7%` round-trip vs `89.7%`, `0` leaks on `1,776` structured IDs; weak spots are letterhead cities (`60.1%`) and all-caps company names (`74.2%`, below base's `88.6%`).
  - `bigbio/meddocan` (250 clinical records, out of domain): `PERSON` (`99.8%`), `EMAIL` (`100.0%`), `PHONE` (`100.0%`), and `DOB` (`98.8%`) transfer well, and the anti-merge check fixed a split `Nombre:` / `Apellidos:` form-header vault bug, lifting round-trip restore from `6.67% → 99.07%` (base `0.80% → 87.60%`).
  - `joelito/mapa` ES (265 EU legal passages, out of domain): low recall (`20.4%` vs `66.2%` base) with higher strict `clean_proxy` (`57.6%` vs `25.3%`) and round-trip (`98.1%` vs `78.1%`) — a policy mismatch (our proxy keeps public case-law names and EU courts verbatim), not a win.

## Limitations

- **Messy prose and informal addresses:** On unseen messy text across three model labs, leaks occur on `51%–57%` of documents (`25.56%` / `14.72%` / `4.45%` strict clean), driven mostly by informal, rural, and landmark addresses (`78/82` Tier 1 leaks on `messy-dev`).
- **Human-written stress texts:** On 30 human-written Spanish texts, Galerna Anon leaks `0` person names and ties GLiNER+rules on covered leaks (`100 vs 100`), restores fewer answers (`24/30 vs 29/30`), blocks `2/30`, and merges more distinct people (`8 vs 2`), while splitting far fewer multi-form entities (`16/92 vs 68/98`).
- **Letterhead cities & all-caps companies:** On our public Spanish business PII bench, standalone letterhead cities (`60.1%`) and all-caps company names (`74.2%`, below base's `88.6%`) remain weak spots.
- **Length and deployment:** Trained on synthetic ES/EN business documents up to ~2,500 chars; very long dense tables (>4k tokens) can hit generation limits and fail closed via the outbound guard. Always run behind the deterministic proxy repair, anti-merge check, and outbound guard in production; do not rely on raw LLM output alone.
