---
license: apache-2.0
task_categories:
  - text-generation
  - token-classification
language:
  - es
  - en
tags:
  - halo
  - whitecircle-halo-competition
  - privacy
  - pii
  - anonymization
  - sft
  - grpo
---

# Galerna Anon Training Dataset

Full training dataset used to post-train **Galerna Anon 1.0 8B** (`galerna/galerna-anon-1.0-8b`) with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition** (`ft-mistral` track).

- **Team:** Galerna
- **Model:** [`galerna/galerna-anon-1.0-8b`](https://huggingface.co/galerna/galerna-anon-1.0-8b)
- **Eval dataset:** [`galerna/galerna-anon-eval`](https://huggingface.co/datasets/galerna/galerna-anon-eval)
- **Writeup:** [https://huggingface.co/spaces/galerna/galerna-anon-writeup](https://huggingface.co/spaces/galerna/galerna-anon-writeup)
- **License:** Apache-2.0 (see third-party general-retention credits below)

## Files & Composition

Every privacy-proxy row is 100% synthetic (zero real client documents, zero real PII) and carries full provenance (`id`, `language`, `domain`, `source`, `generator_model`, `seed`).

| Path | Rows | Role | Provenance |
|---|---:|---|---|
| `sft/sft_train_v1.jsonl` | 23,129 | Stage 1 LoRA SFT | 8,500 structured ES business docs + 2,500 adversarial non-PII (`galerna-synthetic-coref-v1`), 8,250 unstructured ES/EN/mixed (`nebius: deepseek-ai/DeepSeek-V4.1-Flash-1017`), 1,668 unstructured (`claude-opus-5.5`), 411 unstructured (`codex`), 1,800 general-capability retention |
| `grpo/grpo_prompts_v1.jsonl` | 2,400 | Stage 2 Offline GRPO Round 1 prompts | Targeted comma-inverted names, unstructured ES/EN, dense OCR structured, adversarial retention |
| `grpo/grpo_prompts_v5.jsonl` | 2,400 | Stage 2 Offline GRPO Round 5 prompts | 1,000 targeted (`nicknames_diminutives`, `first_name_only`, `dob_varied`, `informal_rural_address`) + 1,400 replay mix |

## Third-Party General-Retention Subsets (1,800 rows in `sft_train_v1.jsonl`)

To prevent catastrophic forgetting or proxy-tag bleeding on non-proxy prompts, `sft_train_v1.jsonl` includes 1,800 general-capability rows sampled from:
- `HuggingFaceH4/ultrachat_200k` — 900 rows (MIT)
- `OpenAssistant/oasst2` (Spanish subset) — 650 rows (Apache-2.0)
- `CohereForAI/aya_dataset` (Spanish subset) — 250 rows (Apache-2.0)

## Contamination Controls

All training files are checked against every evaluation slice in `galerna/galerna-anon-eval` using 8-word and 13-word shingle overlap (`competition/privacy-proxy/eval/contamination.py`). Zero overlap with `fresh`, `round2-challenge`, `round3-challenge`, `round4-challenge`, and `messy-dev`.
