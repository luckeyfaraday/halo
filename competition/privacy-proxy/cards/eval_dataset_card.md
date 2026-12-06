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
  - evaluation
---

# Galerna Anon Evaluation Dataset

Evaluation slices used to benchmark **Galerna Anon 1.0 8B** (`galerna/galerna-anon-1.0-8b`) trained with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition** (`ft-mistral` track).

- **Team:** Galerna
- **Model:** [`galerna/galerna-anon-1.0-8b`](https://huggingface.co/galerna/galerna-anon-1.0-8b)
- **Training dataset:** [`galerna/galerna-anon-training`](https://huggingface.co/datasets/galerna/galerna-anon-training)
- **Writeup:** [https://huggingface.co/spaces/galerna/galerna-anon-writeup](https://huggingface.co/spaces/galerna/galerna-anon-writeup)
- **License:** Apache-2.0

## Slices (1,490 synthetic documents total)

All rows are 100% synthetic (zero real client documents, zero real PII) and disjoint from `galerna/galerna-anon-training`.

| File | Rows | Description | Generator |
|---|---:|---|---|
| `heldout-biz-es.jsonl` | 250 | Held-out Spanish business layouts (credit note, dispute, NDA/DPA, finiquito) with OCR noise | `galerna-synthetic-coref-v1` (seed offset 1000) |
| `adversarial-nonpii.jsonl` | 150 | PII-free docs & lookalike IDs/citations/amounts testing false-positive over-redaction | `galerna-synthetic-coref-v1` (seed offset 2000) |
| `fresh.jsonl` | 250 | Unseen ES/EN/bilingual templates from disjoint name/company/ID banks | `eval/gen_fresh.py` (seed offset 3000) |
| `ood-unstructured-es-en.jsonl` | 200 | Unstructured ES/EN/mixed emails, contracts, HR, legal, support & OCR notes | `openai:gpt-4o-mini-2024-07-18` |
| `round2-challenge.jsonl` | 160 | Coreference & format stress cases (`title_only`, `shared_surname`, `quoted_thread`, etc.) | `datagen/build_round2.py` |
| `round3-challenge.jsonl` | 180 | Long docs, US IDs, dummy templates, comma-inverted long names, literal escapes | `datagen/build_round3.py` |
| `round4-challenge.jsonl` | 180 | Parenthesized CIFs, dummy fields, single-line escaped, mixed language, chat signatures | `datagen/build_round4.py` |
| `messy-dev.jsonl` | 120 | Realistic messy Spanish/bilingual legal, accounting, WhatsApp & voice-note scenarios | `openai:gpt-6.1-terra` |

The 7 gated slices (`heldout-biz-es` through `round4-challenge`) total **1,370 documents**. Fresh unseen items can also be generated on demand with zero API calls via `python3 competition/privacy-proxy/eval/gen_fresh.py --seed <N> --n 250`.

## Running the evaluation

```bash
python3 competition/privacy-proxy/eval/run_multiseed.py \
  --model galerna/galerna-anon-1.0-8b \
  --eval-repo galerna/galerna-anon-eval \
  --gen-seeds 0,1,2 --temperature 0.2
```
