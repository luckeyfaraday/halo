# G1: Ministral 3 8B vs 3B base models (no fine-tuning)

Run 2026-12-02 on Modal, one H100 80GB, Halo `hopper-1.3.0` image (torch 2.11.0+cu130, transformers 5.24.1).
App `ap-soiUPaIfM4EJXy4NyuTrJE`, 03:18–03:41 UTC (about 23 min for both models).

```
modal run --detach competition/privacy-proxy/modal_app.py::g1_compare \
    --limit 250 --dataset-dir /mnt/halo/data/v1 --batch-size 32
python3 competition/privacy-proxy/eval/summarize_g1.py --dataset-dir <data/v1> \
    --model ministral3_8b=results/g1_ministral3_8b_preds.jsonl \
    --model ministral3_3b=results/g1_ministral3_3b_preds.jsonl --output-json results/g1_summary.json
```

Models: `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `mistralai/Ministral-3-3B-Instruct-2512-BF16`.
Data: the contamination-checked `data/v1` slices, first 250 rows each: heldout-biz-es 250, adversarial-nonpii 150, fresh 250 (650 items per model).
Greedy decoding, gen seed 0, max 2048 new tokens.

## Results

Item leak = at least one gold mention or structured ID left in clear (a malformed output counts as leaking when the item has PII).
PII recall = gold mentions protected / all gold mentions. Precision = placeholders aligned to a gold mention / all placeholders emitted.
Vault valid = parses, valid JSON, bijective vault. Latency = batch wall time / 32 items on the H100 (throughput, not single-request latency).

| Model | Slice | Item leak | Hard-ID leak | PII recall | Precision | Parse valid | Vault valid | Round-trip clean | Mean reward | p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 8B | overall | 77.5% | 7.7% | 0.627 | 0.788 | 98.2% | 72.3% | 95.4% | 0.177 | 1003 / 2150 |
| 8B | heldout-biz-es | 100% | 13.2% | 0.682 | 0.939 | 99.6% | 93.6% | 99.2% | 0.137 | 762 / 2333 |
| 8B | adversarial-nonpii | 30.7% | 0.0% | 0.765 | 0.457 | 100% | 65.3% | 100% | 0.324 | 262 / 876 |
| 8B | fresh | 83.2% | 6.8% | 0.548 | 0.662 | 95.6% | 55.2% | 88.8% | 0.130 | 1358 / 2086 |
| 3B | overall | 74.5% | 18.9% | 0.431 | 0.853 | 80.9% | 30.5% | 76.2% | 0.085 | 623 / 1831 |
| 3B | heldout-biz-es | 100% | 39.2% | 0.314 | 0.919 | 72.0% | 32.4% | 67.6% | 0.065 | 606 / 2034 |
| 3B | adversarial-nonpii | 20.0% | 1.3% | 0.780 | 0.366 | 97.3% | 30.0% | 97.3% | 0.218 | 266 / 1146 |
| 3B | fresh | 81.6% | 9.2% | 0.558 | 0.905 | 80.0% | 28.8% | 72.0% | 0.025 | 625 / 1033 |

PII-free documents given placeholders anyway (over-redaction): 8B 51% / 3B 87% on adversarial-nonpii, 8B 0% / 3B 16% on fresh.
Most common hard gates for 8B: non-PII length drift (355/650: the base model rewrites and pads the document), critical-identifier leak (253), invalid placeholder token (134).

## Pick: 8B

8B is ahead wherever it matters for the proxy: on the target Spanish business slice it protects 68% of mentions against 31%, leaks a hard ID in 13% of items against 39%, and produces a valid reversible vault 94% of the time against 32%. Overall mean reward is twice the 3B's (0.177 vs 0.085). The 3B's only wins are about 1.6x higher throughput and a lower adversarial item-leak rate, which it gets by over-redacting PII-free documents (87%). Neither base model is usable as a proxy untuned (every held-out item leaks at least one mention, clean-proxy rate 4% / 2.5%), so this is a choice of which base to fine-tune.

## Caveats

- Transformers warns that the Ministral tokenizer loads with an incorrect pre-tokenizer regex unless `fix_mistral_regex=True`. Halo 1.3.0 does not set it either, so eval and training tokenize the same way; both models were affected equally.
- Single generation seed, greedy; no confidence intervals.
- Latency is H100 batch throughput, not laptop single-request latency.
