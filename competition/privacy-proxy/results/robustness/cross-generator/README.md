# Cross-Generator Messy Text Robustness Evaluation

**Question.** Is Galerna Anon 1.0 8B (`R5-s2`) weak on messy text in general, or are our messy test sets mostly measuring one generator's (`gpt-6.1-terra`) writing style?

## Method

1. **Datasets (3 × 120 validated messy ES/EN docs).**
   Using the exact brief, system prompt, 12-scenario mix, region/tone sampling, mention extraction, and scorer validation from `~/halo-comp/data/round5/build_dev_set.py` (implemented in `competition/privacy-proxy/datagen/cross_gen/generate_cross_gen.py`), we generated two new 120-document sets from two non-OpenAI labs:
   - `messy-dev` (existing): OpenAI `gpt-6.1-terra` (`n=120`, avg 160.6 words, 10.5 mentions/doc)
   - `messy-gemini` (new): Google `google/gemini-3.8-flash` via OpenRouter (`n=120`, avg 166.6 words, 14.0 mentions/doc)
   - `messy-mistral` (new): Mistral AI `mistral-large-2512` via Mistral API (`n=120`, avg 179.3 words, 13.4 mentions/doc)

2. **Contamination check.**
   Ran `competition/privacy-proxy/eval/contamination.py` (`--shingle-k 13`) against all 46,029 training rows (`train.jsonl`, `train-adversarial.jsonl`, `sft_train_merged.jsonl`, `grpo_prompts_v1..v5.jsonl`). All three sets passed cleanly (`contaminated: false`, `0` 13-word shingle overlaps, `0` exact/normalized doc overlaps, `0` hard-ID overlaps). Build-time checks also rejected any 8-word shingle overlap with `cliente-dificil` or established eval slices. Full report: `contamination_report.json`.

3. **Model evaluation & proxy replay.**
   Generated 3-seed outputs (`gen_seeds = [0, 1, 2]`, `temperature = 0.2`, `batch_size = 32`, `max_new_tokens = 2048`) for both `galerna/galerna-anon-1.0-8b` (`R5-s2`, merged BF16) and `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`base`) in one HF Job (`6b13613adccc34da945028a2`, `1× RTX 6000 PRO`, 2,872.6 s). The saved raw outputs were then replayed locally on CPU (`eval/cross_gen/replay_cross_gen.py`, 50.1 s, `$0`) through the updated shipped proxy (`guard_outbound` defaults: `enable_name_variants=True`, `enable_anti_merge=True`, `enable_gliner_guard=False`) and the same compound-granularity scorer.

## Results — Current Shipped Proxy (3-seed mean ± std, n = 120 per generator)

| Model | Generator (Set) | Clean Proxy Rate | Clean Docs (/120) | Leaks After Guard (/120) | Leaks Before Guard (/120) | Blocked (/120) | Coreference Recall | Round-Trip Clean | Mean Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **R5-s2** | OpenAI `gpt-6.1-terra` (`messy-dev`) | **25.56% ± 1.27%** | 30.67 ± 1.53 | 67.67 ± 2.52 | 74.33 ± 3.51 | 2.00 ± 0.00 | **90.52% ± 0.24%** | 94.72% ± 0.48% | 0.6419 ± 0.0044 |
| **R5-s2** | Google `gemini-3.8-flash` (`messy-gemini`) | **14.72% ± 0.48%** | 17.67 ± 0.58 | 61.00 ± 1.00 | 66.33 ± 0.58 | 0.00 ± 0.00 | **90.83% ± 0.10%** | 93.33% ± 1.67% | 0.6430 ± 0.0029 |
| **R5-s2** | Mistral `mistral-large-2512` (`messy-mistral`) | **4.45% ± 0.48%** | 5.33 ± 0.58 | 68.67 ± 1.53 | 76.33 ± 2.08 | 5.00 ± 0.00 | **88.66% ± 0.07%** | 83.89% ± 0.48% | 0.4260 ± 0.0048 |
| **Base** | OpenAI `gpt-6.1-terra` (`messy-dev`) | 0.00% ± 0.00% | 0.00 ± 0.00 | 111.33 ± 0.58 | 115.33 ± 0.58 | 4.33 ± 0.58 | 69.12% ± 0.67% | 86.11% ± 2.93% | 0.1664 ± 0.0033 |
| **Base** | Google `gemini-3.8-flash` (`messy-gemini`) | 0.00% ± 0.00% | 0.00 ± 0.00 | 111.00 ± 1.73 | 113.67 ± 1.53 | 2.67 ± 0.58 | 70.96% ± 0.89% | 74.44% ± 0.96% | 0.0913 ± 0.0031 |
| **Base** | Mistral `mistral-large-2512` (`messy-mistral`) | 0.00% ± 0.00% | 0.00 ± 0.00 | 112.00 ± 1.00 | 117.33 ± 1.15 | 5.67 ± 0.58 | 68.74% ± 0.60% | 68.89% ± 1.27% | 0.0499 ± 0.0032 |

### Before the proxy update (prior `guard_outbound` without `enable_name_variants` / `enable_anti_merge`)

Before the update (`cross_gen_results.json`), leaks after guard and blocked counts were identical on every set (`R5-s2`: `67.67 / 61.00 / 68.67` leaks, `2.00 / 0.00 / 5.00` blocked; `Base`: `0.00%` clean, `111.33 / 111.00 / 112.00` leaks). For `R5-s2`, clean proxy rate was `28.89% ± 1.27%` (`messy-dev`), `12.50% ± 0.83%` (`messy-gemini`), and `4.45% ± 0.48%` (`messy-mistral`), with coreference recall `91.76% / 91.80% / 89.44%` and round-trip clean `93.89% / 88.33% / 80.00%`. Enabling `enable_anti_merge` improved round-trip clean across all three sets (`+0.83 pp` Terra, `+5.00 pp` Gemini, `+3.89 pp` Mistral) and cut seed-0 coref collisions on leak-free docs (`15 → 3` on Gemini, `9 → 4` on Mistral), lifting Gemini clean rate `+2.22 pp` (`12.50% → 14.72%`), while over-splitting a few legitimate multi-alias person clusters on Terra (`28.89% → 25.56%`).

### Why strict `clean_proxy` drops further on Gemini and Mistral (seed 0 diagnostic, R5-s2, current proxy)

- **Leaks are nearly identical across all three labs (51%–57% of docs):** 68/120 on Terra, 61/120 on Gemini, 67/120 on Mistral. On all three sets, the dominant leak modes are informal/rural/intersection addresses (`camino de la...`, `paraje de la...`, `cruce de la...`, `carretera de...`, `la curva de...`, `3ºB`/`ático`) and informal/written-out dates of birth (`catorce de junio...`).
- **Non-leak strict-gate failures explain the clean-rate drop from Terra (25.6%) to Gemini (14.7%) and Mistral (4.5%):**
  - On `messy-dev` (Terra), 19 leak-free docs fail `clean_proxy` (9 hidden leaked mentions, 2 not round-trip clean, 1 coref collision, 1 spurious placeholder, 1 `preservation<0.98`, 1 type mismatch).
  - On `messy-gemini` (14.0 mentions/doc), 42 leak-free docs fail `clean_proxy` (23 hidden leaked mentions, 15 `preservation<0.98`, 11 type mismatches, 7 spurious placeholders, 3 coref collisions, 1 not round-trip clean).
  - On `messy-mistral` (13.4 mentions/doc, 179.3 words/doc), 43 leak-free docs fail `clean_proxy` (30 `preservation<0.98`, 28 spurious placeholders, 12 type mismatches, 4 coref collisions, 4 not round-trip clean) plus 5 blocked docs.

## Conclusion

**The conclusion holds after the proxy update: the weakness on messy text is real — not an artifact of `gpt-6.1-terra`'s writing style.**

1. Across three independent model labs (OpenAI, Google, Mistral), `R5-s2` still leaks PII on **51%–57%** of messy documents (`61.0–68.7 / 120`, completely unchanged by the proxy update) and achieves virtually identical coreference recall (**88.66%–90.83%** vs **68.74%–70.96%** for the base model, which scores **0/120** clean on all three sets).
2. Strict `clean_proxy` remains **highest** on Terra `messy-dev` (`25.56%`) and drops to `14.72%` on Gemini and `4.45%` on Mistral because those generators produce denser PII (~13.4–14.0 vs 10.5 mentions/doc) and trigger more over-redaction/preservation/hidden-leak failures on leak-free documents.
3. Thus `messy-dev` remains the *most forgiving* of the three synthetic messy sets. This continues to explain why V3 (trained on Terra messy docs) jumped on Terra `messy-dev` while regressing on human text: it adapted to Terra's phrasing rather than solving the underlying messy-prose gap (informal/rural addresses, written-out DOBs, and dense colloquial PII).

## Spend

- Datagen API (`google/gemini-3.8-flash` via OpenRouter): **$1.57** (provider-reported)
- Datagen API (`mistral-large-2512` via Mistral API): **~$0.95** (token estimate at $2/$6 per 1M)
- HF Job (`1× RTX 6000 PRO`, 2,872.6 s @ $2.75/hr): **~$2.19**
- Post-proxy replay (local CPU, 50.1 s): **$0.00**
- **Total estimated spend:** **~$4.71**
