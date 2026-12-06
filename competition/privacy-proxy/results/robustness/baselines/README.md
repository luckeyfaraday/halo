# Baselines Comparison: Real PII Tools & 5-Shot Base vs. Galerna Anon 1.0 8B

## Method
- **Current shipped proxy (like-for-like):** Every system (base 0-shot, base 5-shot, all four real PII tools, and Galerna Anon 1.0 8B) is evaluated through the current shipped proxy (`prepare_proxy_output` + `guard_outbound` with defaults `enable_name_variants=True`, `enable_anti_merge=True`, GLiNER fallback off), `deanonymize` round-trip, and compound-granularity `score_cases` scorer.
- **5-shot base (1 seed):** `mistralai/Ministral-3-8B-Instruct-2512-BF16` with 5 gold-verified training examples (`r5-train-nicknames_diminutives-0001, r5-replay-r3-title_then_full-16000, r5-train-informal_rural_address-0000, r5-replay-r2-shared_surname-20000, train-adv-500-01970`; zero overlap with any eval set), 1 seed (`0`), `T=0.2` (base 0-shot seed-to-seed spread was ±0.23 pp).
- **Tools (deterministic, 1 run each):**
  - **Microsoft Presidio** (`presidio-analyzer` 2.2.366, spaCy `es_core_news_md` + `en_core_web_sm`).
  - **GLiNER (standalone)** (`urchade/gliner_multi_pii-v1`, 7 standard PII prompts, threshold 0.45, line-chunked).
  - **OpenMed privacy filter** (`OpenMed/privacy-filter-multilingual`, Viterbi BIOES decoding, `o_bias=0.0`, no extra rules).
  - **Anonimizador (GLiNER+rules)** (our production `privacy-filter` `Redactor(load_config())` with `default_config.yaml`: 25 Spanish+EN prompts, Spanish checksum/regex rules, merge, model filters, propagation).

## Main Comparison Table (1,420 Eval Docs, 7 Slices)

| System | Clean proxy | Round-trip clean | Leaks (before / after guard) | Blocked | biz-es | adv-0pii | fresh | ood | r2-chal | r3-chal | r4-chal | messy-dev (120) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Ministral 3 8B (0-shot, 3 seeds) | 13.36% | 44.58% | 537 / 204.3 | 715.3 | 0.0% | 30.9% | 0.0% | 11.3% | 62.3% | 1.7% | 10.0% | — |
| Base Ministral 3 8B (5-shot, 1 seed) | 11.69% | 47.54% | 424 / 112 | 711 | 0.0% | 4.7% | 0.0% | 5.0% | 70.6% | 1.7% | 18.3% | 0.00% |
| Microsoft Presidio | 1.06% | 100.00% | 1053 / 838 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 9.4% | 0.0% | 0.0% | 0.00% |
| GLiNER (standalone) | 14.86% | 99.86% | 941 / 787 | 0 | 0.0% | 22.7% | 10.0% | 3.5% | 66.2% | 6.1% | 12.8% | 0.00% |
| OpenMed privacy filter | 7.82% | 99.65% | 1132 / 1070 | 0 | 0.0% | 28.0% | 3.0% | 5.5% | 30.6% | 0.0% | 0.0% | 0.00% |
| Anonimizador (GLiNER+rules) | 12.46% | 100.00% | 762 / 740 | 0 | 0.0% | 23.3% | 0.0% | 2.5% | 50.0% | 15.0% | 16.7% | 1.67% |
| Galerna Anon 1.0 8B (R5-s2) | 94.88% | 99.70% | 0 / 0 | 0 | 93.7% | 100.0% | 100.0% | 90.0% | 100.0% | 79.4% | 100.0% | 25.83% |

## Entity Linking Analysis (1,420 Eval Docs)

Comparison of raw tool span deduplication (`raw`: exact string dedup only) vs. after our current shipped proxy (`pipeline`: `prepare_proxy_output` + `guard_outbound` with `enable_name_variants=True`, `enable_anti_merge=True`).

| System | Mode | Mean coref recall | Collisions | Honorific+surname linked | Nickname/short linked | Shared surname kept separate |
|---|---|---:|---:|---:|---:|---:|
| Base Ministral 3 8B (0-shot, 3 seeds) | pipeline | 87.65% | 31 | 465/1510 (30.8%) | 4/63 (6.3%) | 32/46 (69.6%, 8 merged) |
| Base Ministral 3 8B (5-shot, 1 seed) | pipeline | 92.25% | 9 | 499/1510 (33.0%) | 4/63 (6.3%) | 42/46 (91.3%, 0 merged) |
| Microsoft Presidio | raw | — | — | 0/1510 (0.0%) | 0/63 (0.0%) | 30/46 (65.2%, 7 merged) |
| Microsoft Presidio | pipeline | 71.48% | 23 | 45/1510 (3.0%) | 0/63 (0.0%) | 25/46 (54.4%, 15 merged) |
| GLiNER (standalone) | raw | — | — | 0/1510 (0.0%) | 0/63 (0.0%) | 46/46 (100.0%, 0 merged) |
| GLiNER (standalone) | pipeline | 73.17% | 8 | 7/1510 (0.5%) | 0/63 (0.0%) | 38/46 (82.6%, 8 merged) |
| OpenMed privacy filter | raw | — | — | 8/1510 (0.5%) | 0/63 (0.0%) | 32/46 (69.6%, 6 merged) |
| OpenMed privacy filter | pipeline | 68.85% | 44 | 194/1510 (12.8%) | 25/63 (39.7%) | 27/46 (58.7%, 12 merged) |
| Anonimizador (GLiNER+rules) | raw | — | — | 0/1510 (0.0%) | 0/63 (0.0%) | 46/46 (100.0%, 0 merged) |
| Anonimizador (GLiNER+rules) | pipeline | 73.52% | 31 | 11/1510 (0.7%) | 0/63 (0.0%) | 38/46 (82.6%, 8 merged) |
| Galerna Anon 1.0 8B (R5-s2) | pipeline | 99.56% | 3 | 1507/1510 (99.8%) | 63/63 (100.0%) | 46/46 (100.0%, 0 merged) |

## Private Human-Written Stress Pack (30 Texts, Aggregate Only)

| System | Blocked | Texts w/ covered leak | Covered leaks (inst. ORG) | Uncovered leaks | Round-trip clean | Over-masked | Multi-form split | Merged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Microsoft Presidio | 0/30 | 30/30 | 193 (11) | 34 | 30/30 | 36 | 78/98 | 3 |
| GLiNER (standalone) | 0/30 | 30/30 | 222 (19) | 32 | 30/30 | 16 | 67/98 | 1 |
| OpenMed privacy filter | 0/30 | 30/30 | 384 (25) | 34 | 30/30 | 8 | 65/98 | 4 |
| Anonimizador (GLiNER+rules) | 0/30 | 27/30 | 100 (15) | 24 | 29/30 | 17 | 68/98 | 2 |
| Galerna Anon 1.0 8B (R5-s2) | 2/30 | 27/30 | 100 (23) | 23 | 24/30 | 10 | 16/92 | 8 |

## Note: Before the Proxy Update

Earlier runs used the previous `guard_outbound` defaults (`enable_name_variants=False`, `enable_anti_merge=False`). Key changes after enabling `enable_name_variants=True` and tightened `enable_anti_merge=True`:

| System | Eval clean (before → after) | Eval leaks after guard (before → after) | Private pack covered leaks (before → after) | Private pack split / merged (before → after) |
|---|---:|---:|---:|---:|
| Base Ministral 3 8B (0-shot, 3 seeds) | 13.36% → 13.36% | 199 → 204.3 | — | — |
| Base Ministral 3 8B (5-shot, 1 seed) | 11.69% → 11.69% | 112 → 112 | — | — |
| Microsoft Presidio | 1.06% → 1.06% | 838 → 838 | 200 → 193 | 78/3 → 78/3 |
| GLiNER (standalone) | 14.86% → 14.86% | 787 → 787 | 230 → 222 | 67/1 → 67/1 |
| OpenMed privacy filter | 8.10% → 7.82% | 1070 → 1070 | 384 → 384 | 67/5 → 65/4 |
| Anonimizador (GLiNER+rules) | 12.46% → 12.46% | 740 → 740 | 104 → 100 | 68/2 → 68/2 |
| Galerna Anon 1.0 8B (R5-s2) | 94.88% → 94.88% | 0 → 0 | 104 → 100 | 11/15 → 16/8 |
