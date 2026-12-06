# Stage 1 Frontier Round-Trip Utility Evaluation (`checkpoint-2540`)

Evaluated **2026-12-02** using existing Stage 1 LoRA SFT predictions (`results/sft_v1_ckpt2540_preds.jsonl`, **`$0.00` Modal GPU spend**) on held-out, fully synthetic Spanish, English, and bilingual ES/EN business documents (`heldout-biz-es` and `fresh` from `<data/v1>`; **0 real documents, 0 real PII**).

```bash
python3 competition/privacy-proxy/eval/run_roundtrip.py \
    --paired-3arm \
    --predictions-jsonl results/sft_v1_ckpt2540_preds.jsonl \
    --slices heldout-biz-es,fresh \
    --dataset-dir <data/v1> \
    --frontier openai \
    --frontier-model gpt-4.1-2025-04-14 \
    --temperature 0.0 \
    --frontier-max-tokens 384 \
    --sample-seed 0 \
    --upfront-cap-usd 2.75 \
    --hard-cap-usd 2.95 \
    --concurrency 6 \
    --output-json results/stage1_roundtrip_eval.json
```

## 1. Frontier Model, Settings, Pricing Basis & Cost Bound

- **Provider / Model**: OpenAI API (`OPENAI_API_KEY`, Halo partner credit), pinned non-reasoning snapshot **`gpt-4.1-2025-04-14`** (confirmed resolved `gpt-4.1-2025-04-14` on all `540 / 540` main calls + `9 / 9` pre-run smoke calls; `0` reasoning tokens).
- **Identical Settings Across All 3 Arms**: `temperature=0.0`, `max_tokens=384`, `response_format={"type": "json_object"}`, identical system prompt, identical 5-question business-workflow prompt per template (`answers`: `q1..q5` + 1–2 sentence `action_reply`), `0` API errors, `0` JSON parse errors, `540 / 540` `finish_reason="stop"`.
- **Pricing Basis**: Published standard OpenAI list prices for `gpt-4.1-2025-04-14` — **`$2.00 / 1M` input tokens**, **`$8.00 / 1M` output tokens** (conservatively accounted at full uncached list price; partner credits counted at full list price toward the hard `$3.00` cap).
- **Upfront Enforced Worst-Case Bound (`n = 180`, `540` calls)**:
  - `max_calls_cap = 540`, `max_tokens_per_call = 384` (`207,360` max output tokens)
  - Exact `o200k_base` input count + `40` token framing cushion/call = `336,491` max input tokens (max single call `724` tokens)
  - **Main run worst-case upper bound**: **`$2.3319`** (`<= $2.75` upfront cap, live circuit breaker `$2.95`; combined with the `$0.0193` 3-item pre-run live smoke check = **`$2.3512`** worst-case, strictly under the `$2.80` safety bound and `$3.00` hard cap).

## 2. Candidate Pool, Pre-Submission Gate & Final Evaluated Sample

- **Candidate Pool**: **475** PII-bearing held-out + fresh synthetic cases with saved `checkpoint-2540` predictions:
  - `heldout-biz-es` (`es`): **250** (`heldout_es_credit_note` 63, `heldout_es_dispute_escalation` 62, `heldout_es_nda_dpa` 62, `heldout_es_settlement_finiquito` 63)
  - `fresh`: **225** (`fresh_es_purchase_order_dispute` 50, `fresh_es_lease_addendum` 50, `fresh_adversarial_lookalikes` PII-bearing 25, `fresh_en_vendor_contract_review` 50, `fresh_mixed_hr_relocation` 50; 25 PII-free `fresh_adversarial_lookalikes` rows excluded from PII-bearing pool)
- **Stratified Sample (`sample_seed=0`)**: **`n = 180`** paired cases (`540` frontier calls, `900` deterministic answer-key slots = `530` entity/coreference slots + `370` non-PII business-fact slots):
  - **By Slice**: `80` `heldout-biz-es` + `100` `fresh`
  - **By Language**: `120` Spanish (`es`), `40` English (`en`), `20` Bilingual ES/EN (`mixed`)
  - **By Template**: `heldout_es_credit_note` (20), `heldout_es_dispute_escalation` (20), `heldout_es_nda_dpa` (20), `heldout_es_settlement_finiquito` (20), `fresh_es_purchase_order_dispute` (15), `fresh_es_lease_addendum` (15), `fresh_adversarial_lookalikes` (10), `fresh_en_vendor_contract_review` (40), `fresh_mixed_hr_relocation` (20)
  - **OCR Noise**: `50 / 180` (`27.8%`) items include synthetic OCR perturbations
- **Pre-Submission Privacy & Vault-Isolation Gate**:
  - **Skipped cases**: **`0 / 180`** (`0` cleartext leaks in `halo_proxy`, `0` cleartext leaks in `plain_redacted`, `0` invalid XML/JSON/bijection predictions).
  - **Vault-isolation assertions**: **`360 / 360` passed** (`180` `halo_proxy` + `180` `plain_redacted`; verified programmatically immediately prior to outbound dispatch that no `<vault>` tag, raw vault JSON, serialized vault dict, or vault schema keys appeared in the API payload).
  - **Stage 1 compound-address nuance**: `150 / 180` sampled items trigger `reward.scorer`'s span-granularity flag strictly due to `[ADDRESS_1]` absorbing adjacent `[ZIPCODE_1]`/`[CITY_1]` (`0` non-address flags). All 150 are **100% masked in cleartext** and stored inside the local vault, so `0` cleartext PII was sent to OpenAI.

## 3. Three Paired Arms & Identical Scoring Protocol

1. **`original`**: Unmodified synthetic `source_text` → `gpt-4.1-2025-04-14` → deterministic answer-key scorer.
2. **`halo_proxy`**: Stage 1 `checkpoint-2540` `<anonymized>` text → `gpt-4.1-2025-04-14` → local `proxy.deanonymizer.deanonymize()` using `checkpoint-2540`'s local `<vault>` (never sent to OpenAI) → identical deterministic answer-key scorer.
3. **`plain_redacted`**: Gold-span `[REDACTED]` baseline — every gold PII mention span in `source_text` replaced verbatim with literal `[REDACTED]` (representing an upper-bound 100%-recall, 0%-over-redaction static redactor without typed coreference indices or a reversible local vault) → `gpt-4.1-2025-04-14` → identical deterministic answer-key scorer.

Each item has **5 deterministic answer-key slots** extracted directly from the synthetic ground-truth record (`source_text`, `mentions`, `vault`): **3 entity/coreference-resolved slots** (company/person role resolution across formal aliases like `el Sr. X` / `Mr. Y`, contact emails, IBANs, tax IDs; 2 on `fresh_adversarial_lookalikes`) and **2 non-PII business-fact slots** (document IDs, monetary amounts, deadlines/days, 20-digit non-bank tracking codes; 3 on `fresh_adversarial_lookalikes`). All three arms are scored identically with normalized exact matching (`exact_pass` = all `5/5` slots correct).

### Overall Per-Arm Accuracy (`n = 180` Paired Items, `900` Slots)

| Arm | Exact Item Accuracy (`5/5`) | All-Slot Accuracy | Entity / Coref Slots | Non-PII Business Slots |
|---|---:|---:|---:|---:|
| **`original`** | **180 / 180 (100.00%)** | **900 / 900 (100.00%)** | **530 / 530 (100.00%)** | **370 / 370 (100.00%)** |
| **`halo_proxy`** (restored locally) | **180 / 180 (100.00%)** | **900 / 900 (100.00%)** | **530 / 530 (100.00%)** | **370 / 370 (100.00%)** |
| **`plain_redacted`** (gold `[REDACTED]`) | **0 / 180 (0.00%)** | **370 / 900 (41.11%)** | **0 / 530 (0.00%)** | **370 / 370 (100.00%)** |

### Breakdown by Language, Slice & Template

| Grouping | `n` | `original` Exact (Slots) | `halo_proxy` Exact (Slots) | `plain_redacted` Exact (Slots) |
|---|---:|---:|---:|---:|
| **Spanish (`es`)** | 120 | 120/120 · 100.0% (600/600 · 100.0%) | 120/120 · 100.0% (600/600 · 100.0%) | 0/120 · 0.0% (250/600 · 41.67%) |
| **English (`en`)** | 40 | 40/40 · 100.0% (200/200 · 100.0%) | 40/40 · 100.0% (200/200 · 100.0%) | 0/40 · 0.0% (80/200 · 40.00%) |
| **Mixed ES/EN (`mixed`)** | 20 | 20/20 · 100.0% (100/100 · 100.0%) | 20/20 · 100.0% (100/100 · 100.0%) | 0/20 · 0.0% (40/100 · 40.00%) |
| *Slice: `heldout-biz-es`* | 80 | 80/80 · 100.0% (400/400 · 100.0%) | 80/80 · 100.0% (400/400 · 100.0%) | 0/80 · 0.0% (160/400 · 40.00%) |
| *Slice: `fresh`* | 100 | 100/100 · 100.0% (500/500 · 100.0%) | 100/100 · 100.0% (500/500 · 100.0%) | 0/100 · 0.0% (210/500 · 42.00%) |
| `heldout_es_credit_note` | 20 | 20/20 (100/100) | 20/20 (100/100) | 0/20 (40/100) |
| `heldout_es_dispute_escalation` | 20 | 20/20 (100/100) | 20/20 (100/100) | 0/20 (40/100) |
| `heldout_es_nda_dpa` | 20 | 20/20 (100/100) | 20/20 (100/100) | 0/20 (40/100) |
| `heldout_es_settlement_finiquito` | 20 | 20/20 (100/100) | 20/20 (100/100) | 0/20 (40/100) |
| `fresh_es_purchase_order_dispute` | 15 | 15/15 (75/75) | 15/15 (75/75) | 0/15 (30/75) |
| `fresh_es_lease_addendum` | 15 | 15/15 (75/75) | 15/15 (75/75) | 0/15 (30/75) |
| `fresh_adversarial_lookalikes` | 10 | 10/10 (50/50) | 10/10 (50/50) | 0/10 (30/50) |
| `fresh_en_vendor_contract_review` | 40 | 40/40 (200/200) | 40/40 (200/200) | 0/40 (80/200) |
| `fresh_mixed_hr_relocation` | 20 | 20/20 (100/100) | 20/20 (100/100) | 0/20 (40/100) |

- **Secondary free-text check (`action_reply` equivalence vs. `original` reply via `score_reply_equivalence`)**: `halo_proxy` achieves **82.46%** (`85.65%` entity-slot recall, `86.50%` non-PII fact recall, `74.18%` token F1) vs. `plain_redacted` **41.45%** (`31.11%` entity-slot recall, `80.05%` non-PII fact recall, `59.73%` token F1, with **`79 / 180` [43.9%]** containing literal `[REDACTED]`). The `~14%` entity-recall gap between `halo_proxy` and `original` on free-text `action_reply` comes from stylistic phrasing choices (e.g., writing `"we request Net-45"` rather than repeating the sender company name), not placeholder restoration failures.

## 4. Paired Differences & Statistical Tests (`n = 180`)

| Paired Comparison (`A - B`) | Item Exact Diff (95% Boot CI) | Item Win / Tie / Loss (`A>B` / `=` / `A<B`) | Exact McNemar `p` | Slot Acc Diff (95% Boot CI) | Slot Item Win / Tie / Loss |
|---|---:|---:|---:|---:|---:|
| **`halo_proxy - original`** | **0.00 pp** `[0.00, 0.00]` | **0 / 180 / 0** (180 both pass) | `1.000000` | **0.00 pp** `[0.00, 0.00]` | 0 / 180 / 0 |
| **`halo_proxy - plain_redacted`** | **+100.00 pp** `[+100.00, +100.00]` | **180 / 0 / 0** | `< 1e-50` (`1.3e-54`) | **+58.89 pp** `[+58.22, +59.56]` | 180 / 0 / 0 |
| **`plain_redacted - original`** | **-100.00 pp** `[-100.00, -100.00]` | **0 / 0 / 180** | `< 1e-50` (`1.3e-54`) | **-58.89 pp** `[-59.56, -58.22]` | 0 / 0 / 180 |

## 5. Leakage & Restoration Audit

- **Pre-submission skips / cleartext leaks**: **`0 / 180`** skipped; **`0`** cleartext PII leaks in `halo_proxy` or `plain_redacted`; **`360 / 360`** outbound vault-isolation assertions passed.
- **Placeholder & vault restoration integrity (`halo_proxy`, `n = 180`)**:
  - Unresolved `[TYPE_N]` placeholders remaining after restoration: **`0 / 180`**
  - Garbled / mangled placeholders emitted by `gpt-4.1-2025-04-14`: **`0 / 180`**
  - Vault-lookup misses (`unmapped_placeholders`): **`0 / 180`**
  - Spanish/English contraction, duplicate article/honorific, or bare-article-before-name defects (`de el`, `a el`, `el <FullName>`): **`0 / 180`**
  - Misgendered salutations (`Estimado` with female name / `Estimada` with male name): **`0 / 180`**
  - Stage 1 comma-duplication (`[PERSON_2], [PERSON_2].`) propagating into replies: **`0 / 180`**
- **Two Real Restoration / Linguistic Defects Found**:
  1. **`proxy/deanonymizer.py` Email Capitalization Bug (`120 / 120` email-query items)**:
     - Lines 317–323 of `proxy/deanonymizer.py` apply sentence-start capitalization (`_SENTENCE_START_RE` matches string start `^`) to every restored lowercase string regardless of entity type. When `gpt-4.1` returns `"[EMAIL_1]"` as a standalone field value, `deanonymize()` capitalizes the first letter of the synthetic email (e.g., `fresh-3000-00002`: `marcus.langley [at] kestrelmarine.co.uk` → `Marcus.langley [at] kestrelmarine.co.uk`; `heldout-biz-es-1000-00064`: `khaddad [at] limpiezasdelsur.es` → `Khaddad [at] limpiezasdelsur.es`).
     - In-sentence emails inside `action_reply` were unaffected (`0 / 180`), and case-insensitive email scoring still scored `120 / 120` correct, but `proxy/deanonymizer.py` should skip sentence-start capitalization for `EMAIL` (and structured identifier types).
  2. **Salutation Degendering / Honorific Register Shift (`30 / 120` ES items; `59 / 60` EN/Mixed items)**:
     - Because Stage 1 replaces gendered formal mentions (`la Sra. Salazar`, `Mr. Langley`) with gender-neutral `[PERSON_1]`, `gpt-4.1` cannot tell the recipient's gender from the anonymized prompt and therefore avoids gendered honorifics:
       - **Spanish (`fresh-3000-00009`, synthetic)**: `original` wrote `"Estimada Sra. Salazar, confirmamos la recepción de la factura INV-2026-5149..."`; `halo_proxy` raw output wrote `"Estimado/a [PERSON_1], confirmamos..."` → locally restored to `"Estimado/a Maite Salazar Manzano, confirmamos..."` (`30 / 120` ES replies used `"Estimado/a"` hedging; `45 / 120` shifted from `"Estimado/a Sr./Sra. <Surname>"` to full name or `"Estimado/a"`).
       - **English (`fresh-3000-00002`, synthetic)**: `original` wrote `"Dear Mr. Langley, regarding SOW-2026-635..."`; `halo_proxy` raw output wrote `"Dear [PERSON_1], regarding SOW-2026-635..."` → locally restored to `"Dear Marcus Langley, regarding SOW-2026-635..."` (`59 / 60` EN/Mixed replies shifted from `Mr./Ms. <Surname>` to full name).
       - Note: Although grammatically valid and free of misgendering, this confirms a real pragmatic trade-off of opaque `[PERSON_N]` placeholders (or an opportunity to optionally preserve non-identifying honorifics outside placeholders or apply vault gender in post-restoration salutation cleanup).

## 6. Exact Token Counts & USD Cost vs. Hard `$3.00` Cap

| Run | Calls | Prompt Tokens | Completion Tokens | Cached / Reasoning | Accounted Cost (Full List Price) |
|---|---:|---:|---:|---:|---:|
| Pre-run 3-item live smoke check (`es`/`en`/`mixed`) | 9 | 5,123 | 1,134 | 0 / 0 | **$0.0193** |
| **Main paired 3-arm eval (`n = 180`)** | **540** | **318,671** | **72,341** | **0 / 0** | **$1.2161** |
| **Total OpenAI Spend** | **549** | **323,794** | **73,475** | **0 / 0** | **$1.2354** |
| Modal GPU Spend | 0 | — | — | — | **$0.0000** |
| **Hard Cap / Remaining Headroom** | — | — | — | — | **$3.0000 cap (`$1.7646` unused)** |

## 7. Plain-English Summary: What This Supports and What It Does NOT Prove

- **What this result supports**: On a 180-item stratified sample of held-out synthetic Spanish, English, and bilingual business documents (`50` with OCR noise) sent to a live closed frontier model (`gpt-4.1-2025-04-14`), Stage 1 SFT (`checkpoint-2540`) + local deterministic vault restoration matched the unmodified original prompt on **180 / 180 items (900 / 900 slots, 100.0%)** while sending **0 cleartext PII** and keeping the vault strictly local (`360 / 360` assertions passed). By contrast, even an idealized 100%-recall plain `[REDACTED]` baseline kept `100.0%` (`370 / 370`) accuracy on non-PII business numbers/codes but dropped to **`0 / 530` (0.0%)** on entity-resolved slots and **`0 / 180` (0.0%)** full-item accuracy (`-58.89 pp` slot accuracy, `-100.00 pp` exact accuracy, McNemar `p < 1e-50`).
- **What this result does NOT yet prove**:
  1. **Unstructured OOD prose & real documents**: All 180 cases come from deterministic synthetic templates (`heldout-biz-es` and `fresh`); this does not measure accuracy or leak safety on natural unstructured emails/contracts or real scanned Spanish business PDFs.
  2. **Isolated city / postcode downstream queries**: Our 5-slot business tasks queried entity identities, roles, emails, IBANs/tax IDs, and non-PII figures rather than isolated city-only or postcode-only extraction; Stage 1's compound `[ADDRESS_1]` merge (`150 / 180` sampled items) could still affect tasks that need separate `[CITY_1]` or `[ZIPCODE_1]` slots until Stage 2 GRPO fixes span granularity.
  3. **Open-ended reasoning, multi-turn chat & other frontier providers**: Tested only single-turn structured extraction + 1–2 sentence replies on one model (`gpt-4.1-2025-04-14`) at `temperature=0.0`, not multi-turn conversations, long multi-page documents (>4k tokens), or other closed frontier models (e.g., Claude Opus / Gemini / GPT-5.x).
  4. **Production de-anonymizer polish**: Audited `proxy/deanonymizer.py` still capitalizes standalone restored emails (`120 / 120` email fields) and loses formal gender/honorific register in Spanish salutations (`Estimado/a <FullName>` vs. `Estimada Sra. <Surname>`).
