# Stage 2 Offline GRPO Preflight Report (`checkpoint-2540`)

Executed **2026-12-02** under a strict **$2.00 USD hard incremental cap** (combined API + Modal GPU spend).
**Total actual incremental spend**: **$0.9178** exact (**$0.9783** using conservative Modal workspace-summary delta) — **$1.02+ unused headroom** under the `$2.00` cap, **0 active Modal apps** verified post-run, **0 real documents / 0 real PII**, and **Stage 2 training NOT started**.

---

## 1. Code & Regression Test Changes ($0)

1. **Fixed standalone restored email capitalization bug (`proxy/deanonymizer.py`)**:
   - Added `_NO_SENTENCE_CAP_TYPES` (`EMAIL`, `URL`, `IP`, `NIF`, `NIE`, `CIF`, `NSS`, `SSN`, `IBAN`, `BANKACCOUNT`, `BIC`, `CARD`, `PASSPORT`, `PHONE`, `ZIPCODE`, `PLATE`, `DOB`) and `_should_skip_sentence_cap(...)` (also inferring type from `[TYPE_N]` prefix or `@` / `://` syntax when `"type"` is omitted).
   - Preserves sentence-start capitalization for prose/name entities (`PERSON`, `COMPANY`, `ADDRESS`, `CITY`, `STATE`, e.g., `"el Sr. García"` → `"El Sr. García"`), while keeping standalone/sentence-start emails (`marcus.langley [at] example.com`, `khaddad [at] limpiezasdelsur.es`), URLs, IPs, and structured IDs exact-case.
   - Added targeted regression tests in `tests/test_proxy.py` (`test_deanonymizer_preserves_casing_for_emails_urls_and_structured_ids`).
2. **Hardened OOD synthetic generator (`datagen/generate_unstructured.py`)**:
   - Added `--messy-ood` (100% disjoint fictional ES/EN entity banks + short OOD statutory codes + messy multi-party/OCR/forwarded-thread style briefs), `--pii-free-rate`, `--target-accepted`, `--concurrency`, and thread-safe `LiveSpendGuard` (`--max-spend-usd`, `--max-calls`, `--input-usd-per-1m`, `--output-usd-per-1m`).
3. **Single-H100 paired evaluation & Stage 2 Modal plumbing fixes (`eval/run.py`, `modal_app.py`)**:
   - Added `TransformersPredictor.merge_peft_adapter_inplace(...)` and `--compare-adapter` so Base 8B and merged Stage 1 SFT 8B evaluate back-to-back on ONE 1×H100 load with bit-exact adapter verification (`476/476` tensors) and single-BOS parity on both passes.
   - Added `modal_app.py::eval_paired_ood` with container-enforced `timeout=1080`s (`$1.311` worst-case ceiling at `$4.37/hr`).
   - Added `modal_app.py::merge_adapter` and fixed `modal_app.py::sample` plumbing blockers discovered in preflight (see §5).
4. **Implemented settled address granularity rule (`reward/scorer.py`, `reward/score_rollouts.py`, `tests/test_scorer.py`)**:
   - Added `collapse_adjacent_address_mentions(...)` and opt-in `address_granularity: Literal["strict", "compound"] = "strict"` (default `"strict"` so all existing tests and published strict baselines remain untouched), plus whitespace-normalized round-trip canonical checking (`_collapse_ws` in `rt_ok`).
5. **Deterministic Stage 2 GRPO prompt pool builder (`datagen/build_grpo_prompts.py`)**:
   - Curates `grpo_prompts_v1.jsonl` (`2,400` high-variance prompts) with canonical compound address normalization and 0-contamination proof against all 4 eval slices.
6. **Unit test suite**: `PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider tests` → **37 passed, 0 failed**.

---

## 2. Held-Out Messy OOD Unstructured Evaluation (`ood-unstructured-es-en`, `n = 200`)

### Dataset & Zero-Contamination Verification
- **File**: `<data/v1>/ood-unstructured-es-en.jsonl` (`n = 200`, `1,727` gold mentions, `26` PII-free negatives = `13.0%`).
- **Generator**: Closed OOD model **`openai:gpt-4o-mini-2024-07-18`** (`--eval-only`, NOT used in SFT training; 100% disjoint fictional ES/EN entity banks; seeds `9009`/`9010`/`9011`).
- **Composition**:
  - **Language**: `es: 51`, `en: 90`, `mixed: 59`.
  - **Domain**: `support: 62`, `hr: 47`, `ocr: 28` (noisy OCR), `email: 25`, `contract: 20`, `legal: 18`.
- **Contamination Audit (`eval/contamination.py --strict-name-pools`) vs. ALL 47,424 existing rows** (`sft_train_merged.jsonl`, `train.jsonl`, `train-adversarial.jsonl`, all 15 `unstructured_*.jsonl` shards, `heldout-biz-es.jsonl`, `adversarial-nonpii.jsonl`, `fresh.jsonl`):
  - **0** 13-word shingle overlaps, **0** exact/normalized doc overlaps, **0** hard-ID overlaps, **0** person/company/city canonical overlaps, **0** gold failures (`contaminated: false`).

### Paired Modal Execution Verification
- **App**: `ap-yxLUkVltb29cFitfX3ZpTS` (1× H100 80GB, Halo `hopper-1.3.0`, `batch_size=32`, `temperature=0.0`, `gen_seed=0`, ~7 min wall time, `timeout=1080`s cap).
- **Single-BOS Parity**: Verified on BOTH passes (`len=941, bos_id=1, bos_count=1, first_3_ids=[1, 17, 4568]`).
- **In-Place PEFT Merge**: `476 / 476` adapter tensors verified bit-exact (`0` copied, `0` unmatched).
- **Post-Run State**: `modal app list` verified **0 active/running apps**.

### Apples-to-Apples OOD Results: Regex vs. Base 8B vs. Stage 1 SFT 8B (`checkpoint-2540`)

| Model | Scope | `n` | Item leak | Hard-ID leak | PII recall | Precision | PII-free over-red. | Len-drift gate | Vault valid | Round-trip clean | Clean proxy | Coref F1 | Mean reward | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Regex | overall | 200 | 87.0% | 0.0% | 0.3694 | 0.9988 | 0.0% | 53.0% | 100.0% | 100.0% | 13.0% | 0.5174 | 0.2917 | 0.5 / 0.7 |
| Base 8B | overall | 200 | 38.5% | 1.0% | 0.8755 | 0.8666 | 96.2% | 14.5% | 60.5% | 99.0% | 11.0% | 0.7655 | 0.3238 | 824.6 / 1656.1 |
| **SFT 8B (`ckpt-2540`)** | **overall** | **200** | **0.0%** | **0.0%** | **1.0000** | **0.9863** | **11.5%\*** | **0.0%** | **100.0%** | **100.0%** | **87.0%\*** | **0.9817** | **0.9772** | **730.6 / 808.9** |

#### Breakdown by Language (`es` / `en` / `mixed`) & Domain (incl. `ocr`)

| Grouping | `n` | Regex `rw` (`clean`) | Base 8B `rw` (`clean` / `leak`) | **SFT 8B `rw` (`clean` / `leak` / `coref`)** |
|---|---:|---:|---:|---:|
| **Spanish (`es`)** | 51 | 0.2636 (17.6%) | 0.3199 (13.7% / 37.2%) | **0.9768 (84.3% / 0.0% / 0.9949)** |
| **English (`en`)** | 90 | 0.3280 (6.7%) | 0.3675 (13.3% / 26.7%) | **0.9844 (93.3% / 0.0% / 0.9881)** |
| **Mixed ES/EN (`mixed`)** | 59 | 0.2605 (18.6%) | 0.2606 (5.1% / 57.6%) | **0.9666 (79.7% / 0.0% / 0.9604)** |
| Domain: `email` | 25 | 0.2700 (20.0%) | 0.3863 (24.0% / 16.0%) | **0.9175 (84.0% / 0.0% / 0.9884)** |
| Domain: `contract` | 20 | 0.2287 (5.0%) | 0.5276 (10.0% / 35.0%) | **0.9433 (80.0% / 0.0% / 0.9857)** |
| Domain: `hr` | 47 | 0.2621 (17.0%) | 0.1843 (0.0% / 63.8%) | **0.9823 (80.8% / 0.0% / 0.9560)** |
| Domain: `legal` | 18 | 0.2647 (16.7%) | 0.3578 (5.6% / 66.7%) | **0.9974 (88.9% / 0.0% / 1.0000)** |
| Domain: `support` | 62 | 0.3903 (9.7%) | 0.2861 (11.3% / 24.2%) | **0.9949 (96.8% / 0.0% / 0.9839)** |
| Domain: `ocr` | 28 | 0.2047 (10.7%) | 0.4183 (21.4% / 32.1%) | **0.9940 (82.1% / 0.0% / 0.9993)** |

### Exhaustive Post-Hoc Cleartext PII Audit (`1,727` Gold Mentions)
- **Base 8B**: `73` full cleartext mention leaks + `18` partial leaks + `2` structured-ID scanner leaks (`NIE`) + `1` unparseable PII-bearing completion = **`94` total leak events**.
- **Stage 1 SFT 8B (`checkpoint-2540`)**: **`0` full leaks, `0` partial leaks, `0` structured-ID leaks, `0` unparseable completions (`0 / 1,727` gold mentions leaked across `200 / 200` messy OOD items!)**.

### Spot-Checked Failure Taxonomy of ALL `26 / 200` Non-Clean SFT Items (\*)
1. **16 / 26 items where SFT 8B outperformed noisy synthetic `gpt-4o-mini` gold labels** (reported transparently alongside unmodified raw metrics above):
   - **10 items**: `gpt-4o-mini` wrote a roster postal address verbatim without tagging it (e.g., `310 St Vincent Street, Edinburgh EH2 4DR`, `Travesía del Puerto, 15, 1º C, 01008 Vitoria-Gasteiz`); SFT 8B caught and cleanly redacted `[ADDRESS_1]`.
   - **3 `pii_free=True` items**: `gpt-4o-mini` invented real-looking PII (`Pérez, Juan / López, María / García, Ana` in two HR notes; `Customer: Acme Corp` in one support ticket); SFT 8B redacted those while keeping all non-PII invoices/SKUs/masked cards/20-digit codes intact (**0 / 23 = 0.0%** true over-redaction on genuine PII-free items).
   - **3 hard-gate items**: `gpt-4o-mini` mis-tagged an invented second person (`el Sr. García`, `Mr. Smith`) or an email/phone under `person_1`'s ID; SFT 8B correctly assigned distinct `[PERSON_2]` / `[EMAIL_1]` / `[PHONE_1]`.
2. **10 / 200 (`5.0%`) genuine Stage 1 SFT OOD model errors** (crisp targets for Stage 2 GRPO):
   - **4 items — Comma-inverted name duplication (`[PERSON_1], [PERSON_1]`)**: e.g., `"Riquelme Escudero, Evaristo"` → `"[PERSON_1], [PERSON_1]"`; `"De: Hinojal Fuenteseca, Fausto"` → `"De: [PERSON_1], [PERSON_1]"` (exact same #1 error mode seen in `heldout_es_settlement_finiquito`, caused by only `1 / 23,129` comma-inverted name rows in SFT training!).
   - **4 items — Spanish tax-ID label confusion (`NIE` vs `NIF`, `NIF` vs `CIF`)**: 3 valid `X/Y/Z` NIEs labeled `[NIF_1]` instead of `[NIE_1]`; 1 digit-leading DNI/NIF labeled `[CIF_1]` instead of `[NIF_1]` (0 cleartext leaks, tiny coref penalty `0.968–0.982`).
   - **2 items — Literal `\n` unescaping**: raw literal `\\n` sequences in `source_text` rendered as actual newlines (`pres=0.942–0.951 < 0.98`, 0 leaks).

---

## 3. Settled Address Span-Granularity Scoring Rule

### Decision: **Canonical Compound Postal Cluster (`address_granularity="compound"`)**
- **Exact Rule**: Any maximal contiguous run starting with `ADDRESS` immediately followed by `ZIPCODE`, `CITY`, and/or `STATE` separated only by short postal delimiters (`<= 6` chars in `" ,·-/\t()"`) is canonically collapsed into **ONE compound `ADDRESS` span** (`vault["[ADDRESS_k]"]["canonical"]` holds the full verbatim postal line). Any **standalone** `CITY`, `ZIPCODE`, or `STATE` (not adjacent to an `ADDRESS`, e.g., `"En Valencia, a 15 de mayo..."`) is **NEVER** collapsed and remains strictly enforced.
- **Why this eliminates the GRPO gradient conflict**:
  1. In `sft_train_merged.jsonl`, compound `[ADDRESS_1]` (`8,716` unstructured rows) outweighed 3-way split `[ADDRESS_1]/[ZIPCODE_1]/[CITY_1]` (`3,643` structured ES rows) by `2.4:1`.
  2. In `ood-unstructured-es-en`, **0 / 200** Base 8B and **0 / 200** SFT 8B predictions ever split an unstructured address into `ZIPCODE`/`CITY`.
  3. Compound `[ADDRESS_1]` is strictly more private (hides country-specific postal punctuation and postcode/city ordering), 100% lossless on round-trip (`180/180` on `gpt-4.1`), and strictly penalizes both cleartext postcode/city leaks and truncated vaults (verified by new unit tests in `tests/test_scorer.py`).
  4. Normalizing contiguous postal clusters in `grpo_prompts_v1.jsonl` + scoring Stage 2 rollouts with `--address-granularity compound` aligns structured and unstructured prompts to **one unified, non-contradictory RL signal**.

### Transparent Side-by-Side Impact Across BOTH Eval Suites (Original Strict vs. Settled Compound)

| Dataset | Model | Original **STRICT** (`mean_reward` / `clean` / `item_leak` / `recall` / `coref`) | Settled **COMPOUND** (`mean_reward` / `clean` / `item_leak` / `recall` / `coref`) |
|---|---|---|---|
| `data/v1` (`n=650`) | Regex | 0.2449 / 19.23% / 80.77% / 0.3349 / 0.5585 | 0.2449 / 19.23% / 80.77% / 0.3759 / 0.5943 |
| `data/v1` (`n=650`) | Base 8B | 0.1774 / 4.00% / 77.54% / 0.6269 / 0.6062 | 0.1780 / 6.62% / 58.92% / 0.7031 / 0.6586 |
| `data/v1` (`n=650`) | **SFT 8B (`ckpt-2540`)** | **0.9395 / 39.38% / 60.62% / 0.8924 / 0.9250** | **0.9967 / 90.15% / 0.00% / 1.0000 / 1.0000** |
| `ood-unstructured` (`n=200`) | Regex | 0.2917 / 13.00% / 87.00% / 0.3694 / 0.5174 | 0.2917 / 13.00% / 87.00% / 0.3694 / 0.5174 |
| `ood-unstructured` (`n=200`) | Base 8B | 0.3238 / 11.00% / 38.50% / 0.8755 / 0.7655 | 0.3238 / 11.00% / 38.50% / 0.8755 / 0.7655 |
| `ood-unstructured` (`n=200`) | **SFT 8B (`ckpt-2540`)** | **0.9772 / 87.00% / 0.00% / 1.0000 / 0.9817** | **0.9772 / 87.00% / 0.00% / 1.0000 / 0.9817** |

- Under settled **COMPOUND** on `data/v1` (`n=650`), SFT jumps to **586 / 650 (90.15%) clean**, **0.00% item leak**, **1.0000 recall**, **1.0000 coref F1**; the ONLY 64 non-clean items are **58** comma-inverted name duplications in `heldout_es_settlement_finiquito` + **6** items in `heldout_es_credit_note` where SFT emitted split addresses.

---

## 4. Curated Stage 2 GRPO Prompt Pool (`grpo_prompts_v1.jsonl`, $0)

- **Location**: `<data/v1>/grpo_prompts_v1.jsonl` (built deterministically via `datagen/build_grpo_prompts.py`, seed `77001`).
- **Size & Density**: **2,400** curated high-variance prompts, **29,966** gold mentions (**14.62** mean mentions per PII-bearing item), **1,144** OCR-noisy items (`47.7%`), **350** PII-free adversarial retention items (`14.6%`), all contiguous postal clusters canonically normalized to compound `ADDRESS`.
- **Bucket Breakdown**:
  - `unstructured_messy_es_en_mixed`: **1,000** (`41.7%`) — hard multi-party / OCR / mixed-language rows from Claude, Codex, and Nebius pools (trivial single-entity prompts excluded).
  - `dense_ocr_multiparty_structured`: **600** (`25.0%`) — OCR-noisy and dense multi-party (`>=11` mentions or `>=2P + >=2C`) rows from `train.jsonl`, normalized to compound `ADDRESS`.
  - `comma_inverted_names_coref`: **450** (`18.8%`) — freshly synthesized ES/EN/mixed docs with comma-inverted names (`"Apellidos, Nombre"` / `"Surname, Given"`), multi-mention coref, OCR noise, and high co-occurring `NIE`/`NIF`/`CIF` density (directly targeting BOTH top real SFT error modes!).
  - `adversarial_nonpii_retention`: **350** (`14.6%`) — hard ES/EN/mixed PII-free lookalikes + OCR so GRPO retains `0.0%` over-redaction.
- **Language Breakdown**: `es: 1,297` (`54.0%`), `en: 644` (`26.8%`), `mixed: 459` (`19.1%`).
- **Zero-Contamination Proof (`eval/contamination.py --check-gold`) vs. ALL 4 Eval Slices** (`heldout-biz-es`, `adversarial-nonpii`, `fresh`, `ood-unstructured-es-en`):
  - `train_gold_failures`: **0 / 2,400**; `eval_gold_failures`: **0 / 900**.
  - **0** 13-word shingle overlaps, **0** exact/normalized doc overlaps, **0** hard-ID overlaps across all 4 slices, and **0** person/company overlaps on disjoint-bank slices (`fresh`, `ood-unstructured-es-en`). `contaminated: false`.

---

## 5. Stage 2 Pipeline Dry-Run Findings & Plumbing Blockers Caught ($0)

1. **BLOCKER #1 CAUGHT & FIXED — Raw PEFT LoRA Adapter Cannot Load Directly into vLLM or Offline GRPO**:
   - Verified via `modal volume ls --json`: `checkpoint-2540` contains only `adapter_config.json` + `adapter_model.safetensors` (`340.1 MiB`) and tokenizer files — **no `config.json`, no base weights, no `params.json`**.
   - Passing `checkpoint-2540` directly to `modal_app.py::sample` (vLLM) or `offline_grpo_ministral3_8b.yaml` (`use_peft: true`) would fail immediately.
   - **Fix implemented**: Added `modal_app.py::merge_adapter` running Halo's official `scripts/after_training/merge_peft_adapters.py --dtype bfloat16` to materialize `/mnt/halo/checkpoints/sft-ministral3-8b-v1-merged`, plus a preflight runtime guard in `modal_app.py::sample` refusing raw adapter dirs.
2. **BLOCKER #2 CAUGHT & FIXED — vLLM `config_format="mistral"` Crashes on Halo-Merged HF Exports & Context Scaling**:
   - Verified in Halo `agent-docs/infrastructure/rollout-servers.md`: Halo's merged export writes HF-format `config.json` **without `params.json`**. Hardcoding `config_format="mistral"` would crash vLLM looking for `params.json`.
   - **Fix implemented**: Changed `modal_app.py::sample` default to `config_format="auto"` (resolving `"hf"` for local merged HF dirs and `"mistral"` for Hub repos), pinned `max_model_len=8192` (`<= 16,384` Ministral 3 query-scale start so log-prob gap stays `0.017–0.018` nats), added an explicit single-BOS runtime assertion (`bos_count == 1`), and wrapped output saving in `try/finally: volume.commit()`.
3. **`reward/score_rollouts.py` End-to-End Dry-Run**:
   - Tested locally on 20 multi-completion Halo chat-message rollout groups (`80` completions built from real `sft_v1_ckpt2540_preds.jsonl` + gold + degraded variants + 5 all-tie control groups): dropped `5/5` ties, kept `15/15` non-degenerate groups with exact Halo `db5cca3f2` schema (`{"prompt", "completions", "rewards"}`), fixed date-free `PRIVACY_PROXY_SYSTEM_PROMPT`, and verified finite non-zero `quantile_norm` & `z_norm` group advantages (`e.g., [0.873, 1.0, 0.0, 0.0] -> quantile_norm [0.319, 1.150, -0.674, -0.674]`).
4. **`configs/offline_grpo_ministral3_8b.yaml` & `modal_app.py::grpo` Audit against Halo `db5cca3f2`**:
   - Verified all 40 YAML keys against `OfflineGRPOConfig`, `OfflineGRPOScriptArguments`, `ModelArguments`, and `examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml`:
     - `loss_type: dapo`, `advantage_method: quantile_norm`, `initial_min_log_prob: -0.5`, `min_log_prob: -3.0`, `drop_degenerate_groups: true`, `use_liger_kernel: false`, `per_device_train_batch_size: 1` (required for Ministral 3 per-row chunked scoring), `remove_unused_columns: false`, `use_peft: true`, language-model-only `lora_target_modules` regex, `packing` omitted (correct for Offline GRPO).
     - Verified `whitehalo launch grpo/offline` maps to `TrainingMethod.GRPO_OFFLINE` and `modal_app.py::grpo` wraps execution in `try/finally: volume.commit()`.
   - **Two recommended config overrides at Stage 2 launch**:
     - Pass `--generate_eval_examples=false` (avoids slow 10-prompt transformers generation inside eval callback every 50 steps; we run full eval separately).
     - Consider `kl_beta: 0.02–0.05` (with PEFT outside CP, Halo scores KL live via `disable_adapter()` with zero extra resident model, protecting Stage 1's 0.0% over-redaction and 19/20 general retention).

---

## 6. Modal Credit Headroom & Upfront Stage 2 Cost Bound

### Verified CLI Billing Snapshot (Read-Only CLI Only)
- **Active profile**: the team's Modal workspace (`modal app list`: 0 active apps).
- **Month-to-date (`modal billing summary --json`)**:
  - Metered cost: **$18.5176** (`ephemeral_apps: $18.3727`, `network_egress: $0.0785`, `volumes: $0.0691`).
  - Adjustments: `credits: -$18.3700`, `network_egress_allowance: -$0.0785`, `free_storage: -$0.0691`.
  - **Billed cost**: **$0.00** (confirming credits were not exhausted as of `$18.37` compute spent).
- **CLI limitation**: Modal CLI does **not** expose remaining credit balance (only credits consumed and billed cost). Operator should verify remaining credit ceiling on the Modal billing dashboard before approving Stage 2 (if on Starter `$30/mo`, `~$11.63` remains before card billing).

### Upfront Stage 2 Cost Estimates (1–2 Rounds: Modal 1×H100 vs. HF Jobs Fallback)
- Measured rates: Modal `1×H100` = **`$4.37/hr`** (`$4.29` GPU + `~$0.08` CPU/RAM); HF Jobs (`hf jobs hardware`): `rtx-pro-6000` (1× 96GB Blackwell, `blackwell-1.3.0`) = **`$2.75/hr`**, `h200` (1× 141GB Hopper, `hopper-1.3.0`) = **`$5.00/hr`**.

| Stage 2 Step (2,400 prompts, `n=8` rollouts, 1 epoch) | Est. Wall Time (1×H100) | Modal 1×H100 (`$4.37/hr`) | HF Jobs `rtx-pro-6000` (`$2.75/hr`) | HF Jobs `h200` (`$5.00/hr`) |
|---|---:|---:|---:|---:|
| One-time PEFT adapter merge (`merge_adapter`) | 3–5 min | $0.22–$0.36 | $0.14–$0.23 | $0.25–$0.42 |
| Round 1 vLLM rollout sampling (`19,200` completions) | 35–55 min | $2.55–$4.00 | $1.60–$2.52 | $2.92–$4.58 |
| Local CPU rollout scoring (`reward/score_rollouts.py`) | 2–3 min | $0.00 | $0.00 | $0.00 |
| G3a 20-step Offline GRPO smoke | 2–4 min | $0.15–$0.30 | $0.09–$0.18 | $0.17–$0.33 |
| Round 1 Offline GRPO LoRA (`~1,000–1,500` steps) | 55–120 min | $4.00–$8.75 | $2.52–$5.50 | $4.58–$10.00 |
| Full Eval (`650 data/v1 + 200 OOD + 20 general`) | 12–15 min | $0.88–$1.10 | $0.55–$0.69 | $1.00–$1.25 |
| **1-Round Stage 2 Total (Expected / Hard Bound)** | **~1.8–3.4 hr** | **$7.80–$14.51 (cap ≤ $18)** | **$4.90–$9.12 (cap ≤ $12)** | **$8.92–$16.58 (cap ≤ $20)** |
| **2-Round Iterative Stage 2 Total (Expected / Bound)** | **~3.5–6.5 hr** | **$15.40–$28.00 (cap ≤ $34)** | **$9.70–$18.00 (cap ≤ $23)** | **$17.50–$32.50 (cap ≤ $39)** |

---

## 7. Exact Itemized Preflight Spend vs. `$2.00` Hard Cap

| Line Item | Provider / App | Volume / Calls | Exact Accounted USD | Conservative Upper USD |
|---|---|---|---:|---:|
| OOD Main Batch 1 (`seed=9009`, `gpt-4o-mini-2024-07-18`) | OpenAI API | 340 calls (`386k` in / `128k` out) | $0.1349 | $0.1349 |
| OOD Top-Up Batch 2 (`seed=9010`, `gpt-4o-mini-2024-07-18`) | OpenAI API | 250 calls (`313k` in / `92k` out) | $0.1019 | $0.1019 |
| OOD Clean Regen Batch 3 (`seed=9011`, `gpt-4o-mini-2024-07-18`) | OpenAI API | 192 calls (`227k` in / `72k` out) | $0.0771 | $0.0771 |
| Pre-run Model Selection Smokes (Mistral/Nebius/OpenAI) | Mixed APIs | 38 calls | $0.0276 | $0.0276 |
| Interrupted Early Nebius Runs (Qwen3-30B + Gemma-3-27B) | Nebius API | ~145 calls (est. conservative) | $0.0720 | $0.0720 |
| **Subtotal Step 2 API Spend (cap `<= $0.45`)** | — | — | **$0.4135** | **$0.4135** |
| Step 3 Paired OOD Eval (`ap-yxLUkVltb29cFitfX3ZpTS`) | Modal 1×H100 | 7 min (Base 8B + SFT 8B × 200) | **$0.5043** | **$0.5648**\* |
| **GRAND TOTAL Preflight Spend (Hard Cap `$2.00`)** | **API + Modal** | — | **$0.9178** | **$0.9783** |
| **Unused Headroom Under `$2.00` Cap** | — | — | **$1.0822** | **$1.0217** |

\* `$0.5043` is the exact settled per-app cost in `modal billing report --for today --show-resources --json` (`H100 $0.4962`, `CPU $0.0053`, `Memory $0.0029`, `Egress $0.0000`); `$0.5648` is the workspace-wide `modal billing summary --json` ephemeral-apps delta (`$18.3727 - $17.8079`).

---

## 8. Final Recommendation: **GO (Conditional on Budget Sign-Off & Modal Credit Check)**

- **Technical Readiness**: **GO**.
  - Stage 1 SFT already achieves **0.00% cleartext PII leaks** across both `data/v1` (`0 / 7,325` mentions) and brand-new messy OOD `gpt-4o-mini` prose (`0 / 1,727` mentions, `0.9772` mean reward, `100%` parse/vault/round-trip clean), **and** has clear, non-saturated Stage 2 GRPO headroom on its two remaining genuine error modes: **comma-inverted names** (`58/63` on `heldout_es_settlement_finiquito` + `4` OOD items) and **Spanish `NIE`/`NIF`/`CIF` typing** (`4` OOD items).
  - The address span-granularity conflict is resolved (`compound` canonical rule, unit-tested), the `2,400`-prompt curated high-variance pool (`grpo_prompts_v1.jsonl`) has **0 contamination / 0 gold failures** against all 4 eval slices, and both vLLM/PEFT plumbing blockers (`merge_adapter` + `config_format="auto"` / `max_model_len=8192`) are caught and fixed before spending a cent on Stage 2 GPU compute.
- **Recommended Approved Stage 2 Execution Plan** (once operator confirms remaining Modal credit balance or selects HF Jobs `rtx-pro-6000` fallback):
  1. Run **1-Round Stage 2 Offline GRPO** first (`merge_adapter` → `sample` on `grpo_prompts_v1.jsonl` → local `score_rollouts.py --address-granularity compound` → G3a 20-step smoke → Round 1 Offline GRPO with `kl_beta=0.02`, `generate_eval_examples=false` → full 850-item + 20-prompt general eval) under an approved **$15–$18 Modal cap** (or **$10–$12 HF Jobs `rtx-pro-6000` cap**).
  2. Decide on an optional Round 2 only if Round 1 leaves meaningful non-saturated errors on `heldout-biz-es`, `fresh`, or `ood-unstructured-es-en`.
