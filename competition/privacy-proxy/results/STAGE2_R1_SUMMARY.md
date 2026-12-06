# Stage 2 Offline GRPO Round 1 (`stage2-r1`) Evaluation & Regression Audit

Executed **2026-12-02 → 2026-12-03 UTC** on Hugging Face Jobs (`galerna-admin`, `1× rtx-pro-6000` 96GB Blackwell @ `$2.75/hr`, Halo `blackwell-1.3.0`).

## Recommendation: **KEEP (`grpo-ministral3-8b-r1-lora` / `checkpoint-203`)**

- **Strict Pareto improvement over Stage 1 (`checkpoint-2540`)** across all **850 held-out items** under **both `compound` and `strict`** address granularities:
  - **`compound` (settled primary)**: `mean_reward` `0.9921 → 0.9926` (**+0.0005**), `clean_proxy` **`89.41% (760/850) → 91.06% (774/850)`** (**+14 clean items / +1.65 pp**), `precision` `0.9887 → 0.9908` (**-17 spurious placeholders**: `94 → 77`).
  - **`strict` (legacy split-address)**: `mean_reward` `0.9483 → 0.9489` (**+0.0006**), `clean_proxy` `50.59% (430/850) → 50.82% (432/850)` (**+2 clean items**), `precision` `0.9902 → 0.9922` (`82 → 65` spurious placeholders).
- **Zero safety, privacy, format, or general-capability regressions**:
  - **0 / 9,052** cleartext PII leaks (`0` full, `0` partial, `0` structured-ID scanner, `0` unparseable) across all 850 items (`7,325` `data/v1` + `1,727` `ood-unstructured-es-en`).
  - **0 / 850** `clean_proxy` regressions, **0** new hard-ID leaks, **0** new PII-free over-redactions (`150/150` `adversarial-nonpii`, `250/250` `fresh`), **100.0%** parse/vault/round-trip clean, **0** coref collisions.
  - Only **2 / 850** paired reward micro-losses (`-0.0011` and `-0.0009`), **both** staying `clean_proxy=True`, `leak=1.0`, `coref=1.0`, `spurious=0`, `rt_clean=True` (benign Spanish article boundary `"el [PERSON_1]"` vs `"[PERSON_1]"`).
  - **20-prompt ES/EN general check**: **`0 / 20` spurious proxy tags/placeholders**, **`19 / 20` objective checks passed** (exact parity with Stage 1).
- **Well under budget & zero dangling compute**: Combined smoke + Round 1 HF spend **`$4.7762`** vs. **`$12.00`** cap (**`$7.2238` headroom**, `60.2%` under cap), **`$0.00`** Modal delta, **0 active HF jobs**, **0 active Modal apps**.

---

## 1. Job Execution, Post-Run Compute Check & Exact Spend

| Job | ID | Hardware | Terminal State | `createdAt` → `finishedAt` (UTC) | Total Elapsed | Running Elapsed | Cost (Total Elapsed) | Cost (Running) |
|---|---|---|---|---|---:|---:|---:|---:|
| Stage 2 Smoke | `6b10a2ba219d723235d529fa` | `rtx-pro-6000` (`$2.75/hr`) | `COMPLETED` (`failureCount=0`) | `2026-12-02T22:59:06Z` → `23:08:12Z` | `546.47s` (`9.1m`) | `541.84s` | **`$0.4174`** | `$0.4139` |
| Stage 2 Round 1 | `6b10a574219d723235d52fbd` | `rtx-pro-6000` (`$2.75/hr`, timeout `14400s`) | `COMPLETED` (`failureCount=0`) | `2026-12-02T23:10:44Z` → `2026-12-03T00:45:50Z` | `5,706.11s` (`95.1m`) | `5,690.67s` | **`$4.3588`** | `$4.3470` |
| **Combined HF Jobs** | — | — | **0 active HF jobs** | — | `6,252.58s` | `6,232.51s` | **`$4.7762`** | `$4.7609` |
| Modal Fallback / Delta | — | — | **0 active Modal apps** | — | `0s` | `0s` | **`$0.0000`** | `$0.0000` |
| **Headroom vs. `$12.00` Cap** | — | — | — | — | — | — | **`$7.2238`** | `$7.2391` |

- **Round 1 stage timings (`5,686.08s` in-script)**: download staging `1.35s` → PEFT BF16 merge `87.17s` → vLLM rollout sampling (`19,200` completions) `3,609.89s` → CPU scoring `69.22s` → Offline GRPO (`203` steps) `989.02s` → 4-slice eval (`850` items) + 20-prompt general check `889.92s` → private upload.
- **Active compute & Modal verification**: `hf jobs ps` returned `No jobs found` (HF Jobs API verified `0` active/non-terminal jobs); `modal app list` verified `0` active apps; `modal billing summary --json` confirmed `$0.00` delta (`metered_cost: $18.4576`, `billed_cost: $0.00`).
- **Pulled artifacts (from private repo `galerna-admin/halo-privacy-proxy-stage2-work/runs/stage2-r1/`)**:
  - Stage 2 LoRA adapter (`10` files, `358 MB`): `<checkpoints>/grpo-ministral3-8b-r1-lora/`
  - Rollout stats, GRPO config & logs, 4 per-slice + combined 850-item prediction JSONLs, strict/compound eval JSONs, general check JSON: `results/stage2_r1_*`

---

## 2. Rollout Sampling & Offline GRPO Training Summary

### vLLM Rollout Sampling & Compound Scoring
- **Sampling**: `2,400` prompts × `8` samples = **`19,200` completions** (`18,195,065` output tokens, `5,542.9 tok/s`, `config_format="hf"`, `max_model_len=8192`, single-BOS verified).
- **CPU Scoring (`--address-granularity compound`)**: `mean_reward = 0.9766`, `clean_proxy_rate = 81.93%`, `0` missing gold IDs.
- **Group filtering**: **`214 / 2,400` (`8.92%`) kept groups**; **`2,186 / 2,400` (`91.08%`) dropped tie groups** (`mean_kept_group_reward_std = 0.0472`, `median = 0.0100`).

| GRPO Prompt Bucket | Prompts | Kept Groups | Kept Rate | All-Perfect Ties (`1.0`) | Sub-Perfect Ties | Rollout Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| `comma_inverted_names_coref` | 450 | **190** | 42.2% | 233 | 27 | 0.9736 |
| `unstructured_messy_es_en_mixed` | 1000 | **24** | 2.4% | 972 | 4 | 0.9995 |
| `dense_ocr_multiparty_structured` | 600 | **0** | 0.0% | 300 | 300 | 0.9271 |
| `adversarial_nonpii_retention` | 350 | **0** | 0.0% | 350 | 0 | 1.0000 |

- **Key signal diagnostic**:
  - **`88.8%` (`190 / 214`) of all GRPO training signal** came from `comma_inverted_names_coref`, directly teaching the policy to collapse `[PERSON_k], [PERSON_k]` into a single `[PERSON_k]`.
  - `adversarial_nonpii_retention` had `350 / 350` all-perfect `1.0000` ties (Stage 1 already saturated at `0.0%` over-redaction).
  - `dense_ocr_multiparty_structured` had `300` deterministic sub-perfect ties (`0` kept groups) where Stage 1 uniformly emitted split `[ADDRESS_k], [ZIPCODE_k] [CITY_k]` on all 8 samples for memorized SFT structured templates — cleanly dropped without noisy gradient.
  - `0 / 214` kept groups contained literal `\\n` sequences; `46 / 214` kept groups had coref variance on `NIE`/`NIF`/`CIF`-bearing prompts.

### Offline GRPO Optimization (`checkpoint-203`, 1.0 epoch)
- **Config**: `loss_type=dapo`, `advantage_method=quantile_norm`, `kl_beta=0.02`, `lr=5e-6` cosine (`warmup_steps=10`), `per_device_train_batch_size=1`, `grad_accum=8`, `lora_r=64`, `lora_alpha=128` (LM-only), `initial_min_log_prob=-0.5`, `min_log_prob=-3.0`, `attn_implementation=sdpa`, `203` train steps + `11` held-out eval groups (`88` completions).
- **Numerical stability**: **`0` NaNs / `0` Infs** across all `203` logged steps in `trainer_state.json` and `stage2_r1_run.log`.
- **Loss / PG Objective**: train `loss` `0.6405` (step 1) → `-0.6530` (step 203), mean `0.0278`; `positive/pg_objective_mean` `0.1573` → `0.6484` (mean `0.3827`); `negative/pg_objective_mean` `-1.0657` → `-0.3215` (mean `-0.7483`).
- **KL & Grad Norms**: tightly anchored — `positive/kl_mean` mean `0.00375` (max `0.03674`, final `0.00466`); `negative/kl_mean` mean `0.00586` (max `0.02487`); `grad_norm` mean `0.0428` (median `0.0300`, max `0.3770`).
- **Held-out GRPO Eval (`step=203`)**: `eval_loss=-0.01198`, `eval_pos_kl=0.00179`, `eval_neg_kl=0.00956`, `eval_pos_pg=0.6841`, `eval_neg_pg=-0.3911`.
- **Eval merge & tokenization parity**: `476 / 476` adapter tensors verified bit-exact (`0` copied), single-BOS verified (`len=943, bos_id=1, bos_count=1, first_3_ids=[1, 17, 4568]`).

---

## 3. Paired Stage 1 (`checkpoint-2540`) vs. Stage 2 (`grpo-r1`) Comparison (850 Items)

### Exhaustive Cleartext PII Leak Audit (`9,052` Raw Gold Mentions)
| Model | `data/v1` (`7,325` mentions / `650` items) | `ood-unstructured-es-en` (`1,727` mentions / `200` items) | **Combined (`9,052` mentions / `850` items)** | Breakdown (full / partial / scanner / unparseable) |
|---|---:|---:|---:|---:|
| Stage 1 SFT (`ckpt-2540`) | `0 / 7,325` | `0 / 1,727` | **`0 / 9,052`** | `0 / 0 / 0 / 0` |
| **Stage 2 GRPO (`r1 / ckpt-203`)** | **`0 / 7,325`** | **`0 / 1,727`** | **`0 / 9,052`** | **`0 / 0 / 0 / 0`** |

### A. Settled `COMPOUND` Address Granularity (Primary)

| Scope | `n` | Mean Reward (S1 → S2) | Clean Proxy (S1 → S2) | Item Leak | Hard-ID Leak | PII Recall | Precision | PII-Free Over-Red. | Len-Drift Gate | Vault / RT Clean | Coref F1 | p50/p95 ms (H100 vs RTX6000)\* |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|
| **OVERALL (All 4 Slices)** | 850 | 0.9921 → **0.9926** (+0.0005) | 89.41% (760) → **91.06% (774)** (+1.65 pp) | 0.00% → 0.00% | 0.00% → 0.00% | 1.0000 → 1.0000 | 0.9887 → **0.9908** | 1.99% → 1.99% | 0.0% → 0.0% | 100.0% / 100.0% | 0.9957 → 0.9957 | 808.9/2078.4 vs 1094.1/1269.0 |
| `data/v1` (3 Slices) | 650 | 0.9967 → **0.9973** (+0.0006) | 90.15% (586) → **92.00% (598)** (+1.85 pp) | 0.00% → 0.00% | 0.00% → 0.00% | 1.0000 → 1.0000 | 0.9894 → **0.9912** | 0.00% → 0.00% | 0.0% → 0.0% | 100.0% / 100.0% | 1.0000 → 1.0000 | 818.2/2078.4 vs 1106.5/1269.0 |
| `heldout-biz-es` | 250 | 0.9914 → **0.9929** (+0.0015) | 74.40% (186) → **79.20% (198)** (+4.80 pp) | 0.00% → 0.00% | 0.00% → 0.00% | 1.0000 → 1.0000 | 0.9804 → **0.9837** | — → — | 0.0% → 0.0% | 100.0% / 100.0% | 1.0000 → 1.0000 | 840.5/2530.1 vs 1178.1/1351.3 |
| `adversarial-nonpii` | 150 | 1.0000 → **1.0000** (+0.0000) | 100.00% (150) → **100.00% (150)** (+0.00 pp) | 0.00% → 0.00% | 0.00% → 0.00% | 1.0000 → 1.0000 | 1.0000 → **1.0000** | 0.00% → 0.00% | 0.0% → 0.0% | 100.0% / 100.0% | 1.0000 → 1.0000 | 297.2/1048.1 vs 349.6/436.0 |
| `fresh` | 250 | 1.0000 → **1.0000** (+0.0000) | 100.00% (250) → **100.00% (250)** (+0.00 pp) | 0.00% → 0.00% | 0.00% → 0.00% | 1.0000 → 1.0000 | 1.0000 → **1.0000** | 0.00% → 0.00% | 0.0% → 0.0% | 100.0% / 100.0% | 1.0000 → 1.0000 | 814.8/1090.7 vs 1110.4/1264.5 |
| `ood-unstructured-es-en` | 200 | 0.9772 → **0.9777** (+0.0005) | 87.00% (174) → **88.00% (176)** (+1.00 pp) | 0.00% → 0.00% | 0.00% → 0.00% | 1.0000 → 1.0000 | 0.9863 → **0.9891** | 11.54% → 11.54% | 0.0% → 0.0% | 100.0% / 100.0% | 0.9817 → 0.9817 | 730.6/808.9 vs 1094.1/1189.1 |

### B. Original `STRICT` Address Granularity

| Scope | `n` | Mean Reward (S1 → S2) | Clean Proxy (S1 → S2) | Item Leak† | Hard-ID Leak | PII Recall | Precision | PII-Free Over-Red. | Len-Drift Gate | Vault / RT Clean | Coref F1 | p50/p95 ms (H100 vs RTX6000)\* |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|
| **OVERALL (All 4 Slices)** | 850 | 0.9483 → **0.9489** (+0.0006) | 50.59% (430) → **50.82% (432)** (+0.23 pp) | 46.35% → 46.35% | 0.00% → 0.00% | 0.9129 → 0.9129 | 0.9902 → **0.9922** | 1.99% → 1.99% | 0.0% → 0.0% | 100.0% / 100.0% | 0.9383 → 0.9383 | 808.9/2078.4 vs 1094.1/1269.0 |
| `data/v1` (3 Slices) | 650 | 0.9395 → **0.9400** (+0.0005) | 39.38% (256) → **39.38% (256)** (+0.00 pp) | 60.62% → 60.62% | 0.00% → 0.00% | 0.8924 → 0.8924 | 0.9912 → **0.9930** | 0.00% → 0.00% | 0.0% → 0.0% | 100.0% / 100.0% | 0.9250 → 0.9250 | 818.2/2078.4 vs 1106.5/1269.0 |
| `heldout-biz-es` | 250 | 0.8986 → **0.9001** (+0.0015) | 2.40% (6) → **2.40% (6)** (+0.00 pp) | 97.60% → 97.60% | 0.00% → 0.00% | 0.8780 → 0.8780 | 0.9838 → **0.9871** | — → — | 0.0% → 0.0% | 100.0% / 100.0% | 0.8778 → 0.8778 | 840.5/2530.1 vs 1178.1/1351.3 |
| `adversarial-nonpii` | 150 | 1.0000 → **1.0000** (+0.0000) | 100.00% (150) → **100.00% (150)** (+0.00 pp) | 0.00% → 0.00% | 0.00% → 0.00% | 1.0000 → 1.0000 | 1.0000 → **1.0000** | 0.00% → 0.00% | 0.0% → 0.0% | 100.0% / 100.0% | 1.0000 → 1.0000 | 297.2/1048.1 vs 349.6/436.0 |
| `fresh` | 250 | 0.9440 → **0.9440** (+0.0000) | 40.00% (100) → **40.00% (100)** (+0.00 pp) | 60.00% → 60.00% | 0.00% → 0.00% | 0.9040 → 0.9040 | 1.0000 → **1.0000** | 0.00% → 0.00% | 0.0% → 0.0% | 100.0% / 100.0% | 0.9273 → 0.9273 | 814.8/1090.7 vs 1110.4/1264.5 |
| `ood-unstructured-es-en` | 200 | 0.9772 → **0.9777** (+0.0005) | 87.00% (174) → **88.00% (176)** (+1.00 pp) | 0.00% → 0.00% | 0.00% → 0.00% | 1.0000 → 1.0000 | 0.9863 → **0.9891** | 11.54% → 11.54% | 0.0% → 0.0% | 100.0% / 100.0% | 0.9817 → 0.9817 | 730.6/808.9 vs 1094.1/1189.1 |

\* **Latency note**: Stage 1 ran on Modal `1× H100 SXM 80GB`, whereas Stage 2 ran on HF Jobs `1× RTX PRO 6000 Blackwell PCIe`. Architecture is identical and mean output length is unchanged (`1,889.0` vs. `1,888.8` chars), so latency reflects GPU hardware rather than output bloat.
† Under `strict`, all `394` flagged items (`data/v1`) are compound-vs-split postal span boundary differences (`0` cleartext PII leaks).
‡ On `ood-unstructured-es-en`, `3 / 26` (`11.54%`) flagged `pii_free` items are the same 3 synthetic `gpt-4o-mini` rows that contained invented real-looking PII (`0 / 23 = 0.0%` true over-redaction on genuine PII-free OOD items; `0 / 125 = 0.0%` on `data/v1`).

### OOD Breakdown by Language & Domain (`n = 200`)

| Grouping | `n` | Stage 1 Reward (`clean`) | Stage 2 Reward (`clean`) | Delta |
|---|---:|---:|---:|---:|
| Lang: `es` | 51 | 0.9768 (84.3%, 43/51) | **0.9773 (86.3%, 44/51)** | +0.0005 (+1 clean) |
| Lang: `en` | 90 | 0.9844 (93.3%, 84/90) | **0.9844 (93.3%, 84/90)** | +0.0000 (+0 clean) |
| Lang: `mixed` | 59 | 0.9666 (79.7%, 47/59) | **0.9676 (81.4%, 48/59)** | +0.0010 (+1 clean) |
| Domain: `email` | 25 | 0.9175 (84.0%, 21/25) | **0.9188 (88.0%, 22/25)** | +0.0013 (+1 clean) |
| Domain: `contract` | 20 | 0.9433 (80.0%, 16/20) | **0.9463 (85.0%, 17/20)** | +0.0030 (+1 clean) |
| Domain: `hr` | 47 | 0.9823 (80.8%, 38/47) | **0.9823 (80.8%, 38/47)** | +0.0000 (+0 clean) |
| Domain: `legal` | 18 | 0.9974 (88.9%, 16/18) | **0.9974 (88.9%, 16/18)** | +0.0000 (+0 clean) |
| Domain: `support` | 62 | 0.9949 (96.8%, 60/62) | **0.9949 (96.8%, 60/62)** | +0.0000 (+0 clean) |
| Domain: `ocr` | 28 | 0.9940 (82.1%, 23/28) | **0.9940 (82.1%, 23/28)** | +0.0000 (+0 clean) |

---

## 4. Direct Before → After Audit of Targeted Stage 1 Residual Errors

### A. All 10 Genuine Residual OOD Errors (`10 → 8` Remaining; `2` Fixed to `1.0000` Clean, `0` Worsened)

| Error Category | Item ID | Before (S1) | After (S2) | Status |
|---|---|---|---|---|
| Comma-inverted name (`4 → 2`) | `unstructured-openai-9009-00002` | `rw=0.9698`, `clean=False`, `spur=1`, `coref=1.0000` | `rw=0.9698`, `clean=False`, `spur=1`, `coref=1.0000` | Unchanged (0 leaks) |
| Comma-inverted name (`4 → 2`) | `unstructured-openai-9010-00128` | `rw=0.9394`, `clean=False`, `spur=2`, `coref=1.0000` | `rw=1.0000`, `clean=True`, `spur=0`, `coref=1.0000` | **FIXED (`1.0000` clean)** |
| Comma-inverted name (`4 → 2`) | `unstructured-openai-9011-00000` | `rw=0.9698`, `clean=False`, `spur=1`, `coref=1.0000` | `rw=1.0000`, `clean=True`, `spur=0`, `coref=1.0000` | **FIXED (`1.0000` clean)** |
| Comma-inverted name (`4 → 2`) | `unstructured-openai-9011-00012` | `rw=0.9699`, `clean=False`, `spur=1`, `coref=1.0000` | `rw=0.9699`, `clean=False`, `spur=1`, `coref=1.0000` | Unchanged (0 leaks) |
| Spanish `NIE`/`NIF`/`CIF` label (`4 → 4`) | `unstructured-openai-9009-00050` | `rw=0.9919`, `clean=False`, `spur=0`, `coref=0.9677` | `rw=0.9919`, `clean=False`, `spur=0`, `coref=0.9677` | Unchanged (0 leaks) |
| Spanish `NIE`/`NIF`/`CIF` label (`4 → 4`) | `unstructured-openai-9009-00185` | `rw=0.9951`, `clean=False`, `spur=0`, `coref=0.9804` | `rw=0.9951`, `clean=False`, `spur=0`, `coref=0.9804` | Unchanged (0 leaks) |
| Spanish `NIE`/`NIF`/`CIF` label (`4 → 4`) | `unstructured-openai-9010-00085` | `rw=0.9955`, `clean=False`, `spur=0`, `coref=0.9818` | `rw=0.9955`, `clean=False`, `spur=0`, `coref=0.9818` | Unchanged (0 leaks) |
| Spanish `NIE`/`NIF`/`CIF` label (`4 → 4`) | `unstructured-openai-9010-00195` | `rw=0.9951`, `clean=False`, `spur=0`, `coref=0.9804` | `rw=0.9951`, `clean=False`, `spur=0`, `coref=0.9804` | Unchanged (0 leaks) |
| Literal `\n` unescaping (`2 → 2`) | `unstructured-openai-9009-00242` | `rw=0.9883`, `clean=False`, `spur=0`, `coref=1.0000` | `rw=0.9883`, `clean=False`, `spur=0`, `coref=1.0000` | Unchanged (0 leaks) |
| Literal `\n` unescaping (`2 → 2`) | `unstructured-openai-9011-00026` | `rw=0.9902`, `clean=False`, `spur=0`, `coref=1.0000` | `rw=0.9902`, `clean=False`, `spur=0`, `coref=1.0000` | Unchanged (0 leaks) |

- **Bonus OOD comma-inverted fix on noisy-gold item**: On `unstructured-openai-9011-00112` (one of the 3 synthetic gold entity-ID error rows), Stage 2 also eliminated **both** comma-inverted signature duplications (`[PERSON_1], [PERSON_1]` and `[PERSON_2], [PERSON_2]` → `[PERSON_1]` and `[PERSON_2]`), improving `preservation` `0.6976 → 1.0000` and cutting `spurious` `2 → 0` (score stays `0.0` solely from the synthetic gold entity-ID hard gate).
- **All 16 noisy-gold OOD items preserved (`16 / 16`)**: Stage 2 continues catching all 10 untagged postal addresses, all 3 invented PII on `pii_free` rows, and all 3 gold entity-ID errors.

### B. `heldout-biz-es` Template Audit (`58` Finiquito Comma-Inverted Names & `6` Credit-Note Split Addresses)

| Template (`heldout-biz-es`, `compound`) | `n` | S1 Clean | S2 Clean | S1 Non-Clean → S2 Non-Clean | Fixed | Regressed | Mean Reward (S1 → S2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `heldout_es_credit_note` | 63 | 57 (90.5%) | **57 (90.5%)** | 6 → **6** | **+0** | 0 | 0.9937 → **0.9937** |
| `heldout_es_dispute_escalation` | 62 | 62 (100.0%) | **62 (100.0%)** | 0 → **0** | **+0** | 0 | 1.0000 → **1.0000** |
| `heldout_es_nda_dpa` | 62 | 62 (100.0%) | **62 (100.0%)** | 0 → **0** | **+0** | 0 | 1.0000 → **1.0000** |
| `heldout_es_settlement_finiquito` | 63 | 5 (7.9%) | **17 (27.0%)** | 58 → **46** | **+12** | 0 | 0.9721 → **0.9779** |

- **`58` `heldout_es_settlement_finiquito` comma-inverted items**: **`58 → 46`** remaining (**`12 / 58 = 20.7%` fixed to `1.0000` clean**, `0` regressed). Every fix cleanly collapsed `Registro nominal: [PERSON_2], [PERSON_2].` → `Registro nominal: [PERSON_2].`.
- **`6` `heldout_es_credit_note` split-address items**: **`6 → 6`** (`0` fixed, `0` regressed), consistent with `0` kept groups in `dense_ocr_multiparty_structured`.

---

## 5. Item-by-Item Regression Audit (All 850 Items) & 20-Prompt General Check

### Paired Wins / Ties / Losses (`n = 850`)
- **Exact output identity**: **`810 / 850` (`95.3%`)** byte-for-byte identical to Stage 1 (`40` changed outputs).
- **Under `compound` (`n = 850`)**: **`15` Wins** / **`833` Ties** (`810` identical + `23` formatting/alias-only diffs) / **`2` Losses**; **`clean_proxy`: `+14` Gains / `0` Losses (Net `+14`)**.
- **Under `strict` (`n = 850`)**: **`15` Wins** / **`833` Ties** / **`2` Losses**; **`clean_proxy`: `+2` Gains / `0` Losses (Net `+2`)**.

### Inspection of EVERY Paired Loss (`2 / 850` — Both Benign, Both Stay `clean_proxy=True`)

| Item ID | Slice / Domain | Reward (S1 → S2, Delta) | Clean Proxy | Leak / Coref / Spurious / RT | Root Cause |
|---|---|---|---|---|---|
| `unstructured-openai-9011-00013` | `ood` / `hr/mixed` | `1.0000 → 0.9989` (`-0.0011`) | `True → True` | `1.0` / `1.0` / `0` / `True` | Kept Spanish article `el` outside placeholder (`el [PERSON_1]` vs `[PERSON_1]`, alias drops leading `el`). Zero leak, 100% lossless round-trip. |
| `unstructured-openai-9009-00183` | `ood` / `legal/es` | `1.0000 → 0.9991` (`-0.0009`) | `True → True` | `1.0` / `1.0` / `0` / `True` | Identical benign article boundary (`el [PERSON_1].` vs `[PERSON_1].`). Zero leak, 100% lossless round-trip. |

- **Inspection of all `15` Wins**: `12` `heldout_es_settlement_finiquito` (`+0.0302` to `+0.0303`, `False → True`), `2` OOD comma-inverted items (`unstructured-openai-9010-00128` `+0.0606`, `unstructured-openai-9011-00000` `+0.0302`, both `False → True`), and `1` OOD noisy-punctuation fidelity fix (`unstructured-openai-9011-00095` `+0.0002`, `True → True`, preserved missing `>` verbatim from messy ticket).
- **Inspection of all `23` Changed-Text Ties**: Zero leaks, zero vault failures, zero coref regressions; includes `unstructured-openai-9011-00112` (fixed 2 comma-inverted duplications), cleaner comma-inverted vault aliases on `finiquito` items, and whitespace/newline normalization.

### 20-Prompt ES/EN General-Capability Check

| Category | `n` | Stage 1 Pass / Spurious | Stage 2 Pass / Spurious | Status |
|---|---:|---:|---:|---|
| `math` (EN/ES) | 5 | `4 / 5` (`0` spurious) | `4 / 5` (`0` spurious) | Identical (same single miss `math_es_1`, byte-identical) |
| `qa` (EN/ES) | 5 | `5 / 5` (`0` spurious) | `5 / 5` (`0` spurious) | Identical pass (`0` spurious) |
| `coding` (EN/ES) | 5 | `5 / 5` (`0` spurious) | `5 / 5` (`0` spurious) | Identical pass (`0` spurious) |
| `spanish_business` (ES) | 5 | `5 / 5` (`0` spurious) | `5 / 5` (`0` spurious) | Identical pass (`0` spurious) |
| **Total** | **20** | **`19 / 20` (`0 / 20` spurious)** | **`19 / 20` (`0 / 20` spurious)** | **Zero regression (`10/20` byte-identical, `10/20` minor benign phrasing)** |

---

## 6. Final Verdict: **KEEP**

**Keep `<checkpoints>/grpo-ministral3-8b-r1-lora/` (`checkpoint-203`)** as the active Stage 2 privacy-proxy adapter on top of BF16-merged Stage 1 `checkpoint-2540`. It delivers a clean, zero-regression Pareto improvement (`+14` clean items overall under `compound`, `-17` spurious placeholders, `20.7%` of `finiquito` and `50%` of targeted OOD comma-inverted errors eliminated, plus 2 more spans fixed on `9011-00112`) while preserving **0 / 9,052 cleartext PII leaks**, **0.0% true PII-free over-redaction**, **100.0% vault/round-trip validity**, and **19 / 20 (`0` spurious) general capability** at **$4.78 total spend**.
