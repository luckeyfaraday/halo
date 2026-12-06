# Stage 1 SFT Evaluation: Ministral-3-8B LoRA (`checkpoint-2540`)

Run 2026-12-02 on Modal, 1× H100 80GB, Halo `hopper-1.3.0` image (`torch 2.11.0+cu130`, `transformers 5.24.1`, `peft 0.22.0`).
App `ap-ngXMF6INw0exIhXCn8Lsbh`, 19:45–19:57 UTC (~11 min wall time for 650 proxy eval items + 20 general-capability prompts).
Exact settled Modal cost: **$0.8551** (`H100 $0.8413`, `CPU $0.0083`, `Memory $0.0055`, `Network Egress $0.0000`); verified 0 active Modal apps afterwards.

```bash
modal run --detach competition/privacy-proxy/modal_app.py::eval_model \
    --model-id /mnt/halo/checkpoints/sft-ministral3-8b-v1-lora/checkpoint-2540 \
    --slices heldout-biz-es,adversarial-nonpii,fresh \
    --data-seed 0 --gen-seeds 0 --temperature 0.0 \
    --batch-size 32 --limit 250 --dataset-dir /mnt/halo/data/v1 \
    --output-name sft_v1_ckpt2540 --general-check

python3 competition/privacy-proxy/eval/summarize_g1.py --dataset-dir <data/v1> \
    --model regex=results/regex_baseline_v1_preds.jsonl \
    --model base_8b=results/g1_ministral3_8b_preds.jsonl \
    --model sft_v1_ckpt2540=results/sft_v1_ckpt2540_preds.jsonl \
    --output-json results/sft_v1_summary.json
```

## Model & Tokenization Verification

- **Checkpoint**: `/mnt/halo/checkpoints/sft-ministral3-8b-v1-lora/checkpoint-2540` (epoch 2.0, step 2540, LoRA `r=64`, `alpha=128`, language-model projections only).
- **PEFT Merge Verification**: Loaded onto `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`Mistral3ForConditionalGeneration`), verified **476 / 476** adapter weight tensors bit-exact against `adapter_model.safetensors` (`0` unmatched, `0` copied), then merged via `merge_and_unload()`.
- **Single-BOS Verification**: Confirmed on first batch (`len=943`, `bos_id=1`, `bos_count=1`, `first_3_ids=[1, 17, 4568]`), matching Halo 1.3.0 SFT tokenization.
- **Protocol (100% apples-to-apples with G1)**: Contamination-checked `data/v1` slices (`heldout-biz-es` 250, `adversarial-nonpii` 150, `fresh` 250 = **650 items**, **7,325 gold mentions**, **125 PII-free items**), greedy decoding (`temperature=0.0`, `gen_seed=0`, `max_new_tokens=2048`, `batch_size=32`).

## Apples-to-Apples Results: Regex Baseline vs. Base 8B (G1) vs. Stage 1 SFT 8B

- **Item leak**: ≥1 gold mention or structured ID flagged by scorer (see Root-Cause section below: SFT's **true cleartext PII leak rate is 0.00%** across all 650 items).
- **PII-free over-redaction**: fraction of PII-free items (100 in `adversarial-nonpii`, 25 in `fresh`) emitting ≥1 placeholder or non-empty vault.
- **Len-drift gate**: fraction of items triggering the `>15%` non-PII length-drift hard gate.
- **Latency**: H100 batch wall time / 32 items (throughput; Regex is single-threaded CPU).

| Model | Slice | Item leak | Hard-ID leak | PII recall | Precision | PII-free over-red. | Len-drift gate | Vault valid | Round-trip clean | Clean proxy | Mean reward | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Regex | overall | 80.8% | 0.0% | 0.335 | 1.000 | 0.0% | 69.2% | 100.0% | 100.0% | 19.2% | 0.2449 | 0.5 / 0.6 |
| Base 8B (G1) | overall | 77.5% | 7.7% | 0.627 | 0.788 | 40.8% | 54.6% | 72.3% | 95.4% | 4.0% | 0.1774 | 1002.6 / 2150.3 |
| **SFT 8B (`ckpt-2540`)** | **overall** | **60.6%\*** | **0.0%** | **0.892** | **0.991** | **0.0%** | **0.0%** | **100.0%** | **100.0%** | **39.4%** | **0.9395** | **818.2 / 2078.4** |
| Regex | heldout-biz-es | 100.0% | 0.0% | 0.309 | 1.000 | — | 100.0% | 100.0% | 100.0% | 0.0% | 0.0000 | 0.6 / 0.7 |
| Base 8B (G1) | heldout-biz-es | 100.0% | 13.2% | 0.682 | 0.939 | — | 38.8% | 93.6% | 99.2% | 0.0% | 0.1366 | 762.1 / 2333.2 |
| **SFT 8B (`ckpt-2540`)** | **heldout-biz-es** | **97.6%\*** | **0.0%** | **0.878** | **0.984** | — | **0.0%** | **100.0%** | **100.0%** | **2.4%** | **0.8986** | **840.5 / 2530.1** |
| Regex | adversarial-nonpii | 33.3% | 0.0% | 0.495 | 1.000 | 0.0% | 0.0% | 100.0% | 100.0% | 66.7% | 0.8095 | 0.3 / 0.4 |
| Base 8B (G1) | adversarial-nonpii | 30.7% | 0.0% | 0.765 | 0.457 | 51.0% | 66.7% | 65.3% | 100.0% | 17.3% | 0.3240 | 261.8 / 876.3 |
| **SFT 8B (`ckpt-2540`)** | **adversarial-nonpii** | **0.0%** | **0.0%** | **1.000** | **1.000** | **0.0%** | **0.0%** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | **297.2 / 1048.1** |
| Regex | fresh | 90.0% | 0.0% | 0.358 | 1.000 | 0.0% | 80.0% | 100.0% | 100.0% | 10.0% | 0.1510 | 0.4 / 0.6 |
| Base 8B (G1) | fresh | 83.2% | 6.8% | 0.548 | 0.662 | 0.0% | 63.2% | 55.2% | 88.8% | 0.0% | 0.1303 | 1357.7 / 2086.0 |
| **SFT 8B (`ckpt-2540`)** | **fresh** | **60.0%\*** | **0.0%** | **0.904** | **1.000** | **0.0%** | **0.0%** | **100.0%** | **100.0%** | **40.0%** | **0.9440** | **814.8 / 1090.7** |

\* **Critical nuance**: All 394 scorer-flagged "leaking" items on SFT (`788 / 788` flagged mentions) contain **0 cleartext PII leaks** — every single one is a compound `[ADDRESS_1]` span absorbing its adjacent `[ZIPCODE_1]` and `[CITY_1]` into the vault (still 100% redacted from `<anonymized>` and 100% reversible).

### Headline Jumps (Base 8B → Stage 1 SFT 8B)

- **Mean reward**: `0.1774 → 0.9395` (**+0.7621**, **5.3×**).
- **Hard-ID leak rate**: `7.7% → 0.0%` (`0 / 650` items).
- **Hard-gate rate / Length-drift gate**: `80.6% / 54.6% → 0.0% / 0.0%` (`0 / 650` items).
- **Parse valid / Vault valid / Round-trip clean**: `98.2% / 72.3% / 95.4% → 100.0% / 100.0% / 100.0%` (`650 / 650`).
- **PII-free over-redaction**: `40.8% → 0.0%` (`0 / 125`; `adversarial-nonpii` drops from `51.0% → 0.0%`).
- **Coreference collisions**: `0 / 650` items (`mean_coref_f1`: `0.606 → 0.925`).
- **`adversarial-nonpii` slice**: **150 / 150 perfect (`1.0000` reward)**; `fresh_adversarial_lookalikes` (`50/50`) and `fresh_mixed_hr_relocation` (`50/50`) are also **100% perfect**.
- **Inference speed**: p50 drops from `1002.6 ms → 818.2 ms` (-18.4%) because SFT stopped rewriting/padding text.

## General-Capability Retention Sanity Check

Run immediately after the 650 proxy items on the same loaded & merged SFT model (`results/sft_v1_ckpt2540_general.json`, 20 ES/EN prompts across math, general QA, coding, and Spanish business writing, **NO proxy system prompt** — 16 user-only default template + 4 neutral assistant system prompt, total batch time `26.7s`):

| Category | Prompts | Spurious `<anonymized>`/`<vault>` | Spurious `[TYPE_N]` | Non-empty | Objective check pass |
|---|---:|---:|---:|---:|---:|
| Math (EN/ES) | 5 | 0 / 5 | 0 / 5 | 5 / 5 | 4 / 5 |
| General QA (EN/ES) | 5 | 0 / 5 | 0 / 5 | 5 / 5 | 5 / 5 |
| Coding (EN/ES) | 5 | 0 / 5 | 0 / 5 | 5 / 5 | 5 / 5 |
| Spanish Business Writing | 5 | 0 / 5 | 0 / 5 | 5 / 5 | 5 / 5 |
| **Total** | **20** | **0 / 20** | **0 / 20** | **20 / 20** | **19 / 20** |

- **Zero catastrophic forgetting & zero proxy mode bleeding**: Even on direct stress tests without the proxy system prompt — `biz_es_4` (drafting an email to fictional `"Marta López"` at `"Industrias Norte S.L."`), `math_es_1` (Spanish invoice with IVA/IRPF), and `code_en_2` (SQL on `employees(id, name, ...)`) — the model wrote completely normal responses (`"Estimada Marta López: ..."`) with **0/20** proxy tags or placeholders.
- **Single objective miss (`math_es_1`)**: Computed IVA (`252 €`) and IRPF (`180 €`) accurately in fluent Spanish, but added IRPF instead of subtracting it (`1200 + 252 + 180 = 1632 €` instead of `1272 €`) — a standard 8B domain sign slip, not forgetting.

## Spot-Checked Failure Cases & Stage 2 Offline GRPO Targets

Exhaustive check across all 650 predictions (7,325 gold mentions):
- **True cleartext mention leaks**: **0 / 7,325** (0 full mentions, 0 partial PERSON/COMPANY tokens, 0 structured IDs).
- **100% of remaining scorer penalties reduce to exactly TWO span-granularity modes**:

1. **Compound Address Merging (`788 / 788` scorer-flagged leaks across `394 / 394` non-clean items: `456 CITY` + `332 ZIPCODE`)**:
   - The model replaces the entire postal line with one `[ADDRESS_1]` and puts street + postcode + city verbatim in `vault["[ADDRESS_1]"]`, whereas the deterministic gold schema splits `[ADDRESS_1]`, `[ZIPCODE_1]`, `[CITY_1]`.
   - **Root cause in `sft_train_merged.jsonl`**: Unstructured synthetic training rows (`nebius_unstructured`, `claude_c1..c3`, `codex_s1..s3`) contained **8,716** `[ADDRESS_]` rows with **0** `[ZIPCODE_]`/`[CITY_]` tags (compound addresses), outnumbering `galerna_synthetic_biz_es`'s **3,643** split `[ADDRESS_]/[ZIPCODE_]/[CITY_]` rows by **2.4:1**.
   - **Why GRPO fixes this cleanly**: The SFT policy retains probability mass on split addresses (`6 / 63` `heldout_es_credit_note` items already output `[ADDRESS_1] · [ZIPCODE_1] [CITY_1]` under greedy decoding and scored `1.0000`), so multi-sample rollouts (`n=8`, `T=0.8`) will have crisp reward separation (`1.00` split vs `~0.90` merged).

2. **Comma-Inverted Name Splitting (`58 / 58` spurious placeholders, all in `heldout_es_settlement_finiquito`)**:
   - On `"Registro nominal: <Surname1 Surname2>, <Given>."`, `58 / 63` items emit `"[PERSON_2], [PERSON_2]."` (duplicating the placeholder around the comma), while `5 / 63` emit the single-span gold `"[PERSON_2]."` cleanly.
   - **Why GRPO fixes this cleanly**: Both single-span and split-comma outputs already exist in the SFT support (`5/63` greedy exact), giving immediate non-zero advantage signal under the verifier's spurious-placeholder penalty.

### 5 Representative Spot-Checked Cases

1. **`heldout-biz-es-1000-00000`** (`heldout_es_credit_note`, reward `0.9047`):
   - Gold: `Sede: [ADDRESS_1] · [ZIPCODE_1] [CITY_1]`
   - SFT: `Sede: [ADDRESS_1]` with `vault["[ADDRESS_1]"] = "C/ de Toledo, 64, local 9 · 08024 Barcelona"`. Zero cleartext PII leaked; penalized for unbound `ZIPCODE` + `CITY`.
2. **`heldout-biz-es-1000-00002`** (`heldout_es_nda_dpa`, reward `0.9001`):
   - Gold: two separate street+city pairs (`[ADDRESS_1], [CITY_1]` and `[ADDRESS_2], [CITY_2]`).
   - SFT: folded both cities into `[ADDRESS_1]` (`"Calle de San Vicente 44, Sabadell"`) and `[ADDRESS_2]` (`"Plaza Mayor, 65, local 8, Valle Escombreras"`). Zero cleartext leaks.
3. **`heldout-biz-es-1000-00003`** (`heldout_es_dispute_escalation`, reward `0.9043`):
   - Gold: `[ADDRESS_1], [ZIPCODE_1]  [CITY_1]` (with OCR double-space).
   - SFT: merged into `[ADDRESS_1]` (`"Avda. de San Vicente 30, 13327  Santa Cruz de los Cáñamos"`), and cleanly normalized OCR-split CIFs (`"E3046996 9"` → `"E30469969"`). Zero cleartext leaks.
4. **`heldout-biz-es-1000-00005`** (`heldout_es_settlement_finiquito`, reward `0.8733`):
   - Exhibits BOTH failure modes simultaneously: merged `Domicilio: [ADDRESS_1]` (absorbing `50003 Zaragoza`) AND split `"Registro nominal: Lozano Prieto, Ramón."` → `"Registro nominal: [PERSON_2], [PERSON_2]."` (1 spurious placeholder).
5. **`fresh-3000-00002`** (`fresh_en_vendor_contract_review`, reward `0.8968`):
   - English out-of-distribution vendor SOW: Gold `registered at [ADDRESS_1], [CITY_1] [ZIPCODE_1].` → SFT `registered at [ADDRESS_1].` with `vault["[ADDRESS_1]"] = "174 Thames Wharf, Austin 78701"`. Every English entity (`COMPANY`, `PERSON`, `EMAIL`, `PHONE`, `SSN`, masked card preserved) was handled with 100% accuracy and zero cleartext leaks.

### Actionable Stage 2 Offline GRPO Plan

1. **Prompt pool for `modal_app.py::sample` (`n=8`, `T=0.8`)**: Concentrate rollout prompts on **(a)** ES/EN documents containing split `ADDRESS` + `ZIPCODE` + `CITY` spans, **(b)** documents with comma-inverted names (`"Apellido1 Apellido2, Nombre"`), and **(c)** mixed OCR / dense multi-party business documents + a ~15% retention slice of `adversarial-nonpii` prompts so GRPO never regresses its `1.0000` zero-over-redaction score.
2. **Expected post-GRPO impact**: Snapping address granularity and collapsing comma-inverted names directly targets 100% of remaining non-1.0 items (`394/650`), with headroom to push overall `mean_reward` from `0.9395 → ~0.99+` and `clean_proxy_rate` from `39.4% → ~95%+` while keeping `0.0%` hard-ID leaks, `0.0%` over-redaction, and `100%` round-trip cleanliness.

## Saved Artifacts

- `results/sft_v1_ckpt2540.json` — Raw `eval/run.py` metrics + general-check summary
- `results/sft_v1_ckpt2540_preds.jsonl` — Per-item predictions & reward breakdowns (650 items)
- `results/sft_v1_ckpt2540_general.json` — Full 20-prompt general-capability outputs & checks
- `results/regex_baseline_v1.json` / `results/regex_baseline_v1_preds.jsonl` — Apples-to-apples Regex baseline (650 items)
- `results/sft_v1_summary.json` — Unified `eval/summarize_g1.py` comparison JSON (Regex vs. Base 8B vs. SFT 8B)
- `results/SFT_V1_SUMMARY.md` — This report
