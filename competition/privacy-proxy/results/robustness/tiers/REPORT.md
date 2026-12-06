# Two-Tier Leak Scoring, Root-Cause Audit, Name-Variant Fixes & GLiNER Safety Net

Re-scoring and proxy-hardening study over saved predictions for **Galerna Anon 1.0 8B** (`R5-s2`) and the base model (**Ministral 3 8B**). **Update:** `enable_name_variants=True` is now **on by default** in `proxy/outbound_guard.py` (and everywhere the shipped proxy runs); `enable_gliner_guard=False` remains off by default.

> **Caveat on the private human-written stress pack (30 texts):** The name-variant dictionary/rules and the GLiNER threshold were developed while inspecting the private human-written stress pack (30 texts), so the PERSON leak reduction reported on that pack (`3 → 1`) is optimistic until a fresh sealed batch confirms it.

All numbers on the private human-written stress pack (`cliente-dificil`, 30 texts) are reported in aggregate only; per-item detail lives exclusively under `~/halo-comp/data/robustness-private/`.

---

## 1. Two-Tier Leak Taxonomy (`reward/tier_scorer.py`)

- **Tier 1 (Direct identifiers):** `PERSON`, `NIF`, `NIE`, `DNI`, `CIF`, `TAX_ID`, `NSS`, `SSN`, `CCC`, `PASSPORT`, `IBAN`, `BANKACCOUNT`, `BIC`, `CARD`, `PHONE`, `EMAIL`, `ADDRESS` (full street address), `NUM_EXPEDIENTE`, `NCOLEGIADO`, `PLATE`, `VIN`, `REF_CATASTRAL`, `USERNAME`, `PASSWORD`, `IP`, `URL`, `OTHER_ID`. Unknown types default conservatively to Tier 1.
- **Tier 2 (Context / quasi-identifiers):** `CITY`, `STATE`, `ZIPCODE`, `AGE`, `DOB` / `DATE_OF_BIRTH` / `DATE`, `COMPANY` / `ORG` (employers, companies, courts, public institutions, schools/healthcare).

---

## 2. Baseline Two-Tier Leak Counts (Flags Off)

### 2a. Final 3-Seed Eval (`galerna/galerna-anon-eval`, 1,420 docs × 3 seeds, T=0.2)

| Model | Clean Proxy (%) | Blocked | Before Guard T1 items (docs) | Before Guard T2 items (docs) | After Guard T1 items (docs) | After Guard T2 items (docs) |
|---|---:|---:|---:|---:|---:|---:|
| **Galerna Anon 1.0 8B** | **94.88 ± 0.15%** | **0.0 ± 0.0** | **0.0 ± 0.0** (0.0) | **0.0 ± 0.0** (0.0) | **0.0 ± 0.0** (0.0) | **0.0 ± 0.0** (0.0) |
| **Ministral 3 8B (base)** | 13.36 ± 0.23% | 723.67 ± 8.50 | 1,186.33 ± 21.96 (517.67) | 125.67 ± 16.04 (62.00) | 243.00 ± 7.81 (190.33) | 16.00 ± 3.61 (10.00) |

On seed 0 after the outbound guard, the base model's remaining 238 Tier 1 items are `ADDRESS` (226), `BIC` (7), `PERSON` (2), `TAX_ID` (2), `PHONE` (1), and its 17 Tier 2 items are `COMPANY` (17).

### 2b. `messy-dev` (120 docs, R5-s2)

| Stage | Docs w/ T1 | T1 items | T1 breakdown | Docs w/ T2 | T2 items | T2 breakdown |
|---|---:|---:|---|---:|---:|---|
| Before guard | 63 | 94 | `ADDRESS` 81, `PERSON` 9, `EMAIL` 4 | 35 | 58 | `DOB` 48, `COMPANY` 7, `ZIPCODE` 3 |
| After guard | 59 | 82 | `ADDRESS` 78, `EMAIL` 3, `PERSON` 1 | 17 | 24 | `DOB` 14, `COMPANY` 7, `ZIPCODE` 3 |

Clean proxy: **35/120**, blocked: **2**, roundtrip clean: **110/120**, spurious placeholders: **14**. (Saved base-model predictions do not exist for `messy-dev`.)

### 2c. Private Human-Written Stress Pack (`cliente-dificil`, 30 texts, R5-s2; 28 sent, 2 blocked)

| Tier | Leaked items | Covered | Uncovered | Texts affected (of 28 sent) | Breakdown by type |
|---|---:|---:|---:|---:|---|
| **Tier 1 (Direct IDs)** | **29** (23.0%) | 12 | 17 | 18 | `OTHER_ID` 13, `ADDRESS` 6, `PERSON` 3, `NUM_EXPEDIENTE` 3, `PLATE` 2, `CCC` 1, `CARD` 1 |
| **Tier 2 (Context)** | **97** (77.0%) | 91 | 6 | 26 | `CITY` 53, `ORG` 32, `AGE` 6, `STATE` 3, `DOB` 2, `ZIPCODE` 1 |
| **Total** | **126** | 103 | 23 | 27 | — |

Key observation: **0** DNI/NIF/NIE/CIF, IBAN, phone, email, NSS, or passport leaks occur on the private human-written stress pack (30 texts), and **77% (97/126)** of all leaked items are Tier 2 context. Only **3 PERSON** mentions slip through.

---

## 3. Root-Cause Breakdown on the Private Human-Written Stress Pack (R5-s2, Aggregates Only)

### Tier 1 Root Causes (29 items)

| Root cause | Count | Notes |
|---|---:|---|
| `schema_uncovered_id_type` | 14 | Uncovered ID types (`OTHER_ID` 13, `CCC` 1) outside the Halo training schema |
| `model_missed_rural_or_landmark_address` | 6 | Rural/cadastral/intersection/informal street addresses; guard has no address scanner |
| `schema_policy_uncovered_expediente` | 3 | `NUM_EXPEDIENTE`; system prompt Rule 3 explicitly preserves expediente numbers |
| `model_missed_and_guard_gap_plate` | 2 | Spanish vehicle licence plates; guard has no plate scanner |
| `model_missed_initials_and_vault_omission` | 1 | 4-letter initials inside a filename; model also omitted the person's vault entry |
| `model_missed_standalone_diminutive` | 1 | Standalone Spanish diminutive (distinct person from another vault entry) |
| `model_missed_abbreviated_person_name` | 1 | Abbreviated Spanish given name (`Mª ...`) + surname |
| `schema_policy_premasked_id` | 1 | Pre-masked card tail (`**** ...`); system prompt Rule 3 explicitly preserves masked IDs |

Two additional texts were **blocked** by the guard (`unparseable_output`).

### Tier 2 Categories for Review (97 items, no values)

| Tier 2 Category | Count | Root cause |
|---|---:|---|
| `city` | 53 | Standalone city left unmasked by model |
| `public_institution` | 18 | Public bodies, registries, bar/professional associations (Halo convention leaves unmasked) |
| `age` | 6 | Uncovered context type (`AGE`) |
| `court` | 5 | Courts / judicial bodies (Halo convention leaves unmasked) |
| `employer_or_company` | 5 | Private company / employer / HOA missed by model |
| `school_or_healthcare` | 4 | Schools / hospitals / health centres (Halo convention leaves unmasked) |
| `state_province` | 3 | Standalone province/state left unmasked by model |
| `date_of_birth` | 2 | Birth year only (4-digit year without day/month) |
| `zipcode` | 1 | Standalone postal code left unmasked by model |

---

## 4. Opt-In Proxy Improvements: Flags On vs Off

### 4a. Step 3 — Name-Variant Fixes (`proxy/name_variants.py`, **now `enable_name_variants=True` by default**)

Adds three deterministic passes when enabled:
1. Cross-lingual ES ↔ CAT/VAL/EU/GL given-name equivalents and extra diminutives.
2. Spanish given-name abbreviation expansion & detection (`Mª`, `M.ª`, `Fco.`, `Fca.`) with non-person street/institution guards.
3. Vault person initials (3–5 letter ALL-CAPS, dotted initials, and `J. Surname`) guarded against common acronyms.

| Dataset | Config | Clean / Sent | Tier 1 items (PERSON) | Tier 2 items | Guard masks | Over-masked / Spurious | Roundtrip clean | Merged entities |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1,420 docs (3-seed)** | `flags_off` | 94.88 ± 0.15% | 0.0 (0.0) | 0.0 | 0 / 0 / 0 | 0 new | 99.70 ± 0.04% | — |
| **1,420 docs (3-seed)** | `name_variants=True` | **94.88 ± 0.15%** | **0.0 (0.0)** | **0.0** | **0 / 0 / 0** | **0 new** | **99.70 ± 0.04%** | — |
| **`messy-dev` (120)** | `flags_off` | 35/120 | 82 (1) | 24 | 40 | 14 spurious | 110/120 | — |
| **`messy-dev` (120)** | `name_variants=True` | **35/120** | **82 (1)** | **24** | **40** | **14 spurious** | **110/120** | — |
| **Private stress pack (30)** | `flags_off` | 28 sent, 2 blocked | 29 (3) | 97 | 39 | 10 over-masked | 22/28 | 15 |
| **Private stress pack (30)** | `name_variants=True` | 28 sent, 2 blocked | **27 (1)** | 97 | 41 | **10 over-masked** | **22/28** | 16 |

`enable_name_variants=True` cuts PERSON leaks on the private human-written stress pack from **3 → 1** with **0 false positives** on the 1,420-doc 3-seed eval (4,260 runs), **0** on `messy-dev`, and **0** new over-masks on the private stress pack (at the cost of +1 merged entity where the standalone diminutive matched a cross-lingual vault entry).

### 4b. Step 4 — GLiNER Safety Net (`proxy/gliner_guard.py`, flag `enable_gliner_guard=False` by default)

Runs `urchade/gliner_multi_pii-v1` in overlapping windows over the outgoing masked text and masks confident `person` spans that do not touch placeholders, non-person contexts, or institutions.

Threshold sweep on the private human-written stress pack (30 texts, `nv=False` vs `nv=True`):

| Threshold | `nv=False`: T1 (PERSON) | `nv=False`: Over-masked | `nv=False`: Merged | `nv=False`: Guard masks | `nv=True`: T1 (PERSON) | `nv=True`: Guard masks |
|---:|---:|---:|---:|---:|---:|---:|
| 0.40 | 27 (1) | 10 | 15 | 58 | 27 (1) | 58 |
| **0.50 (tuned)** | **27 (1)** | **10** | **15** | **53** | **27 (1)** | **53** |
| 0.60 | 28 (2) | 10 | 15 | 49 | 27 (1) | 50 |
| 0.70 | 29 (3) | 10 | 15 | 45 | 27 (1) | 47 |
| 0.80 | 29 (3) | 10 | 15 | 43 | 27 (1) | 45 |
| 0.90 | 29 (3) | 10 | 15 | 40 | 27 (1) | 42 |
| 0.95 | 29 (3) | 10 | 15 | 39 | 27 (1) | 41 |

At the tuned threshold (**0.50**), GLiNER alone (`nv=False`) also cuts PERSON leaks on the private human-written stress pack from **3 → 1** with **0 new over-masked `no_tocar` items**, **0 roundtrip regressions**, and **0 new merged entities** (`15 → 15`), while adding 14 total guard masks (39 → 53) across the 28 sent texts.

### 4c. Both Flags Together & GLiNER Replay on Synthetic Sets (HF Job `6b1365365f905d980058209f`, `cpu-upgrade`, 538.3 s)

Uploaded only code and synthetic outputs (`messy-dev` + `galerna/galerna-anon-eval` seed 0); the private human-written stress pack was never uploaded.

#### `messy-dev` (120 docs, `R5-s2`)

| Config | Clean proxy | Wins / Losses vs off | After-guard T1 (PERSON) | Spurious placeholders (docs) | New guard masks (docs) |
|---|---:|---:|---:|---:|---:|
| `flags_off` | 35/120 (29.17%) | — | 82 (1) | 14 (12) | 0 (0) |
| `name_variants_only` | 35/120 (29.17%) | 0 / 0 | 82 (1) | 14 (12) | 0 (0) |
| `gliner_only` (`thr=0.50`) | 35/120 (29.17%) | 0 / 0 | 82 (1) | 16 (14) | 3 (3) |
| `gliner_only` (`thr=0.70`) | 35/120 (29.17%) | 0 / 0 | 82 (1) | 15 (13) | 2 (2) |
| `gliner_only` (`thr=0.90`) | 35/120 (29.17%) | 0 / 0 | 82 (1) | 15 (13) | 1 (1) |
| `both_on` (`thr=0.50`) | 35/120 (29.17%) | 0 / 0 | 82 (1) | 16 (14) | 3 (3) |

#### `galerna/galerna-anon-eval` (1,420 docs, seed 0)

| Config | Clean proxy (%) | Clean losses vs off | After-guard T1 | Spurious placeholders (docs) | New guard masks (docs) | `adversarial-nonpii` clean |
|---|---:|---:|---:|---:|---:|---:|
| `flags_off` | **1,345/1,420 (94.72%)** | — | 0 | 44 (38) | 0 (0) | **150/150** |
| `name_variants_only` | **1,345/1,420 (94.72%)** | **0** | 0 | **44 (38)** | **0 (0)** | **150/150** |
| `gliner_only` (`thr=0.50`) | 1,273/1,420 (89.65%) | 72 | 0 | 307 (106) | 263 (75) | 143/150 |
| `gliner_only` (`thr=0.60`) | 1,280/1,420 (90.14%) | 65 | 0 | 297 (99) | 253 (68) | 148/150 |
| `gliner_only` (`thr=0.70`) | 1,290/1,420 (90.85%) | 55 | 0 | 287 (89) | 243 (58) | 150/150 |
| `gliner_only` (`thr=0.80`) | 1,296/1,420 (91.27%) | 49 | 0 | 272 (82) | 228 (50) | 150/150 |
| `gliner_only` (`thr=0.90`) | 1,319/1,420 (92.89%) | 26 | 0 | 248 (59) | 204 (27) | 150/150 |
| `both_on` (`thr=0.50`) | 1,273/1,420 (89.65%) | 72 | 0 | 307 (106) | 263 (75) | 143/150 |

#### Private Human-Written Stress Pack Summary — All 4 Flag Combinations (at `thr=0.50`)

| Config | T1 items (PERSON) | T2 items | Total | Over-masked | Roundtrip clean | Merged entities |
|---|---:|---:|---:|---:|---:|---:|
| `flags_off` | 29 (3) | 97 | 126 | 10 | 22/28 | 15 |
| `name_variants_only` | **27 (1)** | 97 | **124** | **10** | **22/28** | 16 |
| `gliner_only` (`thr=0.50`) | **27 (1)** | 97 | **124** | **10** | **22/28** | **15** |
| `both_on` (`thr=0.50`) | **27 (1)** | 97 | **124** | **10** | **22/28** | 16 |

**Decision takeaway:** `enable_name_variants=True` delivers the PERSON leak reduction on the private human-written stress pack (`3 → 1`, subject to the caveat above that the rules/dictionary were developed while looking at those 30 texts) with **0 false positives** across all 3 seeds of the 1,420 eval docs and 120 `messy-dev` docs. It is now **enabled by default** in `proxy/outbound_guard.py`. By contrast, `enable_gliner_guard=True` at the `0.50` threshold required to catch those same misses drops 1,420-doc clean rate by **-5.07 pp** (`94.72% → 89.65%`, 72 clean losses, 263 false-positive masks, and `7` false positives on `adversarial-nonpii`), so `enable_gliner_guard=False` stays off by default.

### 4d. 3-Seed Published-Numbers Verification with New Default (HF Job `6b137e975f905d9800587da1`, `cpu-upgrade`, 47.8 s)

Replayed all 3 final seeds (`0, 1, 2`) on `galerna/galerna-anon-eval` (1,420 docs each, synthetic data only) calling `guard_outbound(source, output)` with its new defaults (`enable_name_variants=True`, `enable_gliner_guard=False`):

| Metric | Published (`enable_name_variants=False`) | Replayed (`enable_name_variants=True` default, mean ± std) | Delta |
|---|---:|---:|---:|
| Clean proxy (%) | 94.88% | **94.88 ± 0.15%** | 0.00 |
| Round-trip clean (%) | 99.70% | **99.70 ± 0.04%** | 0.00 |
| Leaks before guard (docs) | 0 | **0.0 ± 0.0** | 0.00 |
| Leaks after guard (docs) | 0 | **0.0 ± 0.0** | 0.00 |
| Blocked (docs) | 0 | **0.0 ± 0.0** | 0.00 |
| Total guard masks | 0 | **0.0 ± 0.0** | 0.00 |
