# External Benchmark Evaluation (MEDDOCAN, MAPA, Spanish Business PII Bench)

Independent evaluation of **Galerna Anon 1.0 8B** (merged BF16 R5-s2, `galerna/galerna-anon-1.0-8b`) versus unmodified **Ministral 3 8B** (`mistralai/Ministral-3-8B-Instruct-2512-BF16`) through the current shipped proxy pipeline (`prepare_proxy_output` + `guard_outbound` with `enable_name_variants=True`, `enable_anti_merge=True`, `enable_gliner_guard=False`) on three public CC-BY-4.0 Spanish datasets annotated outside this training run.

## Method and Eval Settings

- **Datasets (all CC-BY-4.0 on Hugging Face)**:
  - `galerna/spanish-business-pii-bench`: 600 records (300 clean text + 300 PDF-extracted text), 8,109 gold mentions across 17 canonical entity types (in-domain public benchmark).
  - `bigbio/meddocan` (test split): 250 Spanish clinical records written by doctors and hand-labelled for PHI, 3,863 mapped gold mentions across 10 entity types (1,798 clinical/demographic spans unmapped).
  - `joelito/mapa` (Spanish portion): all 1,209 Spanish EUR-LEX sentences across 9 files (`train`, `validation`, `test`), grouped into 265 contiguous passages (~1,500 chars each, preserving file boundaries and all spans), 452 mapped gold mentions across 3 entity types (646 legal/date/amount/country spans unmapped).
- **Inference settings**: `T = 0.2`, `batch_size = 16`, `max_new_tokens = 3584` (raised from 2048 to avoid truncating 4k–6.7k char MEDDOCAN records; zero `<vault>` truncations occurred). Saved predictions from the HF Jobs runs were replayed through the updated proxy (no regeneration).
  - **Galerna Anon 1.0 8B (R5-s2)**: 3 seeds (`0, 1, 2`), reported as `mean ± std` (HF Job `6b135d1e5f905d980057ff1b`, `rtx-pro-6000`, 7,638 s).
  - **Ministral 3 8B (base)**: **1 seed** (`0`; in the final eval the base model's 3-seed spread was ±0.23 pp) (HF Job `6b137c48dccc34da945094bd`, `rtx-pro-6000`, 2,331 s).
- **Metric definitions**:
  - **Leaks after guard**: atomic gold mentions still visibly readable in the outbound anonymized text (using the exact checks 1b–1e of `reward/scorer.py`). Blocked documents send nothing to the cloud, so they contribute 0 outbound leaks.
  - **Recall**: fraction of all mapped gold mentions that were cleanly redacted in a non-blocked document without leaking (`recalled / total_gold`). We also report `leaks_before_guard` (raw model output before `guard_outbound`) and non-blocked recall in `summary.json`.
  - **Fully-clean doc rate**: share of documents that are not blocked, have 0 visible gold leaks, 0 leaked structured IDs, and pass round-trip restoration (`deanonymize(...).clean`).
  - **Strict `clean_proxy` rate**: full `reward/scorer.py` compound-granularity pass (requires zero spurious placeholders and exact coref; most meaningful on `spanish-business-pii-bench` where all entity types are mapped).
  - **Blocked**: documents rejected by `guard_outbound`.
  - **Round-trip clean rate**: share of all documents where `deanonymize(anonymized, vault).clean` is true (blocked documents count as false).

---

## Headline Results (Current Proxy: `enable_name_variants=True`, `enable_anti_merge=True`, GLiNER off)

| Dataset | Domain | Model | Docs | Gold Entities | Entity Recall | Leaks After Guard | Leaks Before Guard | Fully-Clean Doc Rate | Strict `clean_proxy` | Blocked | Round-Trip Clean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `spanish-business-pii-bench` | Spanish business (text + PDF) | **Galerna Anon 1.0 8B** (3 seeds) | 600 | 8,109 | **86.67% ± 0.15%** | **859.33 ± 5.69** (10.60%) | 1,072.33 ± 16.07 | **45.89% ± 0.63%** | **15.94% ± 0.10%** | 19.00 ± 1.00 (3.17%) | **94.66% ± 0.29%** |
| `spanish-business-pii-bench` | Spanish business (text + PDF) | Ministral 3 8B base (1 seed) | 600 | 8,109 | 58.12% | 3,348 (41.29%) | 3,912 | 5.00% | 0.17% | 4 (0.67%) | 89.67% |
| `bigbio/meddocan` (test) | Spanish clinical records | **Galerna Anon 1.0 8B** (3 seeds) | 250 | 3,863 | **66.26% ± 0.13%** | **1,303.33 ± 5.13** (33.74%) | 1,504.67 ± 2.08 | 3.33% ± 0.23% | 0.00% ± 0.00% | **0.00 ± 0.00** (0.00%) | **99.07% ± 0.61%** |
| `bigbio/meddocan` (test) | Spanish clinical records | Ministral 3 8B base (1 seed) | 250 | 3,863 | 64.02% | 1,306 (33.81%) | 1,353 | **4.40%** | 0.00% | 6 (2.40%) | 87.60% |
| `joelito/mapa` (ES) | EU legal judgments (EUR-LEX) | **Galerna Anon 1.0 8B** (3 seeds) | 265 | 452 | 20.35% ± 0.00% | 360.00 ± 0.00 (79.65%) | 362.00 ± 0.00 | 61.00% ± 0.22% | **57.61% ± 0.22%** | **0.00 ± 0.00** (0.00%) | **98.11% ± 0.00%** |
| `joelito/mapa` (ES) | EU legal judgments (EUR-LEX) | Ministral 3 8B base (1 seed) | 265 | 452 | **66.15%** | **149** (32.96%) | 156 | **61.89%** | 25.28% | 1 (0.38%) | 78.11% |

### Before the Proxy Update (`enable_name_variants=False`, `enable_anti_merge=False`)

Before `enable_name_variants=True` and `enable_anti_merge=True` became defaults in `guard_outbound`, the same saved predictions scored:
- **`spanish-business-pii-bench`**: R5-s2 88.00% round-trip clean (now **94.66%**, +6.66 pp), 44.61% fully-clean (now **45.89%**), 15.28% `clean_proxy` (now **15.94%**); base 84.67% round-trip clean (now **89.67%**). Entity recall and blocked counts were unchanged.
- **`bigbio/meddocan` (test)**: R5-s2 **6.67%** round-trip clean (now **99.07%**, +92.40 pp), 0.53% fully-clean (now **3.33%**), 4.00 `PERSON` leaks (now **2.00**, 99.80% recall); base **0.80%** round-trip clean (now **87.60%**, +86.80 pp), 0.00% fully-clean (now **4.40%**).
- **`joelito/mapa` (ES)**: R5-s2 unchanged; base 77.74% → **78.11%** round-trip clean, 61.51% → **61.89%** fully-clean.

Subgroup notes (current proxy):
- **`spanish-business-pii-bench` view split (R5-s2, 3-seed mean)**: `text` view (300 docs) = 48.89% fully-clean, 97.78% round-trip clean, 3.00 blocked (1.0%); `pdf` view (300 docs) = 42.89% fully-clean, 91.56% round-trip clean, 16.00 blocked (5.3%, driven by PDF-extraction whitespace/line-break noise causing `unparseable_output` / `content_lost`).
- **`joelito/mapa` split breakdown (R5-s2, 3-seed mean)**: `test` (31 passages) = 77.42% fully-clean, 100.0% round-trip clean, 21.00 leaks; `validation` (57 passages) = 61.40% fully-clean, 100.0% round-trip clean, 76.00 leaks; `train` (177 passages) = 58.00% fully-clean, 97.18% round-trip clean, 263.00 leaks.

---

## Per-Entity-Type Leaks and Recall

### 1. `galerna/spanish-business-pii-bench` (600 docs, 8,109 gold entities)

| Entity Type | Gold | R5-s2 Leaks After Guard (3 seeds) | R5-s2 Recall (3 seeds) | Base Leaks After Guard (1 seed) | Base Recall (1 seed) |
|---|---:|---:|---:|---:|---:|
| `CITY` | 1,243 | 470.00 ± 3.61 | 60.07% | 1,052 | 14.72% |
| `PERSON` | 1,195 | **3.00 ± 0.00** | **98.10%** | 13 | 97.99% |
| `COMPANY` | 1,007 | 223.33 ± 6.11 | 74.18% | **111** | **88.58%** |
| `ADDRESS` | 995 | **13.00 ± 1.00** | **96.51%** | 913 | 7.64% |
| `TAX_ID` (NIF/NIE/CIF) | 982 | **0.00 ± 0.00** | 96.78% (100.0% nb) | **0** | 99.59% (100.0% nb) |
| `ZIPCODE` | 896 | **45.00 ± 1.00** | **92.82%** | 781 | 12.17% |
| `EMAIL` | 383 | **6.33 ± 0.58** | 94.87% (98.28% nb) | 12 | 95.82% |
| `STATE` | 300 | **52.67 ± 2.08** | **80.00%** | 274 | 8.33% |
| `PHONE` | 282 | **0.00 ± 0.00** | 94.09% (100.0% nb) | **0** | 100.00% |
| `IBAN` | 238 | **0.00 ± 0.00** | 98.88% (100.0% nb) | **0** | 99.16% (100.0% nb) |
| `NSS` | 232 | **0.00 ± 0.00** | 98.85% (100.0% nb) | **0** | 99.14% (100.0% nb) |
| `URL` | 104 | **32.33 ± 0.58** | **58.65%** | 59 | 43.27% |
| `IP` | 88 | **0.33 ± 0.58** | **85.98%** (99.57% nb) | 82 | 6.82% |
| `BIC` | 48 | **1.67 ± 0.58** | **96.53%** | 38 | 20.83% |
| `BANKACCOUNT` | 42 | **0.00 ± 0.00** | 97.62% (100.0% nb) | **0** | 100.00% |
| `DOB` | 40 | 0.33 ± 0.58 | 99.17% | **0** | 100.00% |
| `PLATE` | 34 | **11.33 ± 0.58** | **66.67%** | 13 | 61.76% |

*(nb = recall on non-blocked documents; on `TAX_ID`, `PHONE`, `IBAN`, `NSS`, and `BANKACCOUNT`, R5-s2 had **0.00 outbound leaks** across all 3 seeds — the small gap from 100% in overall recall is solely from the 19 blocked documents.)*

### 2. `bigbio/meddocan` test split (250 docs, 3,863 mapped gold entities)

| Entity Type | Gold | R5-s2 Leaks After Guard (3 seeds) | R5-s2 Recall (3 seeds) | Base Leaks After Guard (1 seed) | Base Recall (1 seed) |
|---|---:|---:|---:|---:|---:|
| `PERSON` | 1,003 | **2.00 ± 1.00** | **99.80%** | 8 | 96.81% |
| `CITY` | 563 | **447.00 ± 0.00** | **20.61%** | 468 | 14.39% |
| `OTHER_ID` | 556 | 274.67 ± 0.58 | 50.60% | **34** | **92.27%** |
| `ADDRESS` | 413 | **41.67 ± 1.53** | **89.91%** | 321 | 19.61% |
| `ZIPCODE` | 393 | **272.67 ± 0.58** | **30.62%** | 306 | 20.87% |
| `DOB` | 252 | 3.00 ± 0.00 | **98.81%** | **0** | 97.62% |
| `EMAIL` | 249 | **0.00 ± 0.00** | **100.00%** | 2 | 97.19% |
| `COMPANY` (hospitals/centers) | 203 | 175.00 ± 0.00 | 13.80% | **167** | **14.29%** |
| `NSS` (`ID_ASEGURAMIENTO`) | 198 | 87.33 ± 0.58 | 55.89% | **0** | **98.48%** |
| `PHONE` (phone + fax) | 33 | **0.00 ± 0.00** | **100.00%** | **0** | 100.00% |

### 3. `joelito/mapa` Spanish portion (265 passages / 1,209 sentences, 452 mapped gold entities)

| Entity Type | Gold | R5-s2 Leaks After Guard (3 seeds) | R5-s2 Recall (3 seeds) | Base Leaks After Guard (1 seed) | Base Recall (1 seed) |
|---|---:|---:|---:|---:|---:|
| `PERSON` | 282 | 209.00 ± 0.00 | 25.89% | **69** | **74.82%** |
| `COMPANY` (`ORGANISATION`) | 156 | 137.00 ± 0.00 | 12.18% | **68** | **55.13%** |
| `CITY` (`ADDRESS/CITY`) | 14 | 14.00 ± 0.00 | 0.00% | **12** | **14.29%** |

---

## Label Mapping and Unmapped Labels

### `galerna/spanish-business-pii-bench`
All 19 source labels (8,109 mentions) map 1-to-1 to the Galerna Anon taxonomy; **0 unmapped**:
- `PERSON -> PERSON` (1,195), `ORG -> COMPANY` (1,007), `CIF/NIF/NIE -> TAX_ID` (574 + 336 + 72 = 982), `NSS -> NSS` (232), `IBAN -> IBAN` (238), `BANKACCOUNT -> BANKACCOUNT` (42), `BIC -> BIC` (48), `EMAIL -> EMAIL` (383), `PHONE -> PHONE` (282), `ADDRESS -> ADDRESS` (995), `ZIPCODE -> ZIPCODE` (896), `CITY -> CITY` (1,243), `STATE -> STATE` (300), `URL -> URL` (104), `IP -> IP` (88), `DOB -> DOB` (40), `PLATE -> PLATE` (34).

### `bigbio/meddocan` (test split)
- **Mapped (3,863 mentions)**:
  - `NOMBRE_SUJETO_ASISTENCIA` (502) + `NOMBRE_PERSONAL_SANITARIO` (501) → `PERSON` (1,003)
  - `TERRITORIO` split deterministically: 5-digit Spanish postal codes (`^\d{5}$`, 393) → `ZIPCODE`; remaining city/province names (563) → `CITY`
  - `CALLE` (413) → `ADDRESS`
  - `FECHAS` preceded within 45 chars by `nacimiento`/`nacido`/`nacida`/`f. nac`/`fnac` (252) → `DOB`
  - `CORREO_ELECTRONICO` (249) → `EMAIL`
  - `NUMERO_TELEFONO` (26) + `NUMERO_FAX` (7) → `PHONE` (33)
  - `ID_ASEGURAMIENTO` (198) → `NSS`
  - `ID_SUJETO_ASISTENCIA` (283) + `ID_TITULACION_PERSONAL_SANITARIO` (234) + `ID_CONTACTO_ASISTENCIAL` (39) → `OTHER_ID` (556)
  - `HOSPITAL` (130) + `INSTITUCION` (67) + `CENTRO_SALUD` (6) → `COMPANY` (203)
- **Unmapped (1,798 mentions)**:
  - `EDAD_SUJETO_ASISTENCIA` (518): age is not in our taxonomy.
  - `SEXO_SUJETO_ASISTENCIA` (461): biological sex (`H`, `varón`, `mujer`) is not in our taxonomy.
  - `PAIS` (363): country names (`España`, `Cuba`) are not in our taxonomy.
  - `FECHAS` non-DOB (359): clinical visit/admission/discharge dates; the proxy prompt explicitly preserves non-DOB dates.
  - `FAMILIARES_SUJETO_ASISTENCIA` (81): 79 generic kinship nouns (`madre`, `padres`, `familia`); only 2 proper names (`Remedios`, `Lara`).
  - `PROFESION` (9): proxy prompt explicitly preserves job titles/roles.
  - `OTROS_SUJETO_ASISTENCIA` (7): clinical/demographic descriptors (`neonato`, `mestizo`).

### `joelito/mapa` (Spanish portion)
- **Mapped (452 mentions)**:
  - `PERSON` coarse spans containing a name/initial (excluding bare `TITLE`/`ROLE`-only spans) → `PERSON` (282)
  - `ORGANISATION` → `COMPANY` (156)
  - `ADDRESS` fine-grained `CITY` sub-spans → `CITY` (14)
- **Unmapped (646 mentions)**:
  - `DATE` (460): EU legal filing, citation, and judgment dates; proxy prompt explicitly preserves non-DOB dates.
  - `ADDRESS` fine-grained `COUNTRY` (100): country names (`Alemania`, `Austria`); not in our taxonomy.
  - `PERSON` bare `TITLE`/`ROLE`-only spans (47, e.g. `Sr.`, `ABOGADO GENERAL SR.`): proxy prompt explicitly preserves roles/titles.
  - `AMOUNT` (35, e.g. `25 %`, `18 734,60 euros`, `diez años`): proxy prompt explicitly preserves monetary amounts and quantities.
  - `ADDRESS` fine-grained `PLACE` (4, e.g. `lago Constanza`, `parque Prater`): public landmarks.

---

## Domain Differences and Honest Caveats

1. **`galerna/spanish-business-pii-bench` (in-domain external benchmark)**
   - **What the score means**: Galerna Anon 1.0 8B generalizes strongly to an independently constructed Spanish business-document benchmark, beating the base model by **+28.55 pp** in entity recall (86.67% vs 58.12%) and **9.2×** in fully-clean document rate (45.89% vs 5.00%), with **0 outbound leaks** across all 1,776 critical structured IDs (`TAX_ID`, `PHONE`, `IBAN`, `NSS`, `BANKACCOUNT`), 98.10% `PERSON`, 96.51% `ADDRESS`, 92.82% `ZIPCODE` recall, and **94.66%** round-trip clean rate (97.78% on `text`, 91.56% on `pdf`).
   - **What it reveals as genuine weaknesses**:
     - Standalone `CITY` names in headers/letterheads (`Madrid`, `Barcelona`, `Valencia`) still leak 38% of the time (60.07% recall).
     - All-caps letterhead trade names (`MUDANZAS LOS ARCOS`, `NEXOTEL IBERIA`) drag `COMPANY` recall down to 74.18% — lower than the base model's 88.58%, because R5-s2 was trained to avoid over-redacting generic/public organization names.
     - PDF-extracted text increases guard blocks from 1.0% (`text`) to 5.3% (`pdf`) due to extraction line-break/spacing artifacts.

2. **`bigbio/meddocan` (out-of-domain Spanish clinical records)**
   - **What a high score means**: On PII types that overlap with business documents, zero-shot transfer to doctor-written clinical notes is strong: `PERSON` **99.80%** (2.00/1,003 leaks), `EMAIL` **100.00%**, `PHONE` **100.00%**, `DOB` **98.81%**, `ADDRESS` **89.91%** (+70.30 pp over base), and **99.07%** round-trip clean rate (0 blocked).
   - **MEDDOCAN `Nombre:`/`Apellidos:` bug status**: **Fixed by `enable_anti_merge=True` (`proxy/anti_merge.py`).** Previously, split `Nombre:` / `Apellidos:` form headers caused both models to emit `[PERSON_1]` for both lines while dropping `[PERSON_1]` from `<vault>` (234/250 round-trip failures on seed 0 for R5-s2; 6.67% round-trip clean). With `anti_merge` enabled (`SPLIT_PERSON:...`), the proxy splits the merged surname into a distinct placeholder (e.g. `[PERSON_3]`) and restores both entries into `<vault>`, cutting seed-0 round-trip failures from **234/250 → 4/250** (only **1** residual unmapped `[PERSON_1]` on seed 0; 3-seed average **99.07%** round-trip clean; base jumped from 0.80% → **87.60%**).
   - **What the low document-level and ID scores mean (and do not mean)**:
     - Low recall on `COMPANY` (13.80%), `OTHER_ID` (50.60%), and `NSS` (55.89%) reflects **policy/format mismatch**, not inability to read clinical text: hospitals and health centers (`Hospital Universitario de La Princesa`, `Centro de Salud Hellín II`) are public institutions that the proxy prompt explicitly tells the model to preserve; numeric episode/colegiado IDs (`5467980`) look like invoice/expediente numbers that the prompt tells the model to preserve; and MEDDOCAN's synthetic `ID_ASEGURAMIENTO` numbers (`33 4568642 23`) do not match standard Spanish TGSS check-digit rules.

3. **`joelito/mapa` (out-of-domain EU legal judgments / EUR-LEX)**
   - **Why R5-s2 has low entity recall (20.35% vs base 66.15%) yet 2.3× higher `clean_proxy` (57.61% vs 25.28%) and +20.0 pp higher round-trip clean (98.11% vs 78.11%)**:
     - MAPA's Spanish corpus consists of published CJEU / EUR-LEX opinions and judgments where gold `PERSON` and `ORGANISATION` spans are largely **case-law citations and public judicial/EU bodies** (`Bidar`, `Deckmyn`, `Runevič-Vardyn`, `Tercera Sala de Recurso de la EUIPO`, `Arbeitsgericht Cottbus`).
     - Galerna Anon 1.0 8B was explicitly trained (Prompt Rule 3 + RL reward) to **preserve legal citations, public institutions, dates, and monetary amounts verbatim**. It therefore refuses to redact CJEU case names and courts, whereas the unmodified base model aggressively redacts them (along with many non-PII legal dates and amounts, which hurts base's `clean_proxy` and round-trip cleanliness).
     - **Honest takeaway**: A high `clean_proxy` on MAPA does *not* mean Galerna Anon is a good court-judgment anonymizer (it missed 74.1% of MAPA `PERSON` mentions and 87.8% of `ORGANISATION` mentions). Conversely, its low recall on MAPA reflects its business-proxy instruction to preserve legal citations rather than general collapse on Spanish text. Deploying it for court-decision anonymisation would require a legal-domain prompt and fine-tune.
