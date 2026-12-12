# Galerna Anon 1.0 8B: A Local Round-Trip Privacy Proxy on Ministral 3

**Team:** Galerna  
Team lead: @luckeyfaraday
**Track:** `ft-mistral` (White Circle Halo Competition)  
**Base model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0)  
**Fine-tuned model (merged BF16):** [`galerna/galerna-anon-1.0-8b`](https://huggingface.co/galerna/galerna-anon-1.0-8b) (shipped pick: `R5-s2`, `checkpoint-150`)  
**Laptop builds (GGUF):** [`galerna/galerna-anon-1.0-8b-GGUF`](https://huggingface.co/galerna/galerna-anon-1.0-8b-GGUF) (`Q8_0` / `Q5_K_M` / `Q4_K_M`, 0 leaks; Section 4.7)  
**Interactive walkthrough:** **[Round-trip demo](demo.html)** · [Claude Code session](claude-session.mp4)<br>
**Datasets & trajectories:** [`galerna/galerna-anon-training`](https://huggingface.co/datasets/galerna/galerna-anon-training) · [`galerna/galerna-anon-eval`](https://huggingface.co/datasets/galerna/galerna-anon-eval) · [`galerna/galerna-anon-development-traces`](https://huggingface.co/datasets/galerna/galerna-anon-development-traces)

**Results on the main evaluation.** On our 1,420-document Spanish/English business evaluation (3 seeds, `T=0.2`), **Galerna Anon 1.0 8B** (`R5-s2`, `checkpoint-150`, behind our deterministic proxy and outbound guard) reaches **94.88% ± 0.15% clean proxy** with **0.0 readable leaks**, **0.0 blocked documents**, and **99.70% ± 0.04% round-trip restoration**. Under the same shipped proxy, base `Ministral-3-8B` scores `13.36%` zero-shot and `11.69%` 5-shot, and four real PII tools score `1.06%–14.86%`. In live end-to-end tests with `gpt-6.1-terra`, it restores **180/180** business tasks (`530/530` entity answers, `24/24` coreference challenges) with **0** outbound leaks. On messy, informal prose the gap is real: strict clean rate drops to **25.56% ± 1.27%** on OpenAI `messy-dev`, **14.72% ± 0.48%** on Google-generated messy text, and **4.45% ± 0.48%** on Mistral-generated messy text, with leaks on 51%–57% of documents driven mostly by informal or rural addresses. On 30 independent human-written Spanish stress texts, it leaks **0** person names and ties our rules-plus-GLiNER production redactor on covered leaks (**100 vs 100**), restores fewer answers (**24/30 vs 29/30**), blocks **2/30** texts, and merges more distinct people (**8 vs 2**), while winning on cross-mention entity linking (**16/92** multi-form entities split vs **68/98**).

---

## 1. What We Built and Why

Teams handling European business documents (gestorías, law firms, HR departments, and accountants) want to use frontier models on real emails, contracts, invoices, payslips, and OCR dumps, but GDPR and client confidentiality block sending raw PII to third-party APIs.

Static NER redactors (`Presidio`, `GLiNER`, `OpenMed`, regex `[REDACTED]`) break downstream workflows for two reasons:

1. Replacing distinct people or companies with flat `[REDACTED]` or unlinked spans destroys coreference, so the frontier model cannot tell who owes whom, who signed which clause, or which IBAN belongs to which party.
2. Over-redaction strips amounts, deadlines, invoice numbers, and legal references needed to answer the prompt.

**Galerna Anon 1.0 8B** is a local round-trip privacy proxy post-trained with [Halo](https://github.com/whitecircle/halo) on `mistralai/Ministral-3-8B-Instruct-2512-BF16` (~5 GB at Q4 on a laptop):

```text
Raw ES/EN Document + User Prompt
        │
        ▼  (local Ministral 3 8B LoRA, masking before transmission)
<anonymized> typed indexed placeholders ([PERSON_1], [COMPANY_1], [TAX_ID_1], [IBAN_1], ...)
<vault>      reversible JSON mapping canonicals + aliases
        │
        ▼  (deterministic proxy grounding + name-variant linking + anti-merge check + fail-closed outbound guard)
Frontier Model (e.g. GPT-6.1 Terra) answers using placeholders only
        │
        ▼  (local agreement-aware de-anonymizer)
Restored ES/EN Answer with real entities
```

Because the vault never leaves the local machine and coreference indices stay intact (`"Juan García López"` and `"el Sr. García"` both map to `[PERSON_1]`), the cloud model can reason about the same person across mentions. Detection errors can still expose identifying details. See 5 worked Spanish, English, bilingual, shared-surname, and nickname-linking examples in the **[Round-trip demo](demo.html)**.

## Real-world deployment with Claude Code and Codex

In this GLiNER session with fictional records, a user asks Claude Code to draft a Spanish dismissal letter from a contract, a payslip and case notes. The agent needs to keep the employee and employer distinct across files. The proxy gives each a consistent placeholder. Claude writes the draft with those placeholders, and the local client restores the names in the letter on disk.

[![Local text beside the request sent to Anthropic](claude-session.jpg)](claude-session.mp4)

[Watch the 29-second Claude Code session](claude-session.mp4)

**What the clip shows.** This silent replay condenses a real Claude Code session. The left pane shows local text and the right pane shows outgoing request excerpts. We checked all four captured requests to Anthropic for 20 predefined strings, including name variants, IDs, an IBAN and contact details. We found zero matches. The check covers those strings in that session only.

**Which detector ran?** This session used the lightweight rules and GLiNER mode. It demonstrates the proxy and local restoration. The separate 8B evaluations in Section 4 measure the Halo model. The clip does not test Codex, MCP tool calls or 8B inference.

### Two ways to use the client

**Automatic proxy.** Start the local service with `galerna-anon serve`, then launch a session with `galerna-anon run claude` or `galerna-anon run codex`. The client checks prompts, file content, paths and tool output before forwarding requests to the model provider. A project vault on disk maps placeholders back to original values. The client restores them in streamed replies and file writes. Sessions launched outside the proxy bypass this protection.

**Model Context Protocol (MCP).** The optional `galerna-anon mcp` server gives the agent four explicit tools. Registering the server alone does not route model traffic through the proxy.

- `anonymize_file` reads a local file and returns masked text or a path to a masked copy.
- `restore_file` writes a restored draft inside the project.
- `vault_entities` returns placeholder metadata for grammatical agreement without revealing the original names.
- `status` reports the active detector, policy and project.

### Running the Halo model locally

The client targets Windows and Linux. macOS remains untested. For interactive use without a GPU, the lightweight mode is available. To use the fine-tuned 8B model, run the GGUF weights through Ollama or llama-server. We recommend Q4_K_M (5.2 GB) on an 8 GB NVIDIA GPU or Q5_K_M (6.1 GB) with 12 GB or more of VRAM. CPU inference can take several minutes per page.

The default document policy uses the 8B model selectively when configured. Strict mode sends each new text block to the configured model. The client is a separate application. The competition package provides the model and evaluation pipeline. Review masked output for missed identifiers, especially informal addresses, and protect the vault as sensitive data.

---

## 2. Method (Halo 1.3.0)

### Training Setup

- **Base model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` loaded whole as `Mistral3ForConditionalGeneration` (Pixtral vision tower frozen, `use_liger_kernel: false`, `assistant_message_template: "[/INST]"`).
- **LoRA targets:** Regex-restricted strictly to `language_model` projections (`.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))`), `r=64`, `alpha=128`, avoiding adaptation of the 168 Pixtral vision modules.
- **Date-free system prompt:** Ministral 3's hub chat template injects the calendar date when no system prompt is supplied; every training and evaluation row uses a fixed date-free `PRIVACY_PROXY_SYSTEM_PROMPT` with verified single-BOS tokenization.
- **Stage 1 — LoRA SFT (Halo 1.3.0 on Modal 1× H100):** 2 epochs (`checkpoint-2540`) on 23,129 rows (`sft_train_v1.jsonl`): 8,500 structured Spanish business docs with coreference vaults, 2,500 adversarial non-PII lookalikes, 8,250 unstructured ES/EN/mixed docs generated via Token Factory by Nebius (`DeepSeek-V4.1-Flash-1017`), 2,079 unstructured docs from Claude/Codex, and 1,800 general-capability retention rows (`ultrachat_200k`, `oasst2` ES, `aya_dataset` ES). `lr=1e-4` cosine, `packing=true`, `max_length=4096`.
- **Stage 2 — Offline GRPO (Halo 1.3.0 on HF Jobs 1× RTX 6000 PRO):** DAPO loss, `advantage_method=quantile_norm`, `kl_beta=0.02`, `lr=5e-6`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, scored with a fast deterministic CPU verifier (`reward/score_rollouts.py`) checking cleartext leaks, hard check-digit IDs, coreference consistency, non-PII content retention (`>=0.90`), vault grounding, and round-trip validity.

### Deterministic Runtime Safety, Name-Variant Linking, and Anti-Merge

- **Vault grounding (`proxy/grounding.py`):** Every vault canonical and alias must occur in the source document; ungrounded values fall back to a grounded alias or fail closed.
- **Fail-closed outbound guard (`proxy/outbound_guard.py`):** Catches residual structured IDs, dates of birth, spelled-out digit sequences, and unparseable or truncated outputs before any frontier API call.
- **Nickname & name-variant linking (`proxy/names.py`, `proxy/name_variants.py`, `proxy/outbound_guard.py`):** ~240 Spanish/English given-name to nickname/diminutive mappings (`Pepe→José`, `Paco/Curro→Francisco`, `Maite→María Teresa`, `Lalo→Eulalio`, productive ES/CAT diminutives, plus explicit introductions like `al que todos llamamos X`) and cross-lingual ES↔CAT/VAL/EU/GL equivalents, Spanish given-name abbreviations (`Mª`/`Fco.`), and guarded vault initials (`enable_name_variants=True` by default). Cross-lingual and diminutive forms are linked to an existing `[PERSON_k]` only when unambiguous; otherwise they are masked as a separate person so distinct people are not merged. Context guards protect non-person uses (`Mercedes-Benz`, `el Curro`, `Domingo`, `Julio`, `Calle`, `Hospital`).
- **Anti-merge check (`proxy/anti_merge.py`, `enable_anti_merge=True` by default):** Recovers the original source span behind each `[PERSON_N]` placeholder by anchoring surrounding literal text and splits any occurrence whose surface name clearly does not match the canonical person (different given names, conflicting surnames, or non-name tokens) into a new `[PERSON_M]` with its own vault entry. Tightened so lone nicknames are not split off; it trades a few extra splits for far fewer merges and also restores missing vault entries on split form headers (`Nombre:` / `Apellidos:`). The optional GLiNER safety net (`enable_gliner_guard=False`) was tested and kept **off by default** (Section 4.4).

---

## 3. What Actually Happened: RL Failures, Fair Gating, and Honest Negative Results

Most of the engineering value came from diagnosing why naive RL and synthetic scaling failed, and letting disciplined evaluation decide what shipped.

### 3.1 Stage 1 → GRPO Round 1 (`checkpoint-203`): Clean Initial Gain

Base `Ministral-3-8B` prompted zero-shot scored `13.36%` clean (`199.0` readable leaks after guard, `723.7` blocked) across 3 seeds on the 1,420-doc eval. Stage 1 LoRA SFT dropped cleartext leaks to `0 / 9,052` mentions on the 850-doc v1+OOD eval (`89.41%` clean under compound address granularity). Offline GRPO Round 1 (`203` steps, `214` kept groups, `$4.78`) fixed comma-inverted signature splitting (`[PERSON_2], [PERSON_2].` → `[PERSON_2].`), lifting clean rate to `91.06%` (`774/850`) with `0` leaks and `0` regressions.

### 3.2 Reward Hacking and Overtraining in GRPO Rounds 2–4

Chaining further offline GRPO rounds exposed three failure modes:

1. **Round 2:** Overtrained on chained R1; failed offline review with lower vault validity and lower coreference on `heldout-biz-es`, `fresh`, and `ood-unstructured-es-en`. Kept R1.
2. **Round 3 (`checkpoint-1140`, reward ordering hole + degeneration):** A reward ordering bug let a non-clean output outrank a clean one: for title-only mentions (`"la Sra. Urquijo"`), emitting the bare surname (`"Urquijo"`) avoided the unsupported-form penalty while taking only a `0.01–0.06` binding penalty, beating the clean repaired output. Worse, `T=0.8` long-document degeneration jumped from **2.1% (R1) → 13.7% (R3)** (up to `52%` on `tax_ids_long`). Kept R1.
3. **Round 4 (chained on R3, DOB regression):** Even after fixing reward ordering (`--round4-policy`), chaining onto R3 produced **10 readable leaks after the guard** (8 DOBs, 1 address, 1 company) because the pool had only 28 DOBs vs 137 ordinary dates left in clear. Kept R1.

### 3.3 Round 5 Discovery: The Step 300→450 Degeneration Phase Transition

Resetting to `round1-merged` (never R3/R4) with `kl_beta=0.02` and sweeping checkpoints every 150 steps across two independent seeds (`R5-s1` seed 42, `R5-s2` seed 137) revealed the same phase transition on both seeds (single-seed pre-nickname-fix sweep):

| Checkpoint | `R5-s1` `messy-dev` clean (120) | `R5-s1` `T=0.8` degen (160) | `R5-s2` `messy-dev` clean (120) | `R5-s2` `T=0.8` degen (160) |
|---|---:|---:|---:|---:|
| step-0 (R1) | 25 | 0.0% | 25 | 0.0% |
| **checkpoint-150 (selected)** | **34** | **0.0%** | **33** | **0.0%** |
| checkpoint-300 | 40 | 0.0% | 36 | 0.6% |
| checkpoint-450 | 22 | **43.8%** | 13 | **71.3%** |
| checkpoint-950 (final) | 26 | 31.9% | 34 | 19.4% |

Stopping at **`checkpoint-150`** captured the full gain at **0.0% degeneration (0/160)** on both seeds.

### 3.4 The One-Sided Gate, Noise Floor, and Fair Gate v5

Our earlier zero-loss gate rejected Round 5 despite `0` leaks, `0` blocks, and `+109` net clean gains. Measuring seed-to-seed flips between `R5-s1` and `R5-s2` across 1,370 paired docs showed **0.00% noise on safety** (`leaks_before`, `leaks_after`, `blocked`, `pii_free_over_redaction`) but real stochastic flips on quality (`clean_proxy` 33, `type_mismatch_count` 17, `roundtrip_clean` 4, `coref_recall` 2). **Gate v5** (`eval/round2_review.py --round 5`) enforces zero tolerance on safety while bounding quality losses by the measured noise floor. Under Gate v5, `R5-s1` failed (`no_collisions` 3 > 2, `linking_recall` 3 > 2), while **`R5-s2` passed every criterion**.

### 3.5 From-Zero Comparison (`SFT v2` & `FZ-GRPO`)

Retraining from scratch on 27,504 rows (`SFT v2`) scored `47/120` clean on `messy-dev` (`20/20` general check) but left `14` `round2-challenge` coreference collisions. Running GRPO on top (`FZ-GRPO`) collapsed (`44` leaks after guard, `1,077` clean) because `SFT v2` already solved `94.66%` of `grpo_prompts_v5.jsonl`, leaving only `125` outlier groups (`121` gold-anchored).

### 3.6 Honest Negative Result: Why Version 3 Was Not Shipped

We built **Version 3** (`sft_train_v3.jsonl`, 31,002 rows including 1,099 fresh `gpt-6.1-terra` messy ES/EN docs + short 50-step GRPO, `$17.20` GPU + `$3.64` API) to target realistic messy prose. On the Terra-written `messy-dev` set (120 docs, single-seed replay), `v3-grpo` (`checkpoint-50`) jumped from **`35/120 → 76/120` clean** (leaks `66 → 21`) with `0` collisions across 1,370 docs.

Yet we **rejected Version 3** for two independent reasons:

1. **Failed Gate v5 against `R5-s2`:** SFT v3 introduced a systematic 1-mention coreference split on 44 English `fresh` SOW docs (`linking_recall` 1W/44L), 8 `round4-challenge` `dummy_fields` losses, and 1 `adversarial-nonpii` over-redaction (`clean_gain` 27W/55L).
2. **Generator-matched dev illusion:** On **30 independent human-written Spanish stress texts** (kept strictly test-only, never trained on or published), `v3-grpo` leaked **more** total spans than `R5-s2` (**150 vs 126** total readable leaks; **11 vs 9** split entities). `messy-dev` and the new v3 training documents came from the same generator (`gpt-6.1-terra`), so doubling `messy-dev` clean rate measured generator-style alignment rather than out-of-distribution generalization. Section 4.3 confirms that `messy-dev` was also the most forgiving of three cross-generator messy sets. Keeping `R5-s2` + deterministic proxy linking was the stronger choice.

---

## 4. Results

### 4.1 Final 3-Seed Evaluation (`n = 1,420/seed`, 3 Seeds, `T = 0.2`, Merged BF16 + Current Proxy)

Run in one job (`6b13363c5f905d9800575747`, `1× RTX 6000 PRO`, `8,596.8s` total / `$6.57`) on unmodified base `mistralai/Ministral-3-8B-Instruct-2512-BF16` vs merged BF16 `galerna/galerna-anon-1.0-8b` (`R5-s2`, `4,260` evaluations per model). A subsequent 3-seed replay (`HF Job 6b137e975f905d9800587da1`, `cpu-upgrade`, `47.8s`, plus `a10g` job `6b139517…` verifying the current shipped proxy with `enable_name_variants=True` and `enable_anti_merge=True`) confirmed **0.00 delta** on every `Galerna Anon 1.0 8B` metric below (`94.88% ± 0.15%` clean, `99.70% ± 0.04%` round-trip, `0.0` leaks, `0.0` blocked, `0.0` guard masks).

| Metric (`gen-seeds 0,1,2`, `T=0.2`, `n=1,420/seed`) | Base `Ministral-3-8B` | **Galerna Anon 1.0 8B (`R5-s2`)** | Delta |
|---|---:|---:|---:|
| **Clean proxy rate** | 13.36% ± 0.23% | **94.88% ± 0.15%** | **+81.52 pp** |
| **Round-trip clean rate** | 44.11% ± 0.71% | **99.70% ± 0.04%** | **+55.59 pp** |
| **Readable leaks before guard** | 537.0 ± 5.29 | **0.0 ± 0.0** | **-537.0 (-100%)** |
| **Readable leaks after guard** | 199.0 ± 6.93 | **0.0 ± 0.0** | **-199.0 (-100%)** |
| **Blocked (fail-closed)** | 723.7 ± 8.50 | **0.0 ± 0.0** | **-723.7 (-100%)** |
| **Mean reward** | 0.2875 ± 0.0062 | **0.9708 ± 0.0011** | **+0.6833** |
| **General check (`n=20`)** | 20/20 (0 spurious) | **19/20 (0 spurious)** | -1 (0 spurious) |

#### Per-Slice Clean Proxy Rate (3 Seeds, `Base → R5-s2`)

| Slice | `n` | Base `Ministral-3-8B` | **Galerna Anon 1.0 8B (`R5-s2`)** |
|---|---:|---:|---:|
| `heldout-biz-es` | 250 | 0.00% ± 0.00% | **93.73% ± 0.23%** |
| `adversarial-nonpii` | 150 | 30.89% ± 0.77% | **100.00% ± 0.00%** |
| `fresh` | 300 | 0.00% ± 0.00% | **100.00% ± 0.00%** |
| `ood-unstructured-es-en` | 200 | 11.33% ± 1.15% | **90.00% ± 0.00%** |
| `round2-challenge` | 160 | 62.29% ± 0.36% | **100.00% ± 0.00%** |
| `round3-challenge` | 180 | 1.67% ± 0.56% | **79.44% ± 1.12%** |
| `round4-challenge` | 180 | 10.00% ± 0.56% | **100.00% ± 0.00%** |
| **Overall** | **1,420** | **13.36% ± 0.23%** | **94.88% ± 0.15%** |

### 4.2 Comparison with Real PII Tools and 5-Shot Base

Two fair questions for any post-trained privacy model are whether a 5-shot prompt closes the gap for the base model, and how the model compares against production PII detectors. We ran four real PII tools (deterministic, 1 run each) and a **5-shot base model** (1 seed, `T=0.2`, using 5 gold training examples with zero eval overlap) through the exact same pipeline (`_spans_to_proxy_output` → `prepare_proxy_output` → `guard_outbound` → `deanonymize` → `score_cases`) on all 1,420 eval docs and 120 `messy-dev` docs:

- **Microsoft Presidio** (`presidio-analyzer` 2.2.366, spaCy `es_core_news_md` + `en_core_web_sm`).
- **GLiNER (standalone)** (`urchade/gliner_multi_pii-v1`, 7 standard PII prompts, threshold `0.45`, line-chunked).
- **OpenMed privacy filter** (`OpenMed/privacy-filter-multilingual`, Viterbi BIOES decoding, `o_bias=0.0`, no extra rules).
- **Anonimizador (GLiNER+rules)** (our production `privacy-filter` `Redactor(load_config())` with 25 ES/EN prompts, Spanish checksum/regex rules, merge, model filters, and propagation).

| System | Clean proxy (1,420) | Round-trip clean | Leaks (before / after guard) | Blocked | `biz-es` | `adv-0pii` | `fresh` | `ood` | `r2-chal` | `r3-chal` | `r4-chal` | `messy-dev` (120) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Ministral 3 8B (0-shot, 3 seeds, under current proxy) | 13.36% | 44.58% | 537 / 204.3 | 715.3 | 0.0% | 30.9% | 0.0% | 11.3% | 62.3% | 1.7% | 10.0% | 0.00% |
| Base Ministral 3 8B (5-shot, 1 seed, under current proxy) | 11.69% | 47.54% | 424 / 112 | 711 | 0.0% | 4.7% | 0.0% | 5.0% | 70.6% | 1.7% | 18.3% | 0.00% |
| Microsoft Presidio | 1.06% | 100.00% | 1,053 / 838 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 9.4% | 0.0% | 0.0% | 0.00% |
| GLiNER (standalone) | 14.86% | 99.86% | 941 / 787 | 0 | 0.0% | 22.7% | 10.0% | 3.5% | 66.2% | 6.1% | 12.8% | 0.00% |
| OpenMed privacy filter | 7.82% | 99.65% | 1,132 / 1,070 | 0 | 0.0% | 28.0% | 3.0% | 5.5% | 30.6% | 0.0% | 0.0% | 0.00% |
| Anonimizador (GLiNER+rules) | 12.46% | 100.00% | 762 / 740 | 0 | 0.0% | 23.3% | 0.0% | 2.5% | 50.0% | 15.0% | 16.7% | 1.67% |
| **Galerna Anon 1.0 8B (`R5-s2`, 3 seeds)** | **94.88%** | **99.70%** | **0 / 0** | **0** | **93.7%** | **100.0%** | **100.0%** | **90.0%** | **100.0%** | **79.4%** | **100.0%** | **25.56%** |

*Note on `messy-dev` reconciliation:* Throughout this writeup we report **25.56% ± 1.27%** (`30.67/120` clean, 3-seed cross-generator replay at `T=0.2` through the current shipped proxy, matching the 3-seed protocol of the 1,420-doc evaluation). `baselines/README.md` reports `25.83%` (`31/120`) from a single-seed replay of the saved Round 5 outputs, which sits within that 3-seed spread.

Giving the base model 5 worked gold examples slightly lowers leaks (`204.3 → 112` after guard under the current proxy) but drops clean proxy rate from `13.36% → 11.69%` (still `711` blocked docs and `4.7%` on `adversarial-nonpii`), confirming the base-model gap is not a prompting artifact. The four real PII tools never block and restore `99.7%–100%` of spans they do mask, but they leak on `740–1,070` of `1,420` documents and cannot link cross-mention coreferences even after passing through our deterministic linker:

#### Entity Linking Analysis (1,420 Eval Docs, Raw Tool Dedup vs. Current Shipped Proxy)

| System | Mode | Mean coref recall | Collisions | Honorific+surname linked | Nickname/short linked | Shared surname kept separate |
|---|---|---:|---:|---:|---:|---:|
| Base Ministral 3 8B (0-shot, 3 seeds, under current proxy) | pipeline | 87.65% | 31 | 465/1,510 (30.8%) | 4/63 (6.3%) | 32/46 (69.6%, 8 merged) |
| Base Ministral 3 8B (5-shot, 1 seed, under current proxy) | pipeline | 92.25% | 9 | 499/1,510 (33.0%) | 4/63 (6.3%) | 42/46 (91.3%, 0 merged) |
| Microsoft Presidio | raw / pipeline | — / 71.48% | — / 23 | 0.0% / 3.0% | 0.0% / 0.0% | 65.2% / 54.4% (15 merged) |
| GLiNER (standalone) | raw / pipeline | — / 73.17% | — / 8 | 0.0% / 0.5% | 0.0% / 0.0% | 100.0% / 82.6% (8 merged) |
| OpenMed privacy filter | raw / pipeline | — / 68.85% | — / 44 | 0.5% / 12.8% | 0.0% / 39.7% | 69.6% / 58.7% (12 merged) |
| Anonimizador (GLiNER+rules) | raw / pipeline | — / 73.52% | — / 31 | 0.0% / 0.7% | 0.0% / 0.0% | 100.0% / 82.6% (8 merged) |
| **Galerna Anon 1.0 8B (`R5-s2`)** | **pipeline** | **99.56%** | **3** | **1,507/1,510 (99.8%)** | **63/63 (100.0%)** | **46/46 (100.0%, 0 merged)** |

### 4.3 Messy Text Across Three Model Labs (Cross-Generator Robustness)

To test whether the `messy-dev` drop was specific to `gpt-6.1-terra`'s style, we generated two new 120-document messy ES/EN sets using the exact same brief, 12-scenario mix, and validator from two other labs: Google (`google/gemini-3.8-flash` via OpenRouter, `messy-gemini`, avg 14.0 mentions/doc) and Mistral (`mistral-large-2512` via Mistral API, `messy-mistral`, avg 13.4 mentions/doc), alongside OpenAI's `messy-dev` (avg 10.5 mentions/doc). All three sets passed 13-word shingle contamination checks against all 46,029 training rows (`0` overlaps). Both `R5-s2` and Base were generated over 3 seeds (`gen_seeds=[0,1,2]`, `T=0.2`, `HF Job 6b13613adccc34da945028a2`, `1× RTX 6000 PRO`, `47.9 min`) and replayed through the current shipped proxy (`enable_name_variants=True`, `enable_anti_merge=True`, `enable_gliner_guard=False`):

| Model | Generator (Set, `n=120`) | Clean proxy rate | Leaks after guard (/120) | Blocked (/120) | Coref recall | Round-trip clean | Mean reward |
|---|---|---:|---:|---:|---:|---:|---:|
| **R5-s2** | OpenAI `gpt-6.1-terra` (`messy-dev`) | **25.56% ± 1.27%** | 67.67 ± 2.52 | 2.00 ± 0.00 | **90.52% ± 0.24%** | 94.72% ± 0.48% | 0.6419 ± 0.0044 |
| **R5-s2** | Google `gemini-3.8-flash` (`messy-gemini`) | **14.72% ± 0.48%** | 61.00 ± 1.00 | 0.00 ± 0.00 | **90.83% ± 0.10%** | 93.33% ± 1.67% | 0.6430 ± 0.0029 |
| **R5-s2** | Mistral `mistral-large-2512` (`messy-mistral`) | **4.45% ± 0.48%** | 68.67 ± 1.53 | 5.00 ± 0.00 | **88.66% ± 0.07%** | 83.89% ± 0.48% | 0.4260 ± 0.0048 |
| **Base** (under current proxy) | OpenAI `gpt-6.1-terra` (`messy-dev`) | 0.00% ± 0.00% | 111.33 ± 0.58 | 4.33 ± 0.58 | 69.12% ± 0.67% | 86.11% ± 2.93% | 0.1664 ± 0.0033 |
| **Base** (under current proxy) | Google `gemini-3.8-flash` (`messy-gemini`) | 0.00% ± 0.00% | 111.00 ± 1.73 | 2.67 ± 0.58 | 70.96% ± 0.89% | 74.44% ± 0.96% | 0.0913 ± 0.0031 |
| **Base** (under current proxy) | Mistral `mistral-large-2512` (`messy-mistral`) | 0.00% ± 0.00% | 112.00 ± 1.00 | 5.67 ± 0.58 | 68.74% ± 0.60% | 68.89% ± 1.27% | 0.0499 ± 0.0032 |

**The weakness on messy text is real, and the original GPT set was the most forgiving.** Across all three labs, leaks sit at roughly half the documents (`51%–57%`, `61–69/120` vs `111–112/120` for Base, unchanged by the proxy update) while coreference recall holds at `88.7%–90.8%`. Enabling `anti_merge` raised round-trip clean on all three sets (`+0.83 pp` OpenAI, `+5.00 pp` Google, `+3.89 pp` Mistral) and lifted Google clean rate `+2.22 pp` (`12.50% → 14.72%`), while over-splitting a few legitimate multi-alias clusters on OpenAI (`28.89% → 25.56%`). Strict clean rate remains lowest on Google (`14.72%`) and Mistral (`4.45%`) because those generators pack more mentions per document and trigger more non-leak strict-gate penalties on leak-free documents.

### 4.4 Human-Written Spanish Stress Texts, Two-Tier Leak Scoring, and Guard Ablations

Raw leak counts mix direct identifiers (a person's name or DNI) with background context (a standalone city or court name). We scored all saved outputs with a two-tier taxonomy (`reward/tier_scorer.py`):

- **Tier 1 (Direct identifiers):** `PERSON`, `DNI`/`NIF`/`NIE`/`CIF`/`TAX_ID`, `IBAN`, `BANKACCOUNT`, `PHONE`, `EMAIL`, `ADDRESS`, `PLATE`, `NUM_EXPEDIENTE`, `CCC`, `CARD`, `OTHER_ID`, and similar direct IDs.
- **Tier 2 (Context / quasi-identifiers):** `CITY`, `STATE`, `ZIPCODE`, `AGE`, `DOB`, and `COMPANY`/`ORG` (employers, courts, public institutions, schools/healthcare).

Where leaks actually land (after the current shipped proxy):

- **1,420-doc 3-seed eval:** Galerna Anon has **0.0 Tier 1** and **0.0 Tier 2** leaks before and after the guard; Base leaves `243.0` Tier 1 items (`226` addresses on seed 0) and `16.0` Tier 2 items.
- **`messy-dev` (120 docs, seed 0):** **82 Tier 1** items (**78 `ADDRESS`**, 3 `EMAIL`, 1 `PERSON`) and **24 Tier 2** items (14 `DOB`, 7 `COMPANY`, 3 `ZIPCODE`). The messy-text gap is overwhelmingly informal, rural, and landmark addresses.
- **30 independent human-written Spanish stress texts (aggregate only, 28 sent / 2 blocked):** Under the current shipped proxy, **0 person names reach the cloud** — **26 Tier 1** items (21.1%, down from `29` before the proxy update: **0** `PERSON`, **0** DNI/NIF/NIE/CIF, IBAN, phone, email, NSS, or passport leaks; 14 uncovered ID types, 6 rural/landmark addresses, 3 `NUM_EXPEDIENTE` preserved by prompt Rule 3, 2 vehicle plates, 1 pre-masked card tail preserved by Rule 3) vs **97 Tier 2** items (78.9%: 53 `CITY`, 32 `ORG` mostly public institutions/courts/schools, 6 `AGE`, 3 `STATE`, 2 birth-year `DOB`, 1 `ZIPCODE`), for **123** total items in clear (down from `126`).

#### Real PII Tools vs. Galerna Anon on the 30 Human-Written Spanish Texts (Aggregate Only, Current Shipped Proxy)

| System | Blocked | Texts w/ covered leak | Covered leaks (inst. ORG) | Round-trip clean | Over-masked | Multi-form split | Merged |
|---|---:|---:|---:|---:|---:|---:|---:|
| Microsoft Presidio | 0/30 | 30/30 | 193 (11) | 30/30 | 36 | 78/98 | 3 |
| GLiNER (standalone) | 0/30 | 30/30 | 222 (19) | 30/30 | 16 | 67/98 | 1 |
| OpenMed privacy filter | 0/30 | 30/30 | 384 (25) | 30/30 | 8 | 65/98 | 4 |
| Anonimizador (GLiNER+rules) | 0/30 | 27/30 | 100 (15) | 29/30 | 17 | 68/98 | 2 |
| **Galerna Anon 1.0 8B (`R5-s2`)** | **2/30** | **27/30** | **100 (23)** | **24/30** | **10** | **16/92** | **8** |

On these 30 human-written texts, the tradeoffs are clear:

- Our production **Anonimizador (GLiNER + rules)** ties Galerna Anon on covered leaks (**100 vs 100**; 27/30 texts affected for both).
- Anonimizador restores more answers (**29/30 vs 24/30**) and never blocks (**0/30 vs 2/30**).
- Galerna Anon's clear advantage is **cross-mention entity linking**: **16/92** multi-form entities split vs **68/98** for Anonimizador (and 65–78/98 for the other tools), with fewer over-masked items (**10 vs 17**).
- Galerna Anon still merges more distinct people (**8 vs 2**, cut roughly in half from `15` before the anti-merge check).

#### Deterministic Guard Ablations: Name-Variant + Anti-Merge (Shipped) vs. GLiNER Safety Net (Rejected)

We tested deterministic guard additions over the saved outputs (`HF Job 6b1365365f905d980058209f`, `cpu-upgrade`, `538.3s`, synthetic outputs only; human texts evaluated locally):

| Guard config | 1,420 eval (seed 0) clean | `adv-0pii` (150) | `messy-dev` (seed 0) clean / T1 | 30 human texts: T1 (PERSON) / Over-masked / Merged / Round-trip | Decision |
|---|---:|---:|---:|---:|---|
| `flags_off` (prior baseline) | 1,345/1,420 (94.72%) | 150/150 | 35/120 / 82 (1) | 29 (3) / 10 / 15 / 22/30 | Baseline |
| **`name_variants` + `anti_merge` (shipped)** | **1,345/1,420 (94.72%)** | **150/150** | **31/120 / 82 (1)** | **26 (0) / 10 / 8 / 24/30** | **ON by default** |
| `gliner_guard=True` (`thr=0.50`) | 1,273/1,420 (89.65%, **−5.07 pp**) | 143/150 | 35/120 / 82 (1) | 27 (1) / 10 / 15 / 22/30 | **Rejected (OFF)** |

- **Name-variant + anti-merge (`enable_name_variants=True`, `enable_anti_merge=True`, ON by default):** Cuts `PERSON` leaks on the 30 human texts from `3 → 0` (`29 → 26` Tier 1), cuts merged distinct people from `15 → 8`, and lifts round-trip restoration from `22/30 → 24/30` (trading `+5` extra multi-form splits, `11 → 16`), with **0 regressions** across all 3 final seeds of the 1,420-doc eval (`4,260` runs). **Caveat:** the name-variant dictionary and anti-merge rules were developed while inspecting those 30 texts, so the gains there are optimistic until a fresh sealed batch confirms them.
- **GLiNER safety net (`enable_gliner_guard=False`, rejected):** At the `0.50` threshold required to catch those misses, GLiNER drops the 1,420-doc clean rate by **−5.07 pp** (`72` clean losses, `263` false-positive masks, `7` false positives on `adversarial-nonpii`) for **0** extra catches on the synthetic sets.

### 4.5 External Public Benchmarks (Spanish Business PII Bench, MEDDOCAN, MAPA ES)

We evaluated `galerna/galerna-anon-1.0-8b` (`R5-s2`, **3 seeds**: `0, 1, 2`) against unmodified `Ministral-3-8B` (**1 seed**: `0`) on three public CC-BY-4.0 Spanish datasets annotated outside this training run (`T=0.2`, `batch_size=16`, `max_new_tokens=3584`, `HF Jobs 6b135d1e…` and `6b137c48…`, `1× RTX 6000 PRO`). Saved predictions were replayed through the **current shipped proxy** (`enable_name_variants=True`, `enable_anti_merge=True`, `enable_gliner_guard=False`).

| Dataset (CC-BY-4.0) | Domain | Model | Docs | Gold entities | Entity recall | Leaks after guard | Fully-clean docs | Strict `clean_proxy` | Blocked | Round-trip clean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `galerna/spanish-business-pii-bench` | Spanish business (300 text + 300 PDF) | **Galerna Anon 1.0 8B (3 seeds)** | 600 | 8,109 | **86.67% ± 0.15%** | **859.3 ± 5.7** (10.6%) | **45.89% ± 0.63%** | **15.94% ± 0.10%** | 19.0 (3.2%) | **94.66% ± 0.29%** |
| `galerna/spanish-business-pii-bench` | Spanish business (300 text + 300 PDF) | Base `Ministral-3-8B` (1 seed, under current proxy) | 600 | 8,109 | 58.12% | 3,348 (41.3%) | 5.00% | 0.17% | 4 (0.7%) | 89.67% |
| `bigbio/meddocan` (test) | Spanish clinical records | **Galerna Anon 1.0 8B (3 seeds)** | 250 | 3,863 | **66.26% ± 0.13%** | **1,303.3 ± 5.1** (33.7%) | 3.33% ± 0.23% | 0.00% ± 0.00% | **0.0** (0.0%) | **99.07% ± 0.61%** |
| `bigbio/meddocan` (test) | Spanish clinical records | Base `Ministral-3-8B` (1 seed, under current proxy) | 250 | 3,863 | 64.02% | 1,306 (33.8%) | **4.40%** | 0.00% | 6 (2.4%) | 87.60% |
| `joelito/mapa` (ES) | EU legal judgments (EUR-LEX) | **Galerna Anon 1.0 8B (3 seeds)** | 265 | 452 | 20.35% ± 0.00% | 360.0 ± 0.0 (79.7%) | 61.00% ± 0.22% | **57.61% ± 0.22%** | **0.0** (0.0%) | **98.11% ± 0.00%** |
| `joelito/mapa` (ES) | EU legal judgments (EUR-LEX) | Base `Ministral-3-8B` (1 seed, under current proxy) | 265 | 452 | **66.15%** | **149** (33.0%) | **61.89%** | 25.28% | 1 (0.4%) | 78.11% |

What each dataset shows:

- **Spanish business PII bench** (in-domain, though it is our own public benchmark): entity recall reaches **86.7%** vs **58.1%** for the base model, fully-clean documents reach **45.9%** vs **5.0%**, and round-trip restoration reaches **94.7%** (`97.8%` on text, `91.6%` on PDF, up from `88.0%` before the proxy update), with **0 leaks** across all **1,776** structured IDs (`TAX_ID`, `PHONE`, `IBAN`, `NSS`, `BANKACCOUNT`), plus `98.1%` `PERSON` and `96.5%` `ADDRESS` recall. Two real weak spots stand out: letterhead cities (`60.1%` recall) and all-caps company names (`74.2%`, below the base model's `88.6%`). PDF extraction artifacts also raise guard blocks from `1.0%` (`text`) to `5.3%` (`pdf`).
- **MEDDOCAN** (Spanish clinical records, out of domain): overlapping direct-PII types transfer well zero-shot — `PERSON` **99.8%** (`2.0/1,003` leaks), `EMAIL` **100.0%**, `PHONE` **100.0%**, `DOB` **98.8%**, and `ADDRESS` **89.9%** — and round-trip restoration reaches **99.1%** (`0` blocked). Low recall on hospitals (`13.8%`), clinical episode IDs (`50.6%`), and synthetic `NSS` (`55.9%`) reflects policy and format differences.
  - **Bug found and fixed:** Before the anti-merge check, split `Nombre:` / `Apellidos:` form headers caused the model to emit `[PERSON_1]` for both lines while leaving `[PERSON_1]` out of `<vault>` (`234/250` docs), dropping round-trip restoration to `6.67%`. Enabling `anti_merge` splits the mismatched surname into its own placeholder and restores both entries into `<vault>`, lifting round-trip restoration from **6.67% → 99.07%** (seed-0 failures `234/250 → 4/250`; base `0.80% → 87.60%`).
- **MAPA ES** (EU legal judgments, out of domain): entity recall is low (**20.4%** vs **66.2%** for the base model) because our business-proxy policy keeps public case-law names and EU courts verbatim. The strict `clean_proxy` rate is higher (**57.6%** vs **25.3%**) and round-trip is **98.1%** vs **78.1%** because the base model over-redacts legal dates and amounts. That is a **policy mismatch, not a win**: anonymizing court judgments would require a legal-domain prompt and fine-tune.

### 4.6 Live End-to-End Round-Trip Utility (`gpt-6.1-terra` & `gpt-4.1-2025-04-14`)

On 180 stratified ES/EN/bilingual business tasks (`900` deterministic slots = `530` entity/coref slots + `370` business-fact slots) plus 24 targeted coreference reference challenges (`title_only`, `shared_surname`, `quoted_thread`):

| Arm / Model | Frontier Model | Exact Tasks (`5/5`) | Entity Slots | All Slots | Coref References | Outbound PII Leaks |
|---|---|---:|---:|---:|---:|---:|
| Original (no privacy) | `gpt-4.1-2025-04-14` | 180/180 (100%) | 530/530 | 900/900 | — | 100% raw |
| Gold `[REDACTED]` | `gpt-4.1-2025-04-14` | **0/180 (0%)** | **0/530 (0%)** | 370/900 (41.1%) | — | 0 |
| **`R5-s2` + proxy** | **`gpt-6.1-terra`** | **180/180 (100%)** | **530/530** | **900/900** | **24/24** | **0** |


### 4.7 Running It on a Laptop (GGUF Quantizations)

The merged BF16 model needs ~17 GB, more than most laptop GPUs have. For local use we publish text-only GGUF builds at [`galerna/galerna-anon-1.0-8b-GGUF`](https://huggingface.co/galerna/galerna-anon-1.0-8b-GGUF): converted with `llama.cpp` (`convert_hf_to_gguf.py`, vision tower dropped) and plain-quantised with `llama-quantize`. The embedded chat template is byte-identical to the BF16 model's, and `llama-server` tokenization matched `transformers` on 20/20 prompts.

We re-ran a 200-document held-out sample (`seed=2026`, all 7 gated slices) on each quantization through the same shipped proxy and outbound guard (`T=0.2`, `top_p=0.95`, `seed=0`, `max_tokens=2048`; HF Job `6b1489ff…`, NVIDIA A10G):

| Model | File size | Clean proxy | Round-trip | Leaks after guard | Decode, single stream (A10G) | VRAM at 8k context (f16 KV, est.) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 (seed 0 / 3-seed mean) | 17.0 GB | 93.50% / 94.00% | 99.50% | 0 | — | — |
| `Q8_0` | 9.03 GB | **94.50%** | 99.50% | **0** | 50.8 tok/s | ~10.3 GB |
| `Q5_K_M` | 6.06 GB | **94.50%** | 99.50% | **0** | 69.7 tok/s | ~7.3 GB |
| `Q4_K_M` | 5.20 GB | 93.00% | 99.00% | **0** | 78.1 tok/s | ~6.4 GB |

All three quantizations pass the zero-leak gate. `Q8_0` and `Q5_K_M` sit at the top of the BF16 seed-to-seed band (93.5%–94.5% on these 200 documents); `Q4_K_M` is 0.5 pp below BF16 seed 0 (one extra round-trip miss, on `round3-challenge`). `Q4_K_M` fits an 8 GB laptop GPU; `Q5_K_M` is the better choice from 12 GB. Speeds above were measured on the A10G; we have not measured laptop GPUs. Conversion and the parity check cost `~$1.79` (Section 7); the job scripts are in `gguf/` and the full parity results in `results/gguf/parity_summary.json`.

```bash
hf download galerna/galerna-anon-1.0-8b-GGUF galerna-anon-1.0-8b-Q5_K_M.gguf --local-dir .
llama-server -m galerna-anon-1.0-8b-Q5_K_M.gguf -c 8192 -ngl 99 --host 127.0.0.1 --port 8080
```

Send `PRIVACY_PROXY_SYSTEM_PROMPT` from `proxy/prompts.py` verbatim as the system message (without one, Ministral 3's chat template injects the current date), then run the model output through the same deterministic proxy and outbound guard.

---

## 5. How to Reproduce

Inside the public Halo 1.3.0 container (`hopper-1.3.0` or `blackwell-1.3.0`, zero extra installs, zero API keys):

```bash
# Multi-seed evaluation (3 seeds) on merged BF16 Galerna Anon 1.0 8B:
python3 competition/privacy-proxy/eval/run_multiseed.py \
  --model galerna/galerna-anon-1.0-8b \
  --eval-repo galerna/galerna-anon-eval \
  --gen-seeds 0,1,2 --temperature 0.2 --batch-size 32 \
  --general-check --output-dir /tmp/galerna-anon-eval-model

# Same command on the unmodified base model:
python3 competition/privacy-proxy/eval/run_multiseed.py \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --eval-repo galerna/galerna-anon-eval \
  --gen-seeds 0,1,2 --temperature 0.2 --batch-size 32 \
  --general-check --output-dir /tmp/galerna-anon-eval-base
```

Use the work branch of the luckeyfaraday/halo fork. The base is db5cca3f. Pin whitehalo==1.3.0 and run from the checkout root in the matching Halo image. The evaluation commands above read the published weights. Retraining is a separate, much longer job.

To rebuild the policy, run python3 competition/privacy-proxy/retrain.py in a fresh container with a single supported GPU and writable scratch space under /tmp. The script downloads the three training files, verifies their hashes and rewrites the original machine paths in the saved recipes. Its output is /tmp/galerna-anon-retrain/merged-bf16. Sampling uses vLLM 0.32.0 in a separate Python 3.12 environment created with uv. It needs network access for that environment and the Hub downloads. No private staging account or upload is used.

The original SFT run on an H100 ended at checkpoint 2540. On an RTX 6000 PRO, we merged that adapter, sampled eight responses for each of 2,400 prompts with seed 0, and trained round one on 214 non-tied groups through step 203. Round five starts from that merged round-one model. With seed 137, 2,300 prompts yielded 1,652 usable groups. The bucket selector retained 1,000. We selected checkpoint 150 from the original schedule and merged the three adapters into the base model for evaluation. The round-five hosting job timed out after persisting the selected adapter. A separate job completed the final evaluation. Freshly sampled rollouts and step counts can vary across hardware.

Training configs and robustness scripts in this repository:

- Stage 1 LoRA SFT: `competition/privacy-proxy/configs/sft_ministral3_8b_lora.yaml`
- Stage 2 Offline GRPO: `competition/privacy-proxy/configs/round5_seed137.yaml`
- Fresh unseen eval generator (stdlib-only, zero API calls): `python3 competition/privacy-proxy/eval/gen_fresh.py --seed 42 --n 250`
- Robustness results & scripts: `competition/privacy-proxy/results/robustness/` (`baselines/`, `tiers/`, `cross-generator/`, `external/`), `competition/privacy-proxy/eval/baselines/`, `competition/privacy-proxy/eval/cross_gen/`, and `competition/privacy-proxy/reward/tier_scorer.py`.

---

## 6. Third-Party Materials

| Asset | Version / Identifier | License | Role |
|---|---|---|---|
| Base model | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | Apache-2.0 | Post-trained base model |
| Training framework | `whitecircle/halo` (1.3.0, base commit `db5cca3f`) | Halo License | SFT and Offline GRPO training |
| General retention | `HuggingFaceH4/ultrachat_200k` (900 rows) | MIT | General-capability replay in SFT |
| General retention | `OpenAssistant/oasst2` ES subset (650 rows) | Apache-2.0 | Spanish general-capability replay in SFT |
| General retention | `CohereForAI/aya_dataset` ES subset (250 rows) | Apache-2.0 | Spanish general-capability replay in SFT |
| Synthetic data gen | `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | Permissive | 8,250 unstructured ES/EN/mixed SFT rows |
| Eval & dev gen | `openai:gpt-4o-mini-2024-07-18`, `openai:gpt-6.1-terra`, `openai:gpt-4.1-2025-04-14` | OpenAI Terms | OOD eval (200), `messy-dev` (120), v3 ablation data, live round-trip eval |
| Cross-gen eval | `google/gemini-3.8-flash` (OpenRouter), `mistral-large-2512` (Mistral API) | Provider Terms | Cross-generator messy eval sets (`messy-gemini`, `messy-mistral`, 120 docs each) |
| PII baselines | `presidio-analyzer` 2.2.366, `urchade/gliner_multi_pii-v1`, `OpenMed/privacy-filter-multilingual` | MIT / Apache-2.0 | Real-tool baseline comparisons under pipeline parity |
| External evals | `galerna/spanish-business-pii-bench`, `bigbio/meddocan` (test), `joelito/mapa` (ES) | CC-BY-4.0 | In-domain public business benchmark and out-of-domain clinical/legal transfer checks |

---

## 7. Platforms Used & Total Spend

| Platform | What we used it for | Measured Spend |
|---|---|---:|
| **Modal** | Stage 1 LoRA SFT (`1× H100 80GB`, Halo `hopper-1.3.0`), G1 3B vs 8B check, and Stage 1 evaluation (~4.7 H100-h) | **$18.46** |
| **Token Factory by Nebius** | Generated 8,250 synthetic unstructured Spanish/English/bilingual business documents with `deepseek-ai/DeepSeek-V4.1-Flash-1017` | Partner credits |
| **Hugging Face** | Hosted model, datasets, trajectories, and this Space; ran Stage 2 Offline GRPO rounds (R1 `$4.78`, R2 `$8.58`, R3 `$10.16`, R4 `$9.48`, R5 & From-Zero `$40.00`), v3 ablation (`$17.20`), final 3-seed eval + BF16 merge (`$6.57`), GGUF conversion (`~$0.25`, CPU) and parity check (`~$1.54`, A10G), robustness baselines (`~$4.15`), cross-generator 3-seed eval (`~$2.19`), external benchmarks (`~$10.10`: job `6b135d1e…` ~2h 58m `~$8.20` + job `6b137c48…` ~42m `~$1.90`), proxy-replay verification (`~$0.13`, `a10g` job `6b139517…`), and CPU tier/name-fix replays (`<$0.02`) on HF Jobs (`1× RTX 6000 PRO`, `$2.75/hr`) | **$114.88** (+ `~$0.27` CPU) |
| **OpenAI** | Live frontier round-trip utility & identity evals (`gpt-4.1-2025-04-14` `$1.64`, `gpt-6.1-terra` `$0.98`), `messy-dev` generation (`$1.23`), v3 Terra ablation data (`$3.64`), demo round-trip examples (`$0.01`), plus Codex coding agent | **$7.50** |
| **OpenRouter / Google & Mistral API** | Cross-generator messy eval sets: `google/gemini-3.8-flash` (`$1.57`) and `mistral-large-2512` (`~$0.95`) | **~$2.52** |
| **Mistral** | Base model `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`ft-mistral` track) | Open weights |

*Reconciled totals across all training rounds, ablations, and robustness evaluations: **$133.34 GPU** (`$18.46` Modal + `$114.88` HF Jobs GPU, plus `~$0.27` HF Jobs CPU: GGUF conversion `~$0.25` and replays `<$0.02`) and **~$10.02 API** (`$7.50` OpenAI + `~$2.52` cross-generator OpenRouter/Mistral).*

---

## 8. Limitations

- **Messy prose and informal addresses:** On unseen messy text across three model labs, leaks occur on `51%–57%` of documents (`25.56%` / `14.72%` / `4.45%` strict clean), driven overwhelmingly by informal, rural, and landmark addresses (`78/82` Tier 1 leaks on `messy-dev`).
- **Human-written stress texts vs. rules+GLiNER:** On 30 independent human-written Spanish texts, Galerna Anon leaks `0` person names and ties our rules-plus-GLiNER production redactor on covered leaks (`100 vs 100`), restores fewer answers (`24/30 vs 29/30`), blocks `2/30` texts (`0/30` for rules+GLiNER), and merges more distinct people (`8 vs 2`), though it splits far fewer multi-form entities (`16/92 vs 68/98`). Most leaks on human text (`97/123`) are Tier 2 context (standalone cities and public institutions/courts).
- **Letterhead cities and all-caps companies:** On our public Spanish business PII bench, standalone letterhead cities (`60.1%` recall) and all-caps company names (`74.2%`, below base's `88.6%`) remain weak spots.
- **Name-variant & anti-merge caveat:** `enable_name_variants=True` and `enable_anti_merge=True` (both on by default) were developed while inspecting those 30 human texts; the `3 → 0` PERSON-leak and `15 → 8` merge reductions there need confirmation on a fresh sealed batch.
- **Length and deployment:** Trained on synthetic ES/EN business documents up to ~2,500 characters; very long dense tables (>4k tokens) can hit generation limits and fail closed via the outbound guard. Always deploy behind the deterministic proxy grounding repair, name-variant linking, anti-merge check, and fail-closed outbound guard rather than trusting raw model output directly.
