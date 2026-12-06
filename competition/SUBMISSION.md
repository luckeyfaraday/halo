# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: `modal`, `nebius`
- Team lead: `@luckeyfaraday`
- Branch of the public fork that holds the final code: `work`

## What changed and why

**Galerna Anon 1.0 8B** post-trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` with LoRA SFT and Offline GRPO in Halo 1.3.0 as a local Spanish/English round-trip privacy proxy. It replaces sensitive PII with coreference-consistent typed placeholders (`[PERSON_1]`, `[COMPANY_1]`, `[TAX_ID_1]`, `[IBAN_1]`, etc.) and a local reversible JSON vault before frontier-model calls, paired with deterministic proxy grounding repair, unambiguous name-variant linking (`proxy/names.py`, `proxy/name_variants.py`), an anti-merge check (`proxy/anti_merge.py`), and a fail-closed outbound guard (`proxy/outbound_guard.py`).

- Model (merged BF16, private until cutoff): `galerna/galerna-anon-1.0-8b` (final pick: `R5-s2`, `checkpoint-150`)
- Training dataset (private until cutoff): `galerna/galerna-anon-training`
- Evaluation dataset (private until cutoff): `galerna/galerna-anon-eval`
- Trajectories (private until cutoff): `https://huggingface.co/datasets/galerna/galerna-anon-trajectories/resolve/main/trajectories.tar.gz`
- Writeup & Round-trip demo (private until cutoff): `https://huggingface.co/spaces/galerna/galerna-anon-writeup` (`demo.html`)

## Result

3-seed evaluation (`gen-seeds 0,1,2`, `temperature=0.2`, `n=1,420/seed`, `4,260` evaluations per model on `1× RTX 6000 PRO`, `63 min` for the fine-tuned model; same job `6b13363c5f905d9800575747`):

- **Clean proxy rate (headline):** `13.36%` (base) → **`94.88%`** (`±0.15%`, **+81.52 pp**)
- **Round-trip clean rate:** `44.11%` → **`99.70%`** (`±0.04%`)
- **Readable leaks before / after guard:** `537.0 / 199.0` → **`0.0 / 0.0`**; **Blocked:** `723.7` → **`0.0`**
- **Mean reward:** `0.2875` → **`0.9708`** (`±0.0011`)
- **Per-slice clean proxy rate (`base → R5-s2`):** `heldout-biz-es` `0.00% → 93.73%`, `adversarial-nonpii` `30.89% → 100.00%`, `fresh` `0.00% → 100.00%`, `ood-unstructured-es-en` `11.33% → 90.00%`, `round2-challenge` `62.29% → 100.00%`, `round3-challenge` `1.67% → 79.44%`, `round4-challenge` `10.00% → 100.00%`.
- **General check (`n=20`):** `19/20` objective (`0` spurious tags) vs base `20/20` (`0` spurious).
- **Live round-trip utility (`gpt-6.1-terra`):** `180/180` exact tasks, `530/530` entity answers, `900/900` slots, `24/24` coreference references (`0` outbound leaks).
- **Shipped proxy (`enable_name_variants=True`, `enable_anti_merge=True`):** `0` regressions on the 1,420-doc 3-seed eval (`4,260` runs); `messy-dev` `25.56% ± 1.27%` clean across 3 seeds (`94.7%` round-trip).
- **Robustness audit (see writeup):** Evaluated under the shipped proxy against 4 real PII tools (`1.06%–14.86%` clean on 1,420 docs) and 5-shot base (`11.69%`), cross-generator messy sets (`25.56%` / `14.72%` / `4.45%` clean), 30 human-written Spanish texts (aggregate only: `0` person leaks, ties GLiNER+rules `100 vs 100` on covered leaks while winning on linking `16/92 vs 68/98`), and 3 public Spanish benchmarks (`spanish-business-pii-bench` `86.7%` recall / `94.7%` round-trip / `0` structured-ID leaks; MEDDOCAN `99.1%` round-trip after the anti-merge fix; MAPA ES policy mismatch).

## How to reproduce

```bash
python3 competition/privacy-proxy/eval/run_multiseed.py \
  --model galerna/galerna-anon-1.0-8b \
  --eval-repo galerna/galerna-anon-eval \
  --gen-seeds 0,1,2 --temperature 0.2 --batch-size 32 \
  --general-check --output-dir /tmp/galerna-anon-eval
```

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0)
- `HuggingFaceH4/ultrachat_200k` (MIT, 900 general-retention rows)
- `OpenAssistant/oasst2` (Apache-2.0, 650 Spanish general-retention rows)
- `CohereForAI/aya_dataset` (Apache-2.0, 250 Spanish general-retention rows)

## Limits

Trained on synthetic ES/EN/mixed business documents up to ~2,500 chars; very long dense tables (>4k tokens) can hit generation limits and fail closed via the outbound guard. Informal/rural addresses and unseen messy prose remain harder (`messy-dev` `25.56% ± 1.27%` clean across 3 seeds; `14.72%` and `4.45%` on denser cross-generator sets). Always run behind the deterministic proxy grounding repair, anti-merge check, and outbound guard.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @luckeyfaraday, 2026-12-02
