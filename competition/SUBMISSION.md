# Galerna Anon 1.0 8B

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`, `nebius`
- Team lead: @luckeyfaraday
- Branch of the public fork that holds the final code: `release-anon`

## What changed and why

We trained Ministral 3 8B with LoRA SFT and offline GRPO to mask sensitive data consistently. A local proxy checks output and restores values. Modal ran SFT and early evaluations. Nebius generated synthetic training documents.

**Claude Code and Codex.** Our client masks requests automatically in proxied sessions. MCP tools mask and restore files on demand. The [Claude Code replay](privacy-proxy/writeup/claude-session.mp4) uses GLiNER. We evaluated the 8B model separately.

## Result

On 1,420 synthetic Spanish, English and mixed business documents per seed, the clean proxy rate rose from 13.36% to 94.88% across three seeds with the same guard. Round-trip accuracy reached 99.70%. There were zero readable leaks after the guard in 4,260 fine-tuned evaluations. The general check fell from 20/20 to 19/20.

## How to reproduce

Use the Halo 1.3.0 Blackwell image at the repository root on one RTX 6000 PRO.

```bash
python3 competition/privacy-proxy/eval/run_multiseed.py --model galerna/galerna-anon-1.0-8b --eval-repo galerna/galerna-anon-eval --gen-seeds 0,1,2 --temperature 0.2 --batch-size 32 --general-check --output-dir /tmp/galerna-anon-eval
```

For the baseline, use `mistralai/Ministral-3-8B-Instruct-2512-BF16` and a separate output directory. Retrain with `python3 competition/privacy-proxy/retrain.py` in a fresh Halo 1.3.0 container. See the [writeup](https://huggingface.co/spaces/galerna/galerna-anon-writeup) for checkpoints.

## What it builds on

Ministral 3 8B, HuggingFaceH4/ultrachat_200k, OpenAssistant/oasst2 and CohereForAI/aya_dataset. The manifest lists the licenses.

## Limits

Strict clean rate fell to 25.56% on messy development prose. Long inputs can be blocked. Unseen documents may still expose identifiers.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @luckeyfaraday, 2026-12-02
