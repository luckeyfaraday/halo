# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: TBD
- Team lead: @luckeyfaraday
- Branch of the public fork that holds the final code: work

## What changed and why

Post-training Ministral 3 (`mistralai/Ministral-3-8B-Instruct-2512-BF16`) with LoRA SFT and offline GRPO in Halo as a local Spanish/English round-trip privacy proxy. The model replaces sensitive PII with coreference-consistent typed placeholders and a reversible JSON vault before frontier-model calls, preserving downstream task utility while keeping raw PII local. Training runs, evaluation numbers, and public Hugging Face links are pending.

## Result

Pending — training and evaluation runs have not been measured yet.

## How to reproduce

```bash
# TBD — final one-command eval will be added once the model and dataset are published.
```

## What it builds on

TBD

## Limits

TBD

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @luckeyfaraday, 2026-12-02
