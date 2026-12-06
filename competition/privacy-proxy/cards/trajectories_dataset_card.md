---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
  - es
tags:
  - halo
  - whitecircle-halo-competition
  - agent-trajectories
---

# Galerna Anon 1.0 8B — Agent Trajectories

Scrubbed coding-agent session trajectories for **Galerna Anon 1.0 8B** (`galerna/galerna-anon-1.0-8b`), trained with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition** (`ft-mistral` track).

- **Team:** Galerna
- **Model:** [`galerna/galerna-anon-1.0-8b`](https://huggingface.co/galerna/galerna-anon-1.0-8b)
- **Writeup:** [https://huggingface.co/spaces/galerna/galerna-anon-writeup](https://huggingface.co/spaces/galerna/galerna-anon-writeup)
- **License:** Apache-2.0

## Contents (`trajectories.tar.gz`, 7.3 MB compressed / 31.2 MB uncompressed)

68 competition-only session transcripts (18,612 records) across 4 agent harnesses:
- `claude/` — 7 Claude Code JSONL session files (7,194 records)
- `codex/` — 3 Codex CLI JSONL session files (1,483 records)
- `antigravity/` — 26 Antigravity JSONL session transcripts (2,963 records)
- `galerna/` — 32 Galerna worker/conductor JSONL thread transcripts (6,972 records)

All sessions were filtered to competition work only, stripped of bookkeeping, global rules, agent memory, private test-pack content, and non-competition records, neutralized for local paths and hostnames (`/home/user/`, `workstation`), scrubbed for secrets, network addresses, and personal/company identifiers, and verified with `trufflehog` (`0` verified secrets) and exhaustive n-gram/pattern auditing (`0` real hits).
