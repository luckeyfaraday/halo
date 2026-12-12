---
license: other
license_name: halo-and-apache-2.0
license_link: https://whitecircle.com/halo/competition/terms.md
language:
- en
- es
tags:
- halo
- white-circle-halo-competition
- agent-trajectories
- privacy
---
# Galerna Anon 1.0 8B development traces

Galerna used [Halo](https://github.com/whitecircle/halo) to train [Galerna Anon 1.0 8B](https://huggingface.co/galerna/galerna-anon-1.0-8b) for the White Circle Halo Competition, track `ft-mistral`. These redacted session extracts document how the team developed, evaluated and packaged the model and proxy. The [technical writeup](https://huggingface.co/spaces/galerna/galerna-anon-writeup) gives the reproduction instructions. The logs are separate from training and evaluation inputs.

## Coverage

The archive spans December 1–12, 2026. Its 78 UTF-8 JSON Lines files contain 11,135 records. A task may appear in both a coding session and a Galerna coordination log. Counts refer to files and events, not distinct tasks.

| Source | Files | Records |
| --- | ---: | ---: |
| Antigravity | 34 | 4,373 |
| Claude Code | 10 | 2,378 |
| Codex | 4 | 558 |
| Galerna coordination | 30 | 3,826 |

The development files cover model and data preparation, training rounds, validation and proxy changes. The Galerna logs include an OpenCode status check of training jobs and saved results. The two continued Antigravity sessions use their original step numbers, beginning the extensions at 105 for training and 247 for submission preparation.

- The guard and robustness files cover outbound checks, name variants, external evaluation, cross-generator tests, comparisons with other tools and portable evaluation paths.
- The GGUF and results files cover conversion, parity tests and the evaluation writeup. Earlier measurements and failed attempts remain in the history. Use the submitted result files for the reported metrics.
- The submission and review extracts cover competition checks and packaging. The December 12 Codex extract includes reproduction work, the model card and the Claude Code and MCP example. The example uses a separate local detector.

## Reading the files

Extract `trajectories.tar.gz` and read each file in `trajectories/` in order. Each record has a source-local `index`, a timestamp in `time` and an event `type`. The index is the Antigravity step or a line number in the source log or earlier export. References are local to a file. Claude Code uses `blocks` for tool calls and results. Codex and Galerna use `ref` to connect events. Antigravity preserves step order and tool lists.

This export selects technical work from saved sessions. It preserves available commands, changes, errors, checks and decisions. Gaps reflect omitted events. We excluded unrelated work, system instructions, private reasoning, binary data and administrative metadata. We removed authentication and redemption material, personal information, machine identifiers and confidential evaluation examples. Markers include `[omitted]`, `[name]`, `[account]`, `[identifier]`, `[url]` and `[opaque]`. A tilde stands for a home directory. Source truncation and prior redactions may remain. Commands can contain placeholders and should not be run directly.

Three malformed records in a mixed Claude Code session were skipped. For 80 tool calls, `result_metadata` gives the original result status and timestamp with the body withheld. Four calls with no usable result have `result_unavailable` set to true. No missing result was inferred.

## Integrity and licensing

SHA-256 of `trajectories.tar.gz` is `f9d2d1332810bf19fc9221dee7efdd12db9ab71e70edf390e2c2fa0392e79653`.

Under [section 6.2 of the competition terms](https://whitecircle.com/halo/competition/terms.md), changes to Halo fall under the Halo License. Separable original material falls under Apache 2.0. Third-party excerpts retain their respective licenses.
