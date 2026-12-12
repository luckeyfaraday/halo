---
title: Galerna Anon 1.0 8B — Halo Writeup
emoji: 🔒
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
---

# Galerna Anon 1.0 8B — White Circle Halo Competition Writeup

Static writeup and **[Round-trip demo](demo.html)** for **Galerna Anon 1.0 8B** (`ft-mistral`, Galerna).

[Watch the Claude Code session](claude-session.mp4) · The writeup explains both the automatic proxy and optional MCP tools for Claude Code and Codex. The clip uses GLiNER on fictional records. Section 4 reports the 8B results.

**Main benchmark results** 94.88% ± 0.15% clean proxy on 1,420 ES/EN business docs (3 seeds, 0.0 leaks, 0.0 blocked, 99.70% round-trip clean vs 13.36% base 0-shot, 11.69% base 5-shot, and 1.06%–14.86% for real PII tools under the current shipped proxy); 25.56% / 14.72% / 4.45% strict clean on messy prose across OpenAI / Google / Mistral generators; 86.7% entity recall, 94.7% round-trip, and 0/1,776 structured-ID leaks on our public Spanish business PII bench; 99.1% round-trip on MEDDOCAN after the anti-merge fix. Full robustness tables are in the writeup.
