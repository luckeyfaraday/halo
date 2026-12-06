#!/usr/bin/env python3
"""Summarise a G1 base-model comparison from `eval/run.py --predictions-jsonl` outputs.

Re-scores every saved completion locally against the gold mentions and reports, per model
and per slice: item leak rate, mention-level PII recall, placeholder precision, format
validity, round-trip and reward scores, and the harness's amortised per-item latency.

Malformed completions (unparseable <anonymized>/<vault>) count every gold mention of the item
as missed, and count the item as leaking when it has gold mentions: a proxy that cannot parse
its own output has protected nothing.

    python3 eval/summarize_g1.py --dataset-dir ~/halo-comp/data/v1 \
        --model ministral3_8b=results/g1_ministral3_8b_preds.jsonl \
        --model ministral3_3b=results/g1_ministral3_3b_preds.jsonl \
        --output-json results/g1_summary.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from proxy.parser import is_valid_placeholder, parse_proxy_output
from reward.scorer import _align_mentions_to_anonymized


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pct(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def summarise(records: list[dict[str, Any]], gold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    gold_mentions = protected = tp = fp = 0
    leaking_items = hard_id_items = parse_ok = vault_ok = rt_clean = clean = 0
    pii_free = pii_free_over_redacted = hard_gate_items = length_drift_items = 0
    rewards: list[float] = []
    corefs: list[float] = []
    preservations: list[float] = []
    latencies: list[float] = []

    for rec in records:
        row = gold[rec["id"]]
        mentions = sorted(row["mentions"], key=lambda m: (int(m["start"]), int(m["end"])))
        rw = rec["reward"]
        rewards.append(rw["total_reward"])
        corefs.append(rw.get("coref_score", 0.0))
        preservations.append(rw.get("preservation_score", 0.0))
        latencies.append(rec["latency_ms"])
        if rw.get("hard_gate_triggered"):
            hard_gate_items += 1
        if any(str(g).startswith("non_pii_length_drift") for g in rw.get("hard_gate_reasons", [])):
            length_drift_items += 1
        gold_mentions += len(mentions)
        if not mentions:
            pii_free += 1

        parsed = parse_proxy_output(rec["model_output"])
        if not (parsed.valid_xml and parsed.valid_json):
            if mentions:
                leaking_items += 1
            continue
        parse_ok += 1
        if rw["is_bijection"] and not rw["parse_errors"]:
            vault_ok += 1
        rt_clean += int(rw["roundtrip_clean"])
        clean += int(rw["clean_proxy"])

        leaked = len(rw["leaked_mentions"])
        protected += len(mentions) - leaked
        if leaked or rw["leaked_structured_ids"]:
            leaking_items += 1
        if rw["leaked_structured_ids"]:
            hard_id_items += 1

        assigned, spurious = _align_mentions_to_anonymized(row["source_text"], parsed.anonymized, mentions)
        tp += sum(1 for ph in assigned if ph is not None and is_valid_placeholder(ph))
        fp += len(spurious)
        if not mentions and (spurious or parsed.vault):
            pii_free_over_redacted += 1

    lat_sorted = sorted(latencies)
    return {
        "n": n,
        "gold_mentions": gold_mentions,
        "item_leak_rate": _pct(leaking_items, n),
        "hard_id_leak_rate": _pct(hard_id_items, n),
        "pii_recall": _pct(protected, gold_mentions),
        "placeholder_precision": _pct(tp, tp + fp),
        "spurious_placeholders": fp,
        "pii_free_items": pii_free,
        "pii_free_over_redacted_rate": _pct(pii_free_over_redacted, pii_free),
        "parse_valid_rate": _pct(parse_ok, n),
        "vault_valid_rate": _pct(vault_ok, n),
        "roundtrip_clean_rate": _pct(rt_clean, n),
        "clean_proxy_rate": _pct(clean, n),
        "hard_gate_rate": _pct(hard_gate_items, n),
        "length_drift_gate_rate": _pct(length_drift_items, n),
        "mean_coref_f1": round(statistics.mean(corefs), 4) if corefs else None,
        "mean_preservation": round(statistics.mean(preservations), 4) if preservations else None,
        "mean_reward": round(statistics.mean(rewards), 4) if rewards else None,
        "p50_latency_ms": round(statistics.median(lat_sorted), 1) if lat_sorted else None,
        "p95_latency_ms": round(lat_sorted[min(n - 1, int(0.95 * n))], 1) if lat_sorted else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, help="tag=path/to/preds.jsonl")
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args(argv)

    gold: dict[str, dict[str, Any]] = {}
    for path in sorted(args.dataset_dir.glob("*.jsonl")):
        if path.stem.startswith("train"):
            continue
        for row in _load_jsonl(path):
            gold[row["id"]] = row

    out: dict[str, Any] = {}
    for spec in args.model:
        tag, _, path = spec.partition("=")
        records = _load_jsonl(Path(path))
        by_slice: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            by_slice.setdefault(rec["slice"], []).append(rec)
        out[tag] = {
            "overall": summarise(records, gold),
            "slices": {s: summarise(recs, gold) for s, recs in by_slice.items()},
        }

    text = json.dumps(out, indent=2, ensure_ascii=False)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
