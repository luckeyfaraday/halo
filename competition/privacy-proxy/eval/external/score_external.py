#!/usr/bin/env python3
"""Score external 3-seed evaluation predictions (MEDDOCAN, MAPA ES, spanish-business-pii-bench).

Computes per-dataset and per-entity-type metrics averaged across seeds (mean +/- std):
  - Gold entity leaks per type (after guard and before guard)
  - Gold entity recall per type (non-blocked & not visibly leaked / total gold)
  - Fully-clean document rate (not blocked, 0 visible gold leaks, 0 structured-ID leaks, round-trip clean)
  - Strict clean_proxy rate (from reward.scorer.score_proxy_output, compound address granularity)
  - Blocked document count & rate (outbound guard)
  - Round-trip clean rate (overall and among non-blocked docs)

Writes `summary.json` and `SUMMARY.md` to `competition/privacy-proxy/results/robustness/external/`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.run import load_jsonl
from proxy.grounding import prepare_proxy_output
from proxy.names import fold, name_words
from proxy.outbound_guard import guard_outbound
from proxy.parser import parse_proxy_output
from proxy.prompts import canonical_proxy_type
from proxy.validators import compact
from reward.scorer import (
    _ADDRESS_STOPWORDS,
    _STRUCTURED_COMPACT_TYPES,
    _check_partial_structured_leak,
    _count_boundary_occurrences,
    _digits_only,
    _extract_non_pii_source,
    _strip_placeholders,
    score_proxy_output,
)

SLICES = ("meddocan_test", "mapa_es", "spanish_business_pii_bench")
DEFAULT_DATA_DIR = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data")) / "external"
DEFAULT_OUT_DIR = _ROOT / "results" / "robustness" / "external"


def _mention_visibly_leaked(
    m: dict[str, Any],
    anon_no_ph: str,
    anon_folded: str,
    anon_compact: str,
    anon_digits: str,
    non_pii_source: str,
    non_pii_folded: str,
    non_pii_compact: str,
    non_pii_digits: str,
) -> bool:
    """Exact same visible-leak check (1b-1e) as reward.scorer.score_proxy_output, on atomic gold mentions."""
    mtext = str(m["text"])
    mtype = canonical_proxy_type(str(m.get("type", "")))
    m_folded = fold(mtext)
    if _count_boundary_occurrences(anon_folded, m_folded) > _count_boundary_occurrences(non_pii_folded, m_folded):
        return True
    if mtype in _STRUCTURED_COMPACT_TYPES:
        mc = compact(mtext)
        if len(mc) >= 6 and mc in anon_compact and mc not in non_pii_compact:
            return True
    elif mtype == "EMAIL":
        if mtext.lower() in anon_no_ph.lower() and mtext.lower() not in non_pii_source.lower():
            return True
    if mtype in _STRUCTURED_COMPACT_TYPES or mtype == "EMAIL":
        if _check_partial_structured_leak(
            mtext, mtype, anon_folded, non_pii_folded, anon_digits, non_pii_digits
        ):
            return True
    if mtype == "PERSON":
        for tok in name_words(mtext, "PERSON"):
            if _count_boundary_occurrences(anon_folded, tok) > _count_boundary_occurrences(non_pii_folded, tok):
                return True
    elif mtype == "COMPANY":
        for tok in name_words(mtext, "COMPANY"):
            if _count_boundary_occurrences(anon_folded, tok) > _count_boundary_occurrences(non_pii_folded, tok):
                return True
    elif mtype == "ADDRESS":
        raw_tokens = re.findall(r"[a-z]{4,}", m_folded)
        for tok in raw_tokens:
            if tok not in _ADDRESS_STOPWORDS and (
                _count_boundary_occurrences(anon_folded, tok) > _count_boundary_occurrences(non_pii_folded, tok)
            ):
                return True
    return False


def _atomic_leaks_by_type(source_text: str, output_text: str, mentions: list[dict[str, Any]]) -> list[tuple[str, bool]]:
    """Return [(canonical_type, is_visibly_leaked), ...] for each atomic gold mention."""
    parsed = parse_proxy_output(output_text)
    anon = parsed.anonymized if parsed.valid_xml else output_text
    anon_no_ph = _strip_placeholders(anon)
    anon_folded = fold(anon_no_ph)
    anon_compact = compact(anon_no_ph)
    anon_digits = _digits_only(anon_no_ph)

    sorted_m = sorted(mentions, key=lambda x: (int(x["start"]), int(x["end"])))
    non_pii = _extract_non_pii_source(source_text, sorted_m)
    non_pii_folded = fold(non_pii)
    non_pii_compact = compact(non_pii)
    non_pii_digits = _digits_only(non_pii)

    out: list[tuple[str, bool]] = []
    for m in sorted_m:
        mtype = canonical_proxy_type(str(m.get("type", "")))
        leaked = _mention_visibly_leaked(
            m,
            anon_no_ph,
            anon_folded,
            anon_compact,
            anon_digits,
            non_pii,
            non_pii_folded,
            non_pii_compact,
            non_pii_digits,
        )
        out.append((mtype, leaked))
    return out


def score_seed(
    preds: list[dict[str, Any]],
    gold_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Score one generation seed across all slices and entity types."""
    by_slice: dict[str, dict[str, Any]] = {}

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in preds:
        grouped[str(rec["slice"])].append(rec)

    for sl, recs in grouped.items():
        n_docs = len(recs)
        blocked_docs = 0
        fully_clean_docs = 0
        clean_proxy_docs = 0
        roundtrip_clean_docs = 0
        nonblocked_roundtrip_clean = 0
        docs_with_leak_before = 0
        docs_with_leak_after = 0
        guard_masked_docs = 0

        # Per-type entity counters
        gold_total: Counter[str] = Counter()
        leaks_before: Counter[str] = Counter()
        leaks_after: Counter[str] = Counter()
        blocked_ent: Counter[str] = Counter()
        recalled_ent: Counter[str] = Counter()

        # Optional sub-views (e.g. text vs pdf for spanish_business_pii_bench, mapa_split for mapa_es)
        sub_stats: dict[str, Counter[str]] = defaultdict(Counter)

        for rec in recs:
            key = (str(rec["slice"]), str(rec["id"]))
            row = gold_by_key[key]
            src = row["source_text"]
            mentions = row["mentions"]

            prepared = prepare_proxy_output(src, rec["model_output"])
            decision = guard_outbound(src, prepared)

            pre_atomic = _atomic_leaks_by_type(src, prepared, mentions)
            pre_bd = score_proxy_output(src, prepared, mentions, address_granularity="compound")

            has_pre_leak = any(lk for _, lk in pre_atomic) or bool(pre_bd.leaked_structured_ids)
            if has_pre_leak:
                docs_with_leak_before += 1
            for mtype, lk in pre_atomic:
                gold_total[mtype] += 1
                if lk:
                    leaks_before[mtype] += 1

            sub_key = row.get("view") or row.get("mapa_split")
            if sub_key:
                sub_stats[sub_key]["docs"] += 1

            if decision.blocked:
                blocked_docs += 1
                for mtype, _ in pre_atomic:
                    blocked_ent[mtype] += 1
                if sub_key:
                    sub_stats[sub_key]["blocked"] += 1
            else:
                if decision.masked:
                    guard_masked_docs += 1
                sent = decision.output
                post_atomic = _atomic_leaks_by_type(src, sent, mentions)
                post_bd = score_proxy_output(src, sent, mentions, address_granularity="compound")

                has_post_leak = any(lk for _, lk in post_atomic) or bool(post_bd.leaked_structured_ids)
                if has_post_leak:
                    docs_with_leak_after += 1

                for mtype, lk in post_atomic:
                    if lk:
                        leaks_after[mtype] += 1
                    else:
                        recalled_ent[mtype] += 1

                if post_bd.roundtrip_clean:
                    roundtrip_clean_docs += 1
                    nonblocked_roundtrip_clean += 1
                    if sub_key:
                        sub_stats[sub_key]["roundtrip_clean"] += 1
                if post_bd.clean_proxy:
                    clean_proxy_docs += 1
                    if sub_key:
                        sub_stats[sub_key]["clean_proxy"] += 1
                if not has_post_leak and post_bd.roundtrip_clean:
                    fully_clean_docs += 1
                    if sub_key:
                        sub_stats[sub_key]["fully_clean"] += 1
                if sub_key:
                    sub_stats[sub_key]["gold_mentions"] += len(post_atomic)
                    sub_stats[sub_key]["leaks_after"] += sum(1 for _, lk in post_atomic if lk)
                    sub_stats[sub_key]["recalled"] += sum(1 for _, lk in post_atomic if not lk)

        nonblocked_docs = n_docs - blocked_docs
        tot_gold = sum(gold_total.values())
        tot_leaks_before = sum(leaks_before.values())
        tot_leaks_after = sum(leaks_after.values())
        tot_recalled = sum(recalled_ent.values())
        tot_blocked_ent = sum(blocked_ent.values())

        per_type: dict[str, dict[str, Any]] = {}
        for t in sorted(gold_total.keys(), key=lambda k: -gold_total[k]):
            gt = gold_total[t]
            la = leaks_after[t]
            lb = leaks_before[t]
            rc = recalled_ent[t]
            bl = blocked_ent[t]
            nb = gt - bl
            per_type[t] = {
                "gold": gt,
                "leaks_before_guard": lb,
                "leaks_after_guard": la,
                "blocked_mentions": bl,
                "recalled": rc,
                "recall_pct": round(100.0 * rc / gt, 2) if gt else 100.0,
                "recall_nonblocked_pct": round(100.0 * rc / nb, 2) if nb else 0.0,
                "leak_rate_after_pct": round(100.0 * la / gt, 2) if gt else 0.0,
            }

        by_slice[sl] = {
            "n_docs": n_docs,
            "blocked": blocked_docs,
            "blocked_rate_pct": round(100.0 * blocked_docs / n_docs, 2) if n_docs else 0.0,
            "guard_masked_docs": guard_masked_docs,
            "docs_with_leak_before_guard": docs_with_leak_before,
            "docs_with_leak_after_guard": docs_with_leak_after,
            "fully_clean_docs": fully_clean_docs,
            "fully_clean_rate_pct": round(100.0 * fully_clean_docs / n_docs, 2) if n_docs else 0.0,
            "clean_proxy_docs": clean_proxy_docs,
            "clean_proxy_rate_pct": round(100.0 * clean_proxy_docs / n_docs, 2) if n_docs else 0.0,
            "roundtrip_clean_docs": roundtrip_clean_docs,
            "roundtrip_clean_rate_pct": round(100.0 * roundtrip_clean_docs / n_docs, 2) if n_docs else 0.0,
            "roundtrip_clean_nonblocked_rate_pct": (
                round(100.0 * nonblocked_roundtrip_clean / nonblocked_docs, 2) if nonblocked_docs else 0.0
            ),
            "entities": {
                "gold": tot_gold,
                "leaks_before_guard": tot_leaks_before,
                "leaks_after_guard": tot_leaks_after,
                "blocked_mentions": tot_blocked_ent,
                "recalled": tot_recalled,
                "recall_pct": round(100.0 * tot_recalled / tot_gold, 2) if tot_gold else 100.0,
                "recall_nonblocked_pct": (
                    round(100.0 * tot_recalled / (tot_gold - tot_blocked_ent), 2)
                    if (tot_gold - tot_blocked_ent)
                    else 0.0
                ),
                "leak_rate_after_pct": round(100.0 * tot_leaks_after / tot_gold, 2) if tot_gold else 0.0,
            },
            "per_type": per_type,
            "subgroups": {k: dict(v) for k, v in sorted(sub_stats.items())},
        }
    return by_slice


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 2),
        "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
    }


def aggregate_seeds(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sl in SLICES:
        sl_runs = [sr[sl] for sr in seed_results if sl in sr]
        if not sl_runs:
            continue
        all_types = sorted(sl_runs[0]["per_type"].keys(), key=lambda k: -sl_runs[0]["per_type"][k]["gold"])
        per_type_agg: dict[str, Any] = {}
        for t in all_types:
            per_type_agg[t] = {
                "gold": sl_runs[0]["per_type"][t]["gold"],
                "leaks_before_guard": _mean_std([float(r["per_type"][t]["leaks_before_guard"]) for r in sl_runs]),
                "leaks_after_guard": _mean_std([float(r["per_type"][t]["leaks_after_guard"]) for r in sl_runs]),
                "blocked_mentions": _mean_std([float(r["per_type"][t]["blocked_mentions"]) for r in sl_runs]),
                "recall_pct": _mean_std([float(r["per_type"][t]["recall_pct"]) for r in sl_runs]),
                "recall_nonblocked_pct": _mean_std([float(r["per_type"][t]["recall_nonblocked_pct"]) for r in sl_runs]),
                "leak_rate_after_pct": _mean_std([float(r["per_type"][t]["leak_rate_after_pct"]) for r in sl_runs]),
            }

        sub_keys = sorted(sl_runs[0].get("subgroups", {}).keys())
        sub_agg: dict[str, Any] = {}
        for sk in sub_keys:
            nd = sl_runs[0]["subgroups"][sk]["docs"]
            sub_agg[sk] = {
                "docs": nd,
                "fully_clean_rate_pct": _mean_std([100.0 * r["subgroups"][sk].get("fully_clean", 0) / nd for r in sl_runs]),
                "clean_proxy_rate_pct": _mean_std([100.0 * r["subgroups"][sk].get("clean_proxy", 0) / nd for r in sl_runs]),
                "blocked": _mean_std([float(r["subgroups"][sk].get("blocked", 0)) for r in sl_runs]),
                "roundtrip_clean_rate_pct": _mean_std([100.0 * r["subgroups"][sk].get("roundtrip_clean", 0) / nd for r in sl_runs]),
                "leaks_after": _mean_std([float(r["subgroups"][sk].get("leaks_after", 0)) for r in sl_runs]),
            }

        out[sl] = {
            "n_docs": sl_runs[0]["n_docs"],
            "gold_mentions": sl_runs[0]["entities"]["gold"],
            "fully_clean_rate_pct": _mean_std([r["fully_clean_rate_pct"] for r in sl_runs]),
            "clean_proxy_rate_pct": _mean_std([r["clean_proxy_rate_pct"] for r in sl_runs]),
            "blocked": _mean_std([float(r["blocked"]) for r in sl_runs]),
            "blocked_rate_pct": _mean_std([r["blocked_rate_pct"] for r in sl_runs]),
            "roundtrip_clean_rate_pct": _mean_std([r["roundtrip_clean_rate_pct"] for r in sl_runs]),
            "roundtrip_clean_nonblocked_rate_pct": _mean_std([r["roundtrip_clean_nonblocked_rate_pct"] for r in sl_runs]),
            "docs_with_leak_before_guard": _mean_std([float(r["docs_with_leak_before_guard"]) for r in sl_runs]),
            "docs_with_leak_after_guard": _mean_std([float(r["docs_with_leak_after_guard"]) for r in sl_runs]),
            "entities": {
                "gold": sl_runs[0]["entities"]["gold"],
                "leaks_before_guard": _mean_std([float(r["entities"]["leaks_before_guard"]) for r in sl_runs]),
                "leaks_after_guard": _mean_std([float(r["entities"]["leaks_after_guard"]) for r in sl_runs]),
                "recall_pct": _mean_std([r["entities"]["recall_pct"] for r in sl_runs]),
                "recall_nonblocked_pct": _mean_std([r["entities"]["recall_nonblocked_pct"] for r in sl_runs]),
                "leak_rate_after_pct": _mean_std([r["entities"]["leak_rate_after_pct"] for r in sl_runs]),
            },
            "per_type": per_type_agg,
            "subgroups": sub_agg,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Score 3-seed external benchmark predictions.")
    parser.add_argument("--preds-dir", type=Path, required=True, help="Directory with final/ and base/ subdirs containing preds_seed*.jsonl")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--final-seeds", type=str, default="0,1,2")
    parser.add_argument("--base-seeds", type=str, default="0")
    args = parser.parse_args()

    final_seeds = [int(x.strip()) for x in args.final_seeds.split(",") if x.strip()]
    base_seeds = [int(x.strip()) for x in args.base_seeds.split(",") if x.strip()]
    gold_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for sl in SLICES:
        for row in load_jsonl(args.data_dir / f"{sl}.jsonl"):
            gold_by_key[(sl, str(row["id"]))] = row

    mapping_stats_path = args.data_dir / "mapping_stats.json"
    mapping_stats = json.loads(mapping_stats_path.read_text(encoding="utf-8")) if mapping_stats_path.is_file() else {}
    job_meta_path = args.preds_dir / "job_meta.json"
    job_meta = json.loads(job_meta_path.read_text(encoding="utf-8")) if job_meta_path.is_file() else {}

    models_out: dict[str, Any] = {}
    for model_key, label, model_seeds in (
        ("final", "Galerna Anon 1.0 8B (R5-s2)", final_seeds),
        ("base", "Ministral 3 8B (base)", base_seeds),
    ):
        mdir = args.preds_dir / model_key
        seed_runs: list[dict[str, Any]] = []
        for s in model_seeds:
            pfile = mdir / f"preds_seed{s}.jsonl"
            preds = load_jsonl(pfile)
            seed_runs.append(score_seed(preds, gold_by_key))
        models_out[model_key] = {
            "label": label,
            "seeds": model_seeds,
            "aggregate": aggregate_seeds(seed_runs),
            "per_seed": [{"seed": s, "by_slice": sr} for s, sr in zip(model_seeds, seed_runs)],
        }

    summary = {
        "eval_settings": {
            "final_seeds": final_seeds,
            "base_seeds": base_seeds,
            "temperature": 0.2,
            "max_new_tokens": job_meta.get("max_new_tokens", 3584),
            "batch_size": job_meta.get("batch_size", 16),
        },
        "job_meta": job_meta,
        "mapping_stats": mapping_stats,
        "models": models_out,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
