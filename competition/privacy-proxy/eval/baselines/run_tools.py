#!/usr/bin/env python3
"""Run all 4 real PII tool baselines through our exact proxy pipeline and scorer.

Tools:
  - presidio: Microsoft Presidio (`es_core_news_md` + `en_core_web_sm`)
  - gliner: Standalone GLiNER (`urchade/gliner_multi_pii-v1`)
  - openmed: Standalone OpenMed (`OpenMed/privacy-filter-multilingual`, o_bias=0.0)
  - anonimizador: Our real Anonimizador (`privacy-filter` GLiNER + Spanish rules + default_config.yaml)

Datasets:
  - All 1,420 eval docs (7 slices from cached `galerna/galerna-anon-eval`)
  - `messy-dev` (120 docs)
  - The private human-written stress pack (`~/halo-comp/data/round4/cliente-dificil.jsonl`, 30 texts)
    -> per-item details written ONLY to `~/halo-comp/data/robustness-private/`
    -> aggregate counts only written to `competition/privacy-proxy/results/robustness/baselines/`
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Allow loading extracted spaCy models from /tmp/spacy_models if present
if Path("/tmp/spacy_models").is_dir() and "/tmp/spacy_models" not in sys.path:
    sys.path.insert(0, "/tmp/spacy_models")

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.baselines.linking_analysis import analyze_linking
from eval.round2_review import ROUND5_SLICES, load_gold, score_cases
from eval.run import (
    AnonimizadorBaseline,
    GLiNERBaseline,
    OpenMedBaseline,
    PresidioBaseline,
    load_jsonl,
)
from eval.run_multiseed import _summarize_scored

# Reuse exact private human-written stress pack scorer
DATA_DIR = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data"))
sys.path.insert(0, str(DATA_DIR / "round4"))
from score_cliente_dificil import INSTITUTION, score_text as score_pack_text  # type: ignore

DEFAULT_OUT_DIR = _ROOT / "results" / "robustness" / "baselines"
PRIVATE_OUT_DIR = DATA_DIR / "robustness-private"
PRIVATE_PACK_GOLD_PATH = DATA_DIR / "round4" / "cliente-dificil.jsonl"


def _cached_eval_dir() -> Path:
    base = Path.home() / ".cache/huggingface/hub/datasets--galerna--galerna-anon-eval/snapshots"
    snaps = sorted(p for p in base.iterdir() if p.is_dir())
    if not snaps:
        raise FileNotFoundError(f"No cached galerna-anon-eval snapshot in {base}")
    return snaps[-1]


def _build_tool(name: str) -> tuple[str, Any]:
    if name == "presidio":
        return "Microsoft Presidio (es_core_news_md + en_core_web_sm)", PresidioBaseline()
    if name == "gliner":
        return "GLiNER (urchade/gliner_multi_pii-v1)", GLiNERBaseline()
    if name == "openmed":
        return "OpenMed (privacy-filter-multilingual)", OpenMedBaseline()
    if name == "anonimizador":
        return "Anonimizador (GLiNER + rules, default_config.yaml)", AnonimizadorBaseline()
    raise ValueError(f"Unknown tool: {name}")


def _run_tool_on_rows(tool: Any, rows: list[dict[str, Any]], slice_name: str) -> tuple[list[dict[str, Any]], float]:
    recs: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i, row in enumerate(rows, 1):
        raw_out = tool(row)
        recs.append({
            "id": str(row["id"]),
            "slice": slice_name,
            "raw_output": raw_out,
            "model_output": raw_out,
        })
        if i % 200 == 0 or i == len(rows):
            elapsed = time.perf_counter() - t0
            print(
                f"  [{slice_name}] {i}/{len(rows)} ({elapsed:.1f}s, {elapsed * 1000 / i:.1f}ms/doc)",
                file=sys.stderr,
                flush=True,
            )
    return recs, round(time.perf_counter() - t0, 2)


def _score_private_pack(tool: Any, pack_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    texts: list[dict[str, Any]] = []
    for row in pack_rows:
        raw_out = tool(row)
        texts.append(score_pack_text(row, raw_out))
    totals = {
        "n": len(texts),
        "blocked": sum(t["blocked"] for t in texts),
        "texts_with_covered_leak": sum(bool(t["leaks_covered"]) for t in texts),
        "covered_leaks": sum(len(t["leaks_covered"]) for t in texts),
        "covered_leaks_institutional_org": sum(
            1 for t in texts for leak in t["leaks_covered"] if leak.startswith("ORG:") and INSTITUTION.search(leak)
        ),
        "texts_with_uncovered_leak": sum(bool(t["leaks_uncovered"]) for t in texts),
        "uncovered_leaks": sum(len(t["leaks_uncovered"]) for t in texts),
        "exact_roundtrip": sum(t["exact_roundtrip"] for t in texts),
        "roundtrip_clean": sum(t["roundtrip_clean"] for t in texts),
        "over_masked_items": sum(len(t["over_masked"]) for t in texts),
        "no_tocar_items_sent": sum(t.get("no_tocar_total", 0) for t in texts),
        "multi_form_entities": sum(len(t["entities"]) for t in texts),
        "split_entities": sum(len(t["split_entities"]) for t in texts),
        "merged_entities": sum(len(t["merged_entities"]) for t in texts),
    }
    return totals, texts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run real PII tool baselines in our exact proxy pipeline.")
    parser.add_argument(
        "--tools",
        type=str,
        default="presidio,gliner,openmed,anonimizador",
        help="Comma-separated tools to run",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional per-slice item limit for smoke tests")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    eval_dir = _cached_eval_dir()
    eval_slices = list(ROUND5_SLICES)
    all_slices = eval_slices + ["messy-dev"]

    slices_data: dict[str, list[dict[str, Any]]] = {}
    gold_paths: list[Path] = []
    for sl in all_slices:
        p = eval_dir / f"{sl}.jsonl"
        rows = load_jsonl(p)
        if args.limit is not None:
            rows = rows[: args.limit]
        slices_data[sl] = rows
        gold_paths.append(p)
    gold = load_gold(gold_paths)

    pack_rows = load_jsonl(PRIVATE_PACK_GOLD_PATH)
    if args.limit is not None:
        pack_rows = pack_rows[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    PRIVATE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    tool_names = [t.strip() for t in args.tools.split(",") if t.strip()]
    for tname in tool_names:
        print(f"\n=== Running tool: {tname} ===", file=sys.stderr, flush=True)
        t_load = time.perf_counter()
        label, tool = _build_tool(tname)
        load_s = round(time.perf_counter() - t_load, 2)
        print(f"Loaded {label} in {load_s}s", file=sys.stderr, flush=True)

        eval_recs: list[dict[str, Any]] = []
        eval_time_s = 0.0
        for sl in eval_slices:
            recs, dt = _run_tool_on_rows(tool, slices_data[sl], sl)
            eval_recs.extend(recs)
            eval_time_s += dt

        messy_recs, messy_time_s = _run_tool_on_rows(tool, slices_data["messy-dev"], "messy-dev")

        # Score with exact same scorer as final_multiseed (`score_cases`)
        scored_eval = score_cases(eval_recs, gold)
        summary_eval = _summarize_scored(scored_eval, eval_slices)

        scored_messy = score_cases(messy_recs, gold)
        summary_messy = _summarize_scored(scored_messy, ["messy-dev"])

        # Linking analysis: raw (tool span-dedup alone) AND through our full pipeline
        linking_eval_raw = analyze_linking(eval_recs, gold, apply_proxy=False)
        linking_eval_pipe = analyze_linking(eval_recs, gold, apply_proxy=True, scored_cases=scored_eval)
        linking_messy_raw = analyze_linking(messy_recs, gold, apply_proxy=False)
        linking_messy_pipe = analyze_linking(messy_recs, gold, apply_proxy=True, scored_cases=scored_messy)

        # Private human-written stress pack (aggregate only in repo; per-item detail ONLY in PRIVATE_OUT_DIR)
        t_p0 = time.perf_counter()
        pack_totals, pack_detail = _score_private_pack(tool, pack_rows)
        pack_time_s = round(time.perf_counter() - t_p0, 2)

        private_pack_path = PRIVATE_OUT_DIR / f"private_pack_detail_{tname}.json"
        private_pack_path.write_text(
            json.dumps({"tool": tname, "label": label, "totals": pack_totals, "texts": pack_detail}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        result = {
            "tool": tname,
            "label": label,
            "load_s": load_s,
            "eval_1420": {
                "elapsed_s": round(eval_time_s, 2),
                **summary_eval,
                "linking_raw": linking_eval_raw,
                "linking_pipeline": linking_eval_pipe,
            },
            "messy_dev": {
                "elapsed_s": round(messy_time_s, 2),
                **summary_messy["by_slice"]["messy-dev"],
                "linking_raw": linking_messy_raw,
                "linking_pipeline": linking_messy_pipe,
            },
            "private_pack_30_aggregate": {
                "elapsed_s": pack_time_s,
                **pack_totals,
            },
        }
        out_path = args.out_dir / f"tool_{tname}.json"
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[DONE {tname}] eval clean={summary_eval['overall']['clean_proxy_rate']}% "
            f"rt={summary_eval['overall']['roundtrip_clean_rate']}% "
            f"leaks={summary_eval['overall']['leaks_before_guard']}/{summary_eval['overall']['leaks_after_guard']} "
            f"blocked={summary_eval['overall']['blocked']} | "
            f"messy-dev clean={summary_messy['by_slice']['messy-dev']['clean_proxy_rate']}% | "
            f"private-pack covered_leaks={pack_totals['covered_leaks']} split={pack_totals['split_entities']}/{pack_totals['multi_form_entities']}",
            file=sys.stderr,
            flush=True,
        )
        # Free model memory before loading next tool
        del tool
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
