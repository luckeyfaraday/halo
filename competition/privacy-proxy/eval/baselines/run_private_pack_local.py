#!/usr/bin/env python3
"""Run one PII tool locally on the private human-written stress pack (30 texts) ONLY (low-RAM mode).

Per-item details are written ONLY under `~/halo-comp/data/robustness-private/`.
Aggregate totals are written to `~/halo-comp/data/robustness-private/private_pack_agg_<tool>.json`
and merged into `competition/privacy-proxy/results/robustness/baselines/tool_<tool>.json` if present.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.run import (
    AnonimizadorBaseline,
    GLiNERBaseline,
    OpenMedBaseline,
    PresidioBaseline,
    load_jsonl,
)

DATA_DIR = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data"))
sys.path.insert(0, str(DATA_DIR / "round4"))
from score_cliente_dificil import INSTITUTION, score_text as score_pack_text  # type: ignore

PRIVATE_PACK_GOLD_PATH = DATA_DIR / "round4" / "cliente-dificil.jsonl"
PRIVATE_OUT_DIR = DATA_DIR / "robustness-private"
RESULTS_DIR = _ROOT / "results" / "robustness" / "baselines"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one tool locally on the private human-written stress pack (30 texts)."
    )
    parser.add_argument("--tool", choices=("presidio", "gliner", "openmed", "anonimizador"), required=True)
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(4)

    t0 = time.perf_counter()
    if args.tool == "presidio":
        label, tool = "Microsoft Presidio (es_core_news_md + en_core_web_sm)", PresidioBaseline()
    elif args.tool == "gliner":
        label, tool = "GLiNER (urchade/gliner_multi_pii-v1)", GLiNERBaseline(device="cpu")
    elif args.tool == "openmed":
        label, tool = "OpenMed (privacy-filter-multilingual)", OpenMedBaseline(dtype="bfloat16", device="cpu")
    else:
        label, tool = "Anonimizador (GLiNER + rules, default_config.yaml)", AnonimizadorBaseline(device="cpu")

    print(f"[private-pack-local:{args.tool}] Loaded {label} in {time.perf_counter() - t0:.1f}s", file=sys.stderr, flush=True)

    rows = load_jsonl(PRIVATE_PACK_GOLD_PATH)
    texts = []
    t_run = time.perf_counter()
    for i, row in enumerate(rows, 1):
        with torch.no_grad():
            raw_out = tool(row)
        texts.append(score_pack_text(row, raw_out))
        if i % 5 == 0 or i == len(rows):
            gc.collect()
            print(f"  [private-pack:{args.tool}] {i}/{len(rows)} ({time.perf_counter() - t_run:.1f}s)", file=sys.stderr, flush=True)

    elapsed_s = round(time.perf_counter() - t_run, 2)
    totals = {
        "elapsed_s": elapsed_s,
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

    PRIVATE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    (PRIVATE_OUT_DIR / f"private_pack_detail_{args.tool}.json").write_text(
        json.dumps({"tool": args.tool, "label": label, "totals": totals, "texts": texts}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (PRIVATE_OUT_DIR / f"private_pack_agg_{args.tool}.json").write_text(
        json.dumps(totals, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    tool_json = RESULTS_DIR / f"tool_{args.tool}.json"
    if tool_json.is_file():
        data = json.loads(tool_json.read_text(encoding="utf-8"))
        data["private_pack_30_aggregate"] = totals
        tool_json.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[DONE private-pack:{args.tool}]", json.dumps(totals), file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
