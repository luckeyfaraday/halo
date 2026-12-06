#!/usr/bin/env python3
"""Replay saved predictions for Base 0-shot (3 seeds), Base 5-shot (1 seed),
and Galerna Anon 1.0 8B (R5-s2, 3 seeds + messy-dev + private 30-text pack)
through the current shipped proxy (`enable_name_variants=True`, `enable_anti_merge=True`).

Pure Python replay (zero model loading, ~100 MB RAM).
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.baselines.linking_analysis import analyze_linking
from eval.round2_review import ROUND5_SLICES, load_gold, score_cases
from eval.run import load_jsonl
from eval.run_multiseed import _summarize_scored

sys.path.insert(0, str(Path.home() / "halo-comp/data/round4"))
from score_cliente_dificil import INSTITUTION, score_text as score_pack_text  # type: ignore

STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
RESULTS_DIR = _ROOT / "results" / "robustness" / "baselines"
PRIVATE_DIR = (Path.home() / "halo-comp/data/robustness-private")
R5_S2_DIR = (Path.home() / "halo-comp/data/round5/s2-dl/runs/stage2-r5-s2-eval/eval")
PRIVATE_PACK_GOLD_PATH = (Path.home() / "halo-comp/data/round4/cliente-dificil.jsonl")


def _cached_eval_dir() -> Path:
    base = Path.home() / ".cache/huggingface/hub/datasets--galerna--galerna-anon-eval/snapshots"
    return sorted(p for p in base.iterdir() if p.is_dir())[-1]


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 2),
        "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
    }


def _aggregate_seeds(per_seed: list[dict[str, Any]], slices: list[str]) -> dict[str, Any]:
    return {
        "clean_proxy_rate_pct": _mean_std([s["overall"]["clean_proxy_rate"] for s in per_seed]),
        "roundtrip_clean_rate_pct": _mean_std([s["overall"]["roundtrip_clean_rate"] for s in per_seed]),
        "leaks_after_guard": _mean_std([float(s["overall"]["leaks_after_guard"]) for s in per_seed]),
        "leaks_before_guard": _mean_std([float(s["overall"]["leaks_before_guard"]) for s in per_seed]),
        "blocked": _mean_std([float(s["overall"]["blocked"]) for s in per_seed]),
        "mean_reward": {
            "mean": round(statistics.mean(s["overall"]["mean_reward"] for s in per_seed), 4),
            "std": round(statistics.stdev(s["overall"]["mean_reward"] for s in per_seed), 4) if len(per_seed) > 1 else 0.0,
        },
        "by_slice_mean_clean_pct": {
            sl: _mean_std([s["by_slice"][sl]["clean_proxy_rate"] for s in per_seed])
            for sl in slices
        },
    }


def _replay_hf_seeds(
    prefix: str,
    seeds: list[int],
    gold: dict[tuple[str, str], dict[str, Any]],
    eval_slices: list[str],
    token: str,
    include_messy: bool = False,
) -> dict[str, Any]:
    per_seed_eval: list[dict[str, Any]] = []
    per_seed_messy: list[dict[str, Any]] = []
    linking_eval: dict[str, Any] | None = None
    linking_messy: dict[str, Any] | None = None

    for gs in seeds:
        p = hf_hub_download(
            repo_id=STAGING_REPO,
            filename=f"{prefix}/preds_seed{gs}.jsonl",
            repo_type="dataset",
            token=token,
        )
        recs = load_jsonl(Path(p))
        eval_recs = [r for r in recs if r["slice"] in eval_slices]
        scored_eval = score_cases(eval_recs, gold)
        sum_eval = _summarize_scored(scored_eval, eval_slices)
        sum_eval["gen_seed"] = gs
        per_seed_eval.append(sum_eval)
        if gs == seeds[0]:
            linking_eval = analyze_linking(eval_recs, gold, apply_proxy=True, scored_cases=scored_eval)

        if include_messy:
            messy_recs = [r for r in recs if r["slice"] == "messy-dev"]
            if messy_recs:
                scored_m = score_cases(messy_recs, gold)
                sum_m = _summarize_scored(scored_m, ["messy-dev"])
                sum_m["gen_seed"] = gs
                per_seed_messy.append(sum_m)
                if gs == seeds[0]:
                    linking_messy = analyze_linking(messy_recs, gold, apply_proxy=True, scored_cases=scored_m)

    agg = _aggregate_seeds(per_seed_eval, eval_slices)
    out: dict[str, Any] = {
        "n_per_seed": per_seed_eval[0]["overall"]["n"],
        "gen_seeds": seeds,
        "aggregate": {k: v for k, v in agg.items() if k != "by_slice_mean_clean_pct"},
        "by_slice_mean_clean_pct": agg["by_slice_mean_clean_pct"],
        "per_seed": per_seed_eval,
        "linking_eval_pipeline": linking_eval,
    }
    if per_seed_messy:
        magg = _aggregate_seeds(per_seed_messy, ["messy-dev"])
        out["messy_dev"] = {
            "n_per_seed": per_seed_messy[0]["overall"]["n"],
            "aggregate": {k: v for k, v in magg.items() if k != "by_slice_mean_clean_pct"},
            "per_seed": per_seed_messy,
            "linking_pipeline": linking_messy,
        }
    return out


def _score_pack_saved(preds_path: Path, pack_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    preds = {str(r["id"]): r for r in load_jsonl(preds_path)}
    texts: list[dict[str, Any]] = []
    for row in pack_rows:
        texts.append(score_pack_text(row, preds[str(row["id"])]["model_output"]))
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


def main() -> int:
    token = os.environ["HF_TOKEN"]
    t0 = time.time()
    eval_dir = _cached_eval_dir()
    eval_slices = list(ROUND5_SLICES)
    all_slices = eval_slices + ["messy-dev"]
    gold = load_gold([eval_dir / f"{sl}.jsonl" for sl in all_slices])
    pack_rows = load_jsonl(PRIVATE_PACK_GOLD_PATH)

    print("[replay] Replaying Base 0-shot (3 seeds)...", file=sys.stderr, flush=True)
    base_0 = _replay_hf_seeds("runs/final-multiseed-eval/base", [0, 1, 2], gold, eval_slices, token)

    print("[replay] Replaying Base 5-shot (1 seed, 1,420 + messy-dev)...", file=sys.stderr, flush=True)
    base_5 = _replay_hf_seeds("runs/robustness-fewshot-base", [0], gold, eval_slices, token, include_messy=True)

    print("[replay] Replaying Galerna Anon 1.0 8B (R5-s2, 3 seeds)...", file=sys.stderr, flush=True)
    galerna = _replay_hf_seeds("runs/final-multiseed-eval/final", [0, 1, 2], gold, eval_slices, token)

    # Replay R5-s2 saved messy-dev predictions
    print("[replay] Replaying Galerna Anon 1.0 8B on messy-dev (120)...", file=sys.stderr, flush=True)
    r5_messy_recs = load_jsonl(R5_S2_DIR / "stage2_r5_messy-dev_preds.jsonl")
    r5_messy_scored = score_cases(r5_messy_recs, gold)
    r5_messy_sum = _summarize_scored(r5_messy_scored, ["messy-dev"])
    galerna["messy_dev"] = {
        "n_per_seed": r5_messy_sum["by_slice"]["messy-dev"]["n"],
        "overall": r5_messy_sum["by_slice"]["messy-dev"],
        "linking_pipeline": analyze_linking(r5_messy_recs, gold, apply_proxy=True, scored_cases=r5_messy_scored),
    }

    # Replay R5-s2 saved private 30-text pack predictions
    print("[replay] Replaying Galerna Anon 1.0 8B on private 30-text pack...", file=sys.stderr, flush=True)
    pack_totals, pack_detail = _score_pack_saved(R5_S2_DIR / "stage2_r5_cliente-dificil_preds.jsonl", pack_rows)
    galerna["private_pack_30_aggregate"] = pack_totals
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    (PRIVATE_DIR / "private_pack_detail_galerna_anon.json").write_text(
        json.dumps({"system": "Galerna Anon 1.0 8B (R5-s2)", "totals": pack_totals, "texts": pack_detail}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "proxy_defaults": {"enable_name_variants": True, "enable_anti_merge": True},
        "base_0shot": base_0,
        "base_5shot": base_5,
        "galerna_anon": galerna,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "replayed_models.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for name, block in (("base_0shot", base_0), ("base_5shot", base_5), ("galerna_anon", galerna)):
        print(f"[{name}] eval:", json.dumps(block["aggregate"]), file=sys.stderr, flush=True)
    print("[galerna_anon] messy_dev:", json.dumps(galerna["messy_dev"]["overall"]), file=sys.stderr, flush=True)
    print("[galerna_anon] private_pack_30:", json.dumps(pack_totals), file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
