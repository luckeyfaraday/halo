#!/usr/bin/env python3
"""Replay saved cross-generator model outputs through the current proxy & scorer.

Downloads any missing `preds_<model>_seed<gs>.jsonl` from the private HF staging
repo (`galerna-admin/halo-privacy-proxy-stage2-work`, `runs/cross-gen-eval/`),
re-runs `eval.round2_review.score_cases` (which applies the current
`prepare_proxy_output` and `guard_outbound` defaults: `enable_name_variants=True`,
`enable_anti_merge=True`, `enable_gliner_guard=False`), and writes the updated
3-seed aggregate JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_PROXY_ROOT = Path(__file__).resolve().parents[2]
if str(_PROXY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROXY_ROOT))

from eval.cross_gen.run_cross_gen_eval import (  # noqa: E402
    DEFAULT_OUTPUT_PREFIX,
    DEFAULT_STAGING_REPO,
    MODELS,
    SLICES,
    _aggregate_seeds,
    _load_env_file,
    _summarize_cases,
)
from eval.round2_review import load_gold, score_cases  # noqa: E402
from eval.run import load_jsonl  # noqa: E402


def _ensure_preds(pred_dir: Path, staging_repo: str, output_prefix: str, seeds: list[int], token: str | None) -> None:
    from huggingface_hub import hf_hub_download

    pred_dir.mkdir(parents=True, exist_ok=True)
    for short_name, _ in MODELS:
        for gs in seeds:
            fname = f"preds_{short_name}_seed{gs}.jsonl"
            dst = pred_dir / fname
            if dst.is_file() and dst.stat().st_size > 0:
                continue
            print(f"[replay] Downloading {fname} from {staging_repo}/{output_prefix}...", flush=True)
            dl = hf_hub_download(
                repo_id=staging_repo,
                repo_type="dataset",
                filename=f"{output_prefix}/{fname}",
                token=token,
            )
            shutil.copy2(dl, dst)


def _diagnose_seed0(scored: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    diag: dict[str, Any] = {}
    for sl in SLICES:
        items = [v for (s, _), v in scored.items() if s == sl]
        no_leak = [
            c for c in items
            if not (c["visible_leaked_mentions"] or c["leaked_structured_ids"]) and not c["guard"]["blocked"]
        ]
        no_leak_not_clean = [c for c in no_leak if not c["clean_proxy"]]
        reasons = Counter()
        for c in no_leak_not_clean:
            if c["spurious_placeholder_count"] > 0:
                reasons["spurious_placeholder"] += 1
            if c["type_mismatch_count"] > 0:
                reasons["type_mismatch"] += 1
            if c["coref_collisions"] > 0:
                reasons["coref_collision"] += 1
            if not c["roundtrip_clean"]:
                reasons["not_roundtrip_clean"] += 1
            if c.get("preservation_score", 1.0) < 0.98:
                reasons["preservation<0.98"] += 1
            if c.get("leaked_mentions"):
                reasons["hidden_leaked_mentions"] += 1
        diag[sl] = {
            "clean": sum(1 for c in items if c["clean_proxy"]),
            "blocked": sum(1 for c in items if c["guard"]["blocked"]),
            "leaks_after": sum(1 for c in items if c["visible_leaked_mentions"] or c["leaked_structured_ids"]),
            "no_leak_but_not_clean": len(no_leak_not_clean),
            "non_leak_failure_causes": dict(reasons),
        }
    return diag


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds-dir", type=Path, default=(Path.home() / "halo-comp/data/cross-gen/preds"))
    parser.add_argument("--staging-repo", type=str, default=DEFAULT_STAGING_REPO)
    parser.add_argument("--output-prefix", type=str, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--gen-seeds", type=str, default="0,1,2")
    parser.add_argument("--keys-env", type=Path, default=(Path.home() / "halo-comp/agent-home/keys.env"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("competition/privacy-proxy/results/robustness/cross-generator/cross_gen_results_post_proxy.json"),
    )
    args = parser.parse_args(argv)

    t0 = time.time()
    _load_env_file(args.keys_env)
    seeds = [int(x.strip()) for x in args.gen_seeds.split(",") if x.strip()]
    _ensure_preds(args.preds_dir, args.staging_repo, args.output_prefix, seeds, os.environ.get("HF_TOKEN"))

    gold_paths = [
        (Path.home() / "halo-comp/data/round5/messy-dev.jsonl"),
        (Path.home() / "halo-comp/data/cross-gen/messy-gemini.jsonl"),
        (Path.home() / "halo-comp/data/cross-gen/messy-mistral.jsonl"),
    ]
    gold = load_gold(gold_paths)

    results: dict[str, Any] = {
        "proxy_settings": {
            "enable_name_variants": True,
            "enable_anti_merge": True,
            "enable_gliner_guard": False,
        },
        "slices": list(SLICES),
        "gen_seeds": seeds,
        "temperature": 0.2,
        "models": {},
    }

    for short_name, model_id in MODELS:
        per_seed: list[dict[str, Any]] = []
        seed0_diag: dict[str, Any] | None = None
        for gs in seeds:
            recs = load_jsonl(args.preds_dir / f"preds_{short_name}_seed{gs}.jsonl")
            scored = score_cases(recs, gold)
            summary = _summarize_cases(scored, SLICES)
            summary["gen_seed"] = gs
            per_seed.append(summary)
            if gs == seeds[0]:
                seed0_diag = _diagnose_seed0(scored)
        results["models"][short_name] = {
            "model_id": model_id,
            "aggregate": _aggregate_seeds(per_seed, SLICES),
            "per_seed": per_seed,
            "seed0_diagnostics": seed0_diag,
        }

    results["replay_elapsed_s"] = round(time.time() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[replay] Completed in {results['replay_elapsed_s']}s -> {args.out}")
    for m in ("r5_s2", "base"):
        print(f"\n=== {m} ({results['models'][m]['model_id']}) ===")
        for sl in SLICES:
            a = results["models"][m]["aggregate"]["by_slice"][sl]
            print(
                f"  {sl:14s}: clean={a['clean_proxy']['mean']:5.2f}/120 ({a['clean_proxy_rate_pct']['mean']:5.2f}% ± {a['clean_proxy_rate_pct']['std']:4.2f}%) "
                f"| leaks_after={a['leaks_after_guard']['mean']:5.2f} (before={a['leaks_before_guard']['mean']:5.2f}) "
                f"| blocked={a['blocked']['mean']:4.2f} "
                f"| coref_recall={a['coref_recall_pct']['mean']:5.2f}% ± {a['coref_recall_pct']['std']:4.2f}% "
                f"| coref_coll={a['coref_collisions']['mean']:5.2f} "
                f"| rt_clean={a['roundtrip_clean_rate_pct']['mean']:5.2f}% "
                f"| rw={a['mean_reward']['mean']:.4f}"
            )
        if m == "r5_s2":
            print("  seed0 diag:", json.dumps(results["models"][m]["seed0_diagnostics"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
