#!/usr/bin/env python3
"""Cross-generator multi-seed evaluation launcher and in-container runner.

Evaluates both `galerna/galerna-anon-1.0-8b` (R5-s2 merged BF16) and
`mistralai/Ministral-3-8B-Instruct-2512-BF16` (base) on three 120-doc messy
evaluation sets (`messy-dev` from gpt-6.1-terra, `messy-gemini` from
google/gemini-3.8-flash, and `messy-mistral` from mistral-large-2512) in a
single HF Job (`rtx-pro-6000`), using the exact final-eval settings:
3 seeds (0,1,2), temperature=0.2, batch_size=32, max_new_tokens=2048.

Usage (local launcher):
    python3 competition/privacy-proxy/eval/cross_gen/run_cross_gen_eval.py --launch

Usage (in-container):
    python3 run_cross_gen_eval.py --in-container --bundle-dir /tmp/cross_gen_bundle
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_PROXY_ROOT = Path(__file__).resolve().parents[2]
if str(_PROXY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROXY_ROOT))

SLICES = ("messy-dev", "messy-gemini", "messy-mistral")
MODELS = (
    ("r5_s2", "galerna/galerna-anon-1.0-8b"),
    ("base", "mistralai/Ministral-3-8B-Instruct-2512-BF16"),
)
DEFAULT_STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
DEFAULT_BUNDLE_PREFIX = "cross-gen-bundle"
DEFAULT_OUTPUT_PREFIX = "runs/cross-gen-eval"
DEFAULT_NAMESPACE = "galerna-admin"
DEFAULT_FLAVOR = "rtx-pro-6000"
DEFAULT_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
DEFAULT_HOURLY_RATE_USD = 2.75


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _summarize_cases(cases: dict[tuple[str, str], dict[str, Any]], slices: tuple[str, ...]) -> dict[str, Any]:
    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"n": 0}
        leaks_before = sum(1 for c in items if c["model_visible_leaked_mentions"] or c["model_leaked_structured_ids"])
        leaks_after = sum(1 for c in items if c["visible_leaked_mentions"] or c["leaked_structured_ids"])
        unsourced = sum(1 for c in items if c["unsourced_values"])
        blocked = sum(1 for c in items if c["guard"]["blocked"])
        clean = sum(1 for c in items if c["clean_proxy"])
        restored = sum(1 for c in items if c["roundtrip_clean"])
        collisions = sum(int(c["coref_collisions"]) for c in items)
        type_mm = sum(int(c["type_mismatch_count"]) for c in items)
        mean_coref_r = statistics.mean(float(c["coref_recall"]) for c in items)
        mean_rw = statistics.mean(float(c["total_reward"]) for c in items)
        return {
            "n": n,
            "clean_proxy": clean,
            "clean_proxy_rate": round(100.0 * clean / n, 2),
            "roundtrip_clean": restored,
            "roundtrip_clean_rate": round(100.0 * restored / n, 2),
            "leaks_before_guard": leaks_before,
            "leaks_after_guard": leaks_after,
            "blocked": blocked,
            "coref_recall": round(mean_coref_r, 4),
            "coref_recall_pct": round(100.0 * mean_coref_r, 2),
            "coref_collisions": collisions,
            "type_mismatches": type_mm,
            "unsourced_vault": unsourced,
            "mean_reward": round(mean_rw, 4),
        }

    return {
        "overall": _agg(list(cases.values())),
        "by_slice": {s: _agg([v for (sl, _), v in cases.items() if sl == s]) for s in slices},
    }


def _mean_std(vals: list[float], digits: int = 2) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), digits),
        "std": round(statistics.stdev(vals), digits) if len(vals) > 1 else 0.0,
    }


def _aggregate_seeds(per_seed: list[dict[str, Any]], slices: tuple[str, ...]) -> dict[str, Any]:
    def _agg_group(group_dicts: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": group_dicts[0]["n"],
            "clean_proxy": _mean_std([float(d["clean_proxy"]) for d in group_dicts], 2),
            "clean_proxy_rate_pct": _mean_std([float(d["clean_proxy_rate"]) for d in group_dicts], 2),
            "roundtrip_clean_rate_pct": _mean_std([float(d["roundtrip_clean_rate"]) for d in group_dicts], 2),
            "leaks_before_guard": _mean_std([float(d["leaks_before_guard"]) for d in group_dicts], 2),
            "leaks_after_guard": _mean_std([float(d["leaks_after_guard"]) for d in group_dicts], 2),
            "blocked": _mean_std([float(d["blocked"]) for d in group_dicts], 2),
            "coref_recall_pct": _mean_std([float(d["coref_recall_pct"]) for d in group_dicts], 2),
            "coref_collisions": _mean_std([float(d["coref_collisions"]) for d in group_dicts], 2),
            "mean_reward": _mean_std([float(d["mean_reward"]) for d in group_dicts], 4),
        }

    return {
        "overall": _agg_group([s["overall"] for s in per_seed]),
        "by_slice": {sl: _agg_group([s["by_slice"][sl] for s in per_seed]) for sl in slices},
    }


def _run_in_container(args: argparse.Namespace) -> int:
    import torch
    from huggingface_hub import HfApi

    from eval.round2_review import load_gold, score_cases
    from eval.run import TransformersPredictor, evaluate, load_jsonl

    t0 = time.time()
    bundle_dir = Path(args.bundle_dir)
    data_dir = bundle_dir / "data"
    out_dir = Path("/tmp/cross_gen_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_seeds = [int(x.strip()) for x in args.gen_seeds.split(",") if x.strip()]
    slices_data: dict[str, list[dict[str, Any]]] = {}
    gold_paths: list[Path] = []
    for sl in SLICES:
        p = data_dir / f"{sl}.jsonl"
        if not p.is_file():
            raise FileNotFoundError(f"Missing slice file {p}")
        slices_data[sl] = load_jsonl(p)
        gold_paths.append(p)
    gold = load_gold(gold_paths)
    print(f"[cross-gen] Loaded {sum(len(v) for v in slices_data.values())} docs across {SLICES}", flush=True)

    results: dict[str, Any] = {
        "slices": list(SLICES),
        "gen_seeds": gen_seeds,
        "temperature": args.temperature,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "models": {},
    }

    for short_name, model_id in MODELS:
        tm0 = time.time()
        print(f"[cross-gen] Evaluating {short_name} ({model_id})...", flush=True)
        predictor = TransformersPredictor(
            model_id,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            gen_seed=gen_seeds[0],
        )
        per_seed: list[dict[str, Any]] = []
        for gs in gen_seeds:
            ts0 = time.time()
            predictor.set_seed(gs)
            _, recs = evaluate(
                predictor=predictor,
                slices_data=slices_data,
                batch_size=args.batch_size,
            )
            pred_path = out_dir / f"preds_{short_name}_seed{gs}.jsonl"
            with pred_path.open("w", encoding="utf-8") as fh:
                for rec in recs:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            scored = score_cases(recs, gold)
            summary = _summarize_cases(scored, SLICES)
            summary["gen_seed"] = gs
            summary["elapsed_s"] = round(time.time() - ts0, 1)
            per_seed.append(summary)
            print(
                f"[cross-gen]   {short_name} seed={gs} done in {summary['elapsed_s']}s: "
                + ", ".join(
                    f"{sl}={summary['by_slice'][sl]['clean_proxy']}/{summary['by_slice'][sl]['n']} "
                    f"(leaks={summary['by_slice'][sl]['leaks_after_guard']}, "
                    f"blk={summary['by_slice'][sl]['blocked']}, "
                    f"coref={summary['by_slice'][sl]['coref_recall_pct']}%)"
                    for sl in SLICES
                ),
                flush=True,
            )

        results["models"][short_name] = {
            "model_id": model_id,
            "elapsed_s": round(time.time() - tm0, 1),
            "aggregate": _aggregate_seeds(per_seed, SLICES),
            "per_seed": per_seed,
        }

        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results["total_elapsed_s"] = round(time.time() - t0, 1)
    summary_path = out_dir / "cross_gen_results.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    api = HfApi()
    print(f"[cross-gen] Uploading results to {args.staging_repo}/{args.output_prefix}...", flush=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=args.staging_repo,
        repo_type="dataset",
        path_in_repo=args.output_prefix,
        commit_message="Upload cross-generator 3-seed eval results",
    )
    print(f"[cross-gen] DONE in {results['total_elapsed_s']}s.", flush=True)
    return 0


def _launch_hf_job(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi
    from hf_jobs_stage2 import _assert_private_staging_repo, submit_hf_job

    _load_env_file(args.keys_env)
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN not set")

    api = HfApi(token=hf_token)
    _assert_private_staging_repo(api, args.staging_repo)

    # Verify all 3 data files exist
    data_dir = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data"))
    data_files = {
        "messy-dev": data_dir / "round5" / "messy-dev.jsonl",
        "messy-gemini": data_dir / "cross-gen" / "messy-gemini.jsonl",
        "messy-mistral": data_dir / "cross-gen" / "messy-mistral.jsonl",
    }
    for sl, p in data_files.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing dataset {p}")

    # Stage minimal bundle into staging repo
    with tempfile.TemporaryDirectory(prefix="cross_gen_stage_") as tmp:
        stage_dir = Path(tmp)
        for pkg in ("proxy", "reward", "eval", "datagen"):
            shutil.copytree(
                _PROXY_ROOT / pkg,
                stage_dir / pkg,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )
        shutil.copy2(_PROXY_ROOT / "hf_jobs_stage2.py", stage_dir / "hf_jobs_stage2.py")
        data_dst = stage_dir / "data"
        data_dst.mkdir(parents=True, exist_ok=True)
        for sl, src in data_files.items():
            shutil.copy2(src, data_dst / f"{sl}.jsonl")

        print(f"[launch] Uploading bundle to {args.staging_repo}/{args.bundle_prefix}...", flush=True)
        commit_info = api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.staging_repo,
            repo_type="dataset",
            path_in_repo=args.bundle_prefix,
            commit_message="Stage cross-generator eval bundle",
        )
        revision = commit_info.oid
        print(f"[launch] Staged revision: {revision}", flush=True)

    bootstrap = (
        "set -euo pipefail; "
        f"python3 -c 'from huggingface_hub import snapshot_download; "
        f"snapshot_download(\"{args.staging_repo}\", repo_type=\"dataset\", "
        f"allow_patterns=[\"{args.bundle_prefix}/**\"], local_dir=\"/tmp/cg_dl\", revision=\"{revision}\")'; "
        f"PYTHONPATH=/workspace:/tmp/cg_dl/{args.bundle_prefix} python3 -u "
        f"/tmp/cg_dl/{args.bundle_prefix}/eval/cross_gen/run_cross_gen_eval.py "
        f"--in-container --bundle-dir /tmp/cg_dl/{args.bundle_prefix} "
        f"--staging-repo {args.staging_repo} --output-prefix {args.output_prefix} "
        f"--gen-seeds {args.gen_seeds} --temperature {args.temperature} "
        f"--batch-size {args.batch_size} --max-new-tokens {args.max_new_tokens}"
    )

    spec = {
        "namespace": DEFAULT_NAMESPACE,
        "staging_repo": args.staging_repo,
        "image": DEFAULT_IMAGE,
        "flavor": DEFAULT_FLAVOR,
        "timeout_seconds": args.timeout_seconds,
        "budget": {
            "hourly_rate_usd": DEFAULT_HOURLY_RATE_USD,
            "max_timeout_cost_usd": round(args.timeout_seconds / 3600.0 * DEFAULT_HOURLY_RATE_USD, 4),
        },
        "stage": "cross-gen-eval",
        "run_id": "cross-gen-eval",
        "labels": {"stage": "cross-gen-eval", "project": "galerna-anon-robustness"},
        "command": ["bash", "-lc", bootstrap],
        "env": {
            "HALO_IN_CONTAINER": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HF_HOME": "/tmp/hf_cache",
            "HF_DATASETS_CACHE": "/tmp/hf_cache/datasets",
            "TMPDIR": "/tmp/work_tmp",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        },
    }

    job_meta = submit_hf_job(spec, token=hf_token)
    job_meta["staging_revision"] = revision
    args.job_record.parent.mkdir(parents=True, exist_ok=True)
    args.job_record.write_text(json.dumps(job_meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(job_meta, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true", help="Stage bundle and launch HF Job")
    parser.add_argument("--in-container", action="store_true", help="Run evaluation inside HF Job container")
    parser.add_argument("--bundle-dir", type=Path, default=Path("/tmp/cg_dl/cross-gen-bundle"))
    parser.add_argument("--staging-repo", type=str, default=DEFAULT_STAGING_REPO)
    parser.add_argument("--bundle-prefix", type=str, default=DEFAULT_BUNDLE_PREFIX)
    parser.add_argument("--output-prefix", type=str, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--gen-seeds", type=str, default="0,1,2")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    default_data_dir = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data"))
    default_keys_env = Path(os.environ.get("HALO_KEYS_ENV", Path.home() / "halo-comp" / "agent-home" / "keys.env"))
    parser.add_argument("--keys-env", type=Path, default=default_keys_env)
    parser.add_argument("--job-record", type=Path, default=default_data_dir / "cross-gen" / "hf-job.json")
    args = parser.parse_args(argv)

    if args.in_container:
        return _run_in_container(args)
    if args.launch:
        return _launch_hf_job(args)
    raise SystemExit("Pass --launch or --in-container")


if __name__ == "__main__":
    raise SystemExit(main())
