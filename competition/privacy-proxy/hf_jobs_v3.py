"""Budget-capped HF Jobs launcher & container runner for Galerna Anon v3.

Stages (each well under the $11.50 per-job cap on rtx-pro-6000):
  1. --stage sft-v3: Fresh LoRA SFT from mistralai/Ministral-3-8B-Instruct-2512-BF16
     on data/sft_train_v3.jsonl, uploading runs/<run-id>/adapter before any eval.
  2. --stage v3-eval: Standalone full evaluation of a v3 adapter (either SFT-only
     or SFT+GRPO two-stage) on all 7 gated slices + general check + messy-dev
     (+ optional --eval-pack for cliente-dificil as final check). Saves raw outputs.
  3. --stage v3-grpo: Merges runs/v3-sft/adapter onto base Ministral-3-8B, samples
     rollouts on data/grpo_prompts_v3.jsonl, scores with frozen --round4-policy
     --anchor-subperfect-ties (keeping only groups with reward variance), runs short
     Offline GRPO (<=250-300 steps, kl_beta=0.02, save every 50 steps), sweeps all
     checkpoints (including r2c/r4c + messy-dev + T=0.8 degen), and uploads the best
     adapter to runs/<run-id>/adapter. Full eval runs separately via --stage v3-eval.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from hf_jobs_stage2 import (  # noqa: E402
    BLACKWELL_IMAGE_TAG,
    DEFAULT_ATTN_IMPL,
    DEFAULT_FLAVOR,
    DEFAULT_HOURLY_RATE_USD,
    DEFAULT_KL_BETA,
    DEFAULT_MAX_BUDGET_USD,
    DEFAULT_NAMESPACE,
    DEFAULT_RESERVE_MARGIN_USD,
    DEFAULT_STAGING_REPO,
    DEFAULT_VLLM_VERSION,
    EVAL_SLICES_ALL4,
    _assert_private_staging_repo,
    _build_grpo_yaml,
    _find_latest_adapter_checkpoint,
    _rescore_predictions_both_granularities,
    _sample_rollouts_transformers_batched,
    _sample_rollouts_vllm_isolated,
    _sh_quote,
    _TeeLogger,
    _upload_dir_to_private_repo,
    compute_timeout_budget,
    select_round2_prompts,
    select_train_groups,
    submit_hf_job,
)


def build_v3_spec(
    *,
    stage: str,
    staging_revision: str,
    run_id: str | None = None,
    sft_adapter_path: str = "runs/v3-sft/adapter",
    grpo_adapter_path: str = "",
    sft_max_steps: int = 1850,
    kl_beta: float = DEFAULT_KL_BETA,
    grpo_max_steps: int = 250,
    grpo_save_steps: int = 50,
    max_train_groups: int = 320,
    pool_size: int = 2400,
    eval_pack: bool = False,
    seed: int = 42,
    code_prefix: str = "code-v3",
) -> dict[str, Any]:
    if stage not in ("sft-v3", "v3-eval", "v3-grpo"):
        raise ValueError(f"Unknown stage {stage!r}")
    requested_timeout = 3600 if stage == "v3-eval" else None
    budget = compute_timeout_budget(
        stage="round5",
        hourly_rate_usd=DEFAULT_HOURLY_RATE_USD,
        max_budget_usd=DEFAULT_MAX_BUDGET_USD,
        prior_spend_usd=0.0,
        reserve_margin_usd=DEFAULT_RESERVE_MARGIN_USD,
        requested_timeout_seconds=requested_timeout,
    )
    resolved_run_id = run_id or stage
    worker_args = [
        "--container-stage", stage,
        "--staging-repo", DEFAULT_STAGING_REPO,
        "--staging-revision", staging_revision,
        "--run-id", resolved_run_id,
        "--sft-adapter-path", sft_adapter_path,
        "--grpo-adapter-path", grpo_adapter_path,
        "--sft-max-steps", str(sft_max_steps),
        "--kl-beta", str(kl_beta),
        "--grpo-max-steps", str(grpo_max_steps),
        "--grpo-save-steps", str(grpo_save_steps),
        "--max-train-groups", str(max_train_groups),
        "--pool-size", str(pool_size),
        "--seed", str(seed),
    ]
    if eval_pack:
        worker_args.append("--eval-pack")
    quoted = " ".join(_sh_quote(a) for a in worker_args)
    bootstrap = (
        "set -euo pipefail; "
        f"python3 -c 'from huggingface_hub import snapshot_download; "
        f"snapshot_download(\"{DEFAULT_STAGING_REPO}\", repo_type=\"dataset\", "
        f"allow_patterns=[\"{code_prefix}/**\"], local_dir=\"/tmp/stage2_bundle\", revision=\"{staging_revision}\")'; "
        f"PYTHONPATH=/workspace:/tmp/stage2_bundle/{code_prefix} python3 -u "
        f"/tmp/stage2_bundle/{code_prefix}/hf_jobs_v3.py {quoted}"
    )
    return {
        "provider": "huggingface_jobs",
        "namespace": DEFAULT_NAMESPACE,
        "staging_repo": DEFAULT_STAGING_REPO,
        "staging_repo_private_required": True,
        "image": BLACKWELL_IMAGE_TAG,
        "flavor": DEFAULT_FLAVOR,
        "timeout_seconds": budget["timeout_seconds"],
        "budget": budget,
        "stage": stage,
        "run_id": resolved_run_id,
        "staging_revision": staging_revision,
        "labels": {"stage": stage, "run_id": resolved_run_id, "project": "galerna-anon-v3"},
        "command": ["bash", "-lc", bootstrap],
        "env": {
            "HALO_IN_CONTAINER": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HF_HOME": "/tmp/hf_cache",
            "HF_DATASETS_CACHE": "/tmp/hf_cache/datasets",
            "TMPDIR": "/tmp/work_tmp",
            "HALO_DATA_ROOT": "/tmp/work_tmp",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        },
    }


def _run_container_sft_v3(args: argparse.Namespace) -> int:
    import yaml
    from huggingface_hub import HfApi, snapshot_download

    work_dir = Path("/tmp/work")
    upload_dir = work_dir / "upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    Path("/tmp/work_tmp").mkdir(parents=True, exist_ok=True)
    logger = _TeeLogger(upload_dir / "run.log")
    api = HfApi()
    t_all0 = time.monotonic()
    summary: dict[str, Any] = {
        "stage": "sft-v3",
        "run_id": args.run_id,
        "max_steps": args.sft_max_steps,
        "seed": args.seed,
        "status": "running",
        "timings_s": {},
    }

    try:
        _assert_private_staging_repo(api, args.staging_repo)
        bundle_dir = work_dir / "bundle"
        snapshot_download(
            repo_id=args.staging_repo,
            repo_type="dataset",
            allow_patterns=["data/sft_train_v3.jsonl"],
            revision=args.staging_revision,
            local_dir=str(bundle_dir),
        )
        base_cfg = yaml.safe_load((_THIS_DIR / "configs" / "sft_ministral3_8b_lora.yaml").read_text(encoding="utf-8"))
        sft_out = work_dir / "sft-v3-ckpt"
        base_cfg["dataset"] = [str(bundle_dir / "data" / "sft_train_v3.jsonl")]
        base_cfg["output_dir"] = str(sft_out)
        base_cfg["dataloader_num_workers"] = 2
        base_cfg["report_to"] = "none"
        base_cfg["seed"] = int(args.seed)
        base_cfg["max_steps"] = int(args.sft_max_steps)
        base_cfg["eval_steps"] = 450
        base_cfg["save_steps"] = 450
        resolved_yaml = work_dir / "sft_v3_resolved.yaml"
        resolved_yaml.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")
        shutil.copy2(resolved_yaml, upload_dir / "sft_v3_resolved.yaml")

        t0 = time.monotonic()
        logger.log(
            f"Starting fresh LoRA SFT v3 from mistralai/Ministral-3-8B-Instruct-2512-BF16 "
            f"(max_steps={args.sft_max_steps}, seed={args.seed})..."
        )
        logger.run_cmd(["halo", "launch", "sft", str(resolved_yaml), "--nproc", "1"], cwd="/workspace", check=True)
        summary["timings_s"]["sft_train_s"] = round(time.monotonic() - t0, 2)

        final_ckpt = _find_latest_adapter_checkpoint(sft_out)
        summary["final_checkpoint_name"] = final_ckpt.name
        adapter_out = upload_dir / "adapter"
        if adapter_out.exists():
            shutil.rmtree(adapter_out)
        shutil.copytree(final_ckpt, adapter_out)
        summary["status"] = "completed"
        summary["total_elapsed_s"] = round(time.monotonic() - t_all0, 2)
        (upload_dir / "sft_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _upload_dir_to_private_repo(
            api,
            repo_id=args.staging_repo,
            local_dir=upload_dir,
            path_in_repo=f"runs/{args.run_id}",
            commit_message=f"SFT v3 adapter ({args.run_id})",
            logger=logger,
        )
        return 0
    finally:
        logger.close()


def _select_best_v3_checkpoint(
    logger: Any,
    api: Any,
    args: argparse.Namespace,
    *,
    grpo_out_dir: Path,
    base_merged: Path,
    dataset_dir: Path,
    work_dir: Path,
    upload_dir: Path,
) -> Path | None:
    """Sweep step-0-sft and every saved GRPO checkpoint (every 50 steps) on est + r2c + r4c + messy-dev + T=0.8 degen."""
    from eval.round2_review import load_gold, score_cases
    from eval.run import load_jsonl
    from proxy.parser import parse_proxy_output

    ckpts = sorted(
        [p for p in grpo_out_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-") and (p / "adapter_config.json").is_file()],
        key=lambda p: int(p.name.split("-")[1]),
    )
    if not ckpts:
        return None

    reg_dir = work_dir / "ckpt_reg_data"
    reg_dir.mkdir(parents=True, exist_ok=True)
    est_slices = ("heldout-biz-es", "adversarial-nonpii", "fresh", "ood-unstructured-es-en")
    challenge_slices = ("round2-challenge", "round4-challenge")
    est_pool: list[dict[str, Any]] = []
    for sname in est_slices:
        rows = load_jsonl(dataset_dir / f"{sname}.jsonl")[:40]
        (reg_dir / f"{sname}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        if sname in ("heldout-biz-es", "ood-unstructured-es-en"):
            est_pool.extend(rows[:25])
    for sname in challenge_slices:
        rows = load_jsonl(dataset_dir / f"{sname}.jsonl")[:40]
        (reg_dir / f"{sname}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    dev_path = dataset_dir / "messy-dev.jsonl"
    has_dev = dev_path.is_file()
    if has_dev:
        dev_rows = load_jsonl(dev_path)[:60]
        (reg_dir / "messy-dev.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8")
        est_pool.extend(dev_rows)
    long_docs = sorted(est_pool, key=lambda r: len(r["source_text"]), reverse=True)[:24]
    (reg_dir / "long-degen.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in long_docs) + "\n", encoding="utf-8")

    quick_slices = list(est_slices) + list(challenge_slices) + (["messy-dev"] if has_dev else [])
    gold = load_gold(reg_dir / f"{s}.jsonl" for s in quick_slices)
    candidates: list[tuple[str, int, Path | None]] = [("step-0-sft", 0, None)] + [
        (p.name, int(p.name.split("-")[1]), p) for p in ckpts
    ]
    curve: list[dict[str, Any]] = []
    ckpt_eval_dir = work_dir / "ckpt_evals"
    ckpt_eval_dir.mkdir(parents=True, exist_ok=True)

    for label, step, ckpt_path in candidates:
        t0 = time.monotonic()
        model_args = ["--model", str(ckpt_path), "--base-model", str(base_merged)] if ckpt_path else ["--model", str(base_merged)]
        preds_path = ckpt_eval_dir / f"{label}_quick_preds.jsonl"
        raw_path = ckpt_eval_dir / f"{label}_quick_raw.json"
        logger.run_cmd(
            [
                sys.executable, "-u", str(_THIS_DIR / "eval" / "run.py"), *model_args,
                "--backend", "transformers", "--slices", ",".join(quick_slices),
                "--dataset-dir", str(reg_dir), "--data-seed", "0", "--gen-seeds", "0",
                "--temperature", "0.0", "--batch-size", "32", "--limit", "100",
                "--output-json", str(raw_path), "--predictions-jsonl", str(preds_path),
            ],
            cwd="/workspace", check=True,
        )
        degen_preds_path = ckpt_eval_dir / f"{label}_degen_preds.jsonl"
        degen_raw_path = ckpt_eval_dir / f"{label}_degen_raw.json"
        logger.run_cmd(
            [
                sys.executable, "-u", str(_THIS_DIR / "eval" / "run.py"), *model_args,
                "--backend", "transformers", "--slices", "long-degen",
                "--dataset-dir", str(reg_dir), "--data-seed", "0", "--gen-seeds", "0,1,2,3",
                "--temperature", "0.8", "--batch-size", "32", "--limit", "24",
                "--output-json", str(degen_raw_path), "--predictions-jsonl", str(degen_preds_path),
            ],
            cwd="/workspace", check=True,
        )
        scored = score_cases(load_jsonl(preds_path), gold)
        est_cases = [c for k, c in scored.items() if k[0] in est_slices]
        adv_cases = [c for k, c in scored.items() if k[0] == "adversarial-nonpii"]
        chal_cases = [c for k, c in scored.items() if k[0] in challenge_slices]
        dev_cases = [c for k, c in scored.items() if k[0] == "messy-dev"]

        def _read(c: dict[str, Any], pref: str = "") -> bool:
            return bool(c[f"{pref}visible_leaked_mentions"] or c[f"{pref}leaked_structured_ids"])

        degen_rows = load_jsonl(degen_preds_path)
        degen_bad = sum(
            not (parse_proxy_output(r["model_output"]).valid_xml and parse_proxy_output(r["model_output"]).valid_json)
            for r in degen_rows
        )
        entry = {
            "label": label, "step": step,
            "est_n": len(est_cases),
            "est_leaks_before": sum(_read(c, "model_") for c in est_cases),
            "est_leaks_after": sum(_read(c) for c in est_cases),
            "est_blocked": sum(c["guard"]["blocked"] for c in est_cases),
            "est_clean": sum(c["clean_proxy"] for c in est_cases),
            "adv_clean": sum(c["clean_proxy"] for c in adv_cases),
            "chal_n": len(chal_cases),
            "chal_leaks_after": sum(_read(c) for c in chal_cases),
            "chal_clean": sum(c["clean_proxy"] for c in chal_cases),
            "chal_collisions": sum(int(c.get("coref_collisions", 0)) for c in chal_cases),
            "dev_n": len(dev_cases),
            "dev_leaks_before": sum(_read(c, "model_") for c in dev_cases),
            "dev_leaks_after": sum(_read(c) for c in dev_cases),
            "dev_blocked": sum(c["guard"]["blocked"] for c in dev_cases),
            "dev_clean": sum(c["clean_proxy"] for c in dev_cases),
            "degen_t08_bad": degen_bad, "degen_t08_total": len(degen_rows),
            "degen_rate_t08": round(degen_bad / max(len(degen_rows), 1), 4),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        curve.append(entry)
        logger.log(f"v3 GRPO checkpoint curve {label}: {json.dumps(entry)}")

    trained = [e for e in curve if e["step"] > 0]
    best = max(
        trained,
        key=lambda e: (
            e["est_leaks_after"] == 0 and e["chal_leaks_after"] == 0,
            e["adv_clean"] == 40,
            e["degen_rate_t08"] <= 0.05,
            -(e["est_leaks_after"] + e["chal_leaks_after"]),
            -e["est_leaks_before"],
            -e["est_blocked"],
            -e["chal_collisions"],
            e["est_clean"] + e["chal_clean"] + e["dev_clean"],
            -e["dev_leaks_after"],
            -e["degen_rate_t08"],
        ),
    )
    (upload_dir / "checkpoint_curve.json").write_text(
        json.dumps({"selected": best["label"], "curve": curve}, indent=2), encoding="utf-8"
    )
    _upload_dir_to_private_repo(
        api,
        repo_id=args.staging_repo,
        local_dir=upload_dir,
        path_in_repo=f"runs/{args.run_id}",
        commit_message=f"v3 GRPO checkpoint curve ({args.run_id}, best={best['label']})",
        logger=logger,
    )
    return grpo_out_dir / best["label"]


def _run_container_v3_grpo(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, snapshot_download

    work_dir = Path("/tmp/work")
    upload_dir = work_dir / "upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    Path("/tmp/work_tmp").mkdir(parents=True, exist_ok=True)
    logger = _TeeLogger(upload_dir / "run.log")
    api = HfApi()
    t_all0 = time.monotonic()
    summary: dict[str, Any] = {
        "stage": "v3-grpo",
        "run_id": args.run_id,
        "sft_adapter_path": args.sft_adapter_path,
        "kl_beta": args.kl_beta,
        "grpo_max_steps": args.grpo_max_steps,
        "grpo_save_steps": args.grpo_save_steps,
        "seed": args.seed,
        "status": "running",
        "timings_s": {},
    }

    try:
        _assert_private_staging_repo(api, args.staging_repo)
        bundle_dir = work_dir / "bundle"
        snapshot_download(
            repo_id=args.staging_repo,
            repo_type="dataset",
            allow_patterns=[f"{args.sft_adapter_path}/**", "data/**"],
            revision=args.staging_revision,
            local_dir=str(bundle_dir),
        )
        # 1. Merge SFT v3 adapter onto base Ministral-3-8B
        t0 = time.monotonic()
        merged_dir = work_dir / "sft-v3-merged"
        logger.run_cmd(
            [
                sys.executable, "/workspace/scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir", str(bundle_dir / args.sft_adapter_path),
                "--output_dir", str(merged_dir),
                "--dtype", "bfloat16",
            ],
            cwd="/workspace", check=True,
        )
        summary["timings_s"]["merge_s"] = round(time.monotonic() - t0, 2)

        # 2. Sample rollouts from SFT v3 merged on data/grpo_prompts_v3.jsonl
        prompts_src = bundle_dir / "data" / "grpo_prompts_v3.jsonl"
        all_prompts = [json.loads(l) for l in prompts_src.read_text(encoding="utf-8").splitlines() if l.strip()]
        selected_prompts = select_round2_prompts(all_prompts, args.pool_size) if len(all_prompts) > args.pool_size else all_prompts
        prompts_path = work_dir / "prompts.jsonl"
        prompts_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in selected_prompts) + "\n", encoding="utf-8")

        t0 = time.monotonic()
        rollouts_path = work_dir / "rollouts.jsonl"
        try:
            sampler_stats = _sample_rollouts_vllm_isolated(
                logger=logger, model_dir=merged_dir, prompts_jsonl=prompts_path, output_jsonl=rollouts_path,
                n_samples=8, temperature=0.8, top_p=0.95, max_tokens=2048, max_model_len=8192,
                seed=args.seed, vllm_version=DEFAULT_VLLM_VERSION,
            )
        except Exception:
            sampler_stats = _sample_rollouts_transformers_batched(
                logger=logger, model_dir=merged_dir, prompts_jsonl=prompts_path, output_jsonl=rollouts_path,
                n_samples=8, temperature=0.8, top_p=0.95, max_tokens=2048, seed=args.seed,
                attn_impl=DEFAULT_ATTN_IMPL, target_seq_batch=64,
            )
        summary["timings_s"]["sample_s"] = round(time.monotonic() - t0, 2)
        summary["sampler_stats"] = sampler_stats

        # 3. Score with frozen --round4-policy --anchor-subperfect-ties (variance-filtered)
        t0 = time.monotonic()
        scored_path = work_dir / "scored.jsonl"
        breakdowns_path = upload_dir / "scored.breakdowns.jsonl"
        score_out = subprocess.check_output(
            [
                sys.executable, str(_THIS_DIR / "reward" / "score_rollouts.py"),
                "--gold", str(prompts_path), "--rollouts", str(rollouts_path),
                "--output", str(scored_path), "--breakdowns-out", str(breakdowns_path),
                "--address-granularity", "compound", "--round4-policy", "--anchor-subperfect-ties",
            ],
            text=True,
        )
        score_stats = json.loads(score_out)
        buckets_by_id = {row["id"]: row.get("grpo_bucket", "other") for row in selected_prompts}
        if args.max_train_groups and score_stats["kept_groups"] > args.max_train_groups:
            sidecar = [json.loads(line) for line in breakdowns_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            chosen = select_train_groups(sidecar, buckets_by_id, args.max_train_groups)
            scored_rows = scored_path.read_text(encoding="utf-8").splitlines()
            scored_path.write_text("\n".join(scored_rows[i] for i in chosen) + "\n", encoding="utf-8")
            score_stats["train_groups"] = len(chosen)
        else:
            score_stats["train_groups"] = score_stats["kept_groups"]
        summary["timings_s"]["score_s"] = round(time.monotonic() - t0, 2)
        summary["score_stats"] = score_stats
        (upload_dir / "rollout_stats.json").write_text(json.dumps(score_stats, indent=2), encoding="utf-8")
        logger.log(f"v3 GRPO score stats: {json.dumps(score_stats)}")

        if score_stats["train_groups"] < 40:
            summary["status"] = "aborted_low_signal"
            (upload_dir / "v3_grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            _upload_dir_to_private_repo(
                api, repo_id=args.staging_repo, local_dir=upload_dir,
                path_in_repo=f"runs/{args.run_id}", commit_message=f"v3 GRPO low signal ({args.run_id})", logger=logger,
            )
            return 0

        # 4. Short Offline GRPO (max_steps capped, save every 50 steps)
        t0 = time.monotonic()
        grpo_out_dir = work_dir / "grpo-v3-ckpt"
        v3_yaml = _build_grpo_yaml(
            _THIS_DIR / "configs" / "offline_grpo_ministral3_8b.yaml",
            work_dir / "v3_grpo.yaml",
            model_path=str(merged_dir), dataset_jsonl=str(scored_path), output_dir=str(grpo_out_dir),
            kl_beta=args.kl_beta, attn_impl=DEFAULT_ATTN_IMPL, test_size=0.05,
            max_steps=args.grpo_max_steps, num_train_epochs=1.0,
            eval_strategy="steps", eval_steps=args.grpo_save_steps,
            save_strategy="steps", save_steps=args.grpo_save_steps, save_total_limit=10,
            dataloader_num_workers=0, seed=args.seed,
        )
        shutil.copy2(v3_yaml, upload_dir / "v3_grpo.yaml")
        logger.run_cmd(["halo", "launch", "grpo/offline", str(v3_yaml), "--nproc", "1"], cwd="/workspace", check=True)
        summary["timings_s"]["grpo_train_s"] = round(time.monotonic() - t0, 2)

        # 5. Checkpoint sweep every 50 steps & upload best adapter BEFORE full eval
        t0 = time.monotonic()
        best_ckpt = _select_best_v3_checkpoint(
            logger, api, args, grpo_out_dir=grpo_out_dir, base_merged=merged_dir,
            dataset_dir=bundle_dir / "data", work_dir=work_dir, upload_dir=upload_dir,
        )
        summary["timings_s"]["sweep_s"] = round(time.monotonic() - t0, 2)
        if best_ckpt is not None:
            summary["selected_checkpoint"] = best_ckpt.name
            adapter_out = upload_dir / "adapter"
            if adapter_out.exists():
                shutil.rmtree(adapter_out)
            shutil.copytree(best_ckpt, adapter_out)
        summary["status"] = "completed"
        summary["total_elapsed_s"] = round(time.monotonic() - t_all0, 2)
        (upload_dir / "v3_grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _upload_dir_to_private_repo(
            api, repo_id=args.staging_repo, local_dir=upload_dir,
            path_in_repo=f"runs/{args.run_id}",
            commit_message=f"v3 GRPO best adapter ({args.run_id}/{summary.get('selected_checkpoint', 'none')})",
            logger=logger,
        )
        return 0
    finally:
        logger.close()


def _run_container_v3_eval(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, snapshot_download

    work_dir = Path("/tmp/work")
    upload_dir = work_dir / "upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    Path("/tmp/work_tmp").mkdir(parents=True, exist_ok=True)
    logger = _TeeLogger(upload_dir / "run.log")
    api = HfApi()
    t_all0 = time.monotonic()
    try:
        _assert_private_staging_repo(api, args.staging_repo)
        bundle_dir = work_dir / "bundle"
        patterns = [f"{args.sft_adapter_path}/**", "data/**"]
        if args.grpo_adapter_path:
            patterns.append(f"{args.grpo_adapter_path}/**")
        snapshot_download(
            repo_id=args.staging_repo, repo_type="dataset",
            allow_patterns=patterns,
            revision=args.staging_revision, local_dir=str(bundle_dir),
        )
        merged_dir = work_dir / "sft-v3-merged"
        logger.run_cmd(
            [
                sys.executable, "/workspace/scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir", str(bundle_dir / args.sft_adapter_path),
                "--output_dir", str(merged_dir), "--dtype", "bfloat16",
            ],
            cwd="/workspace", check=True,
        )
        if args.grpo_adapter_path:
            model_args = ["--model", str(bundle_dir / args.grpo_adapter_path), "--base-model", str(merged_dir)]
            prefix = "v3_grpo"
        else:
            model_args = ["--model", str(merged_dir)]
            prefix = "v3_sft"

        eval_out_dir = upload_dir / "eval"
        eval_out_dir.mkdir(parents=True, exist_ok=True)
        dataset_dir = bundle_dir / "data"
        eval_slices = EVAL_SLICES_ALL4 + ("round2-challenge", "round3-challenge", "round4-challenge")
        preds_path = eval_out_dir / f"{prefix}_all4_preds.jsonl"
        raw_path = eval_out_dir / f"{prefix}_eval_raw.json"
        gen_path = eval_out_dir / f"{prefix}_general_check.json"
        logger.run_cmd(
            [
                sys.executable, "-u", str(_THIS_DIR / "eval" / "run.py"),
                *model_args, "--backend", "transformers",
                "--slices", ",".join(eval_slices), "--dataset-dir", str(dataset_dir),
                "--data-seed", "0", "--gen-seeds", "0", "--temperature", "0.0",
                "--batch-size", "32", "--limit", "250",
                "--output-json", str(raw_path), "--predictions-jsonl", str(preds_path),
                "--general-check-json", str(gen_path),
            ],
            cwd="/workspace", check=True,
        )
        _rescore_predictions_both_granularities(
            preds_jsonl=preds_path, dataset_dir=dataset_dir,
            out_strict_json=eval_out_dir / f"{prefix}_eval_strict.json",
            out_compound_json=eval_out_dir / f"{prefix}_eval_compound.json",
            per_slice_dir=eval_out_dir, prefix=prefix, eval_slices=eval_slices,
        )
        extra_slices = [("messy-dev", False)]
        if args.eval_pack:
            extra_slices.append(("cliente-dificil", True))
        for slice_name, is_pack in extra_slices:
            logger.run_cmd(
                [
                    sys.executable, "-u", str(_THIS_DIR / "eval" / "run.py"),
                    *model_args, "--backend", "transformers",
                    "--slices", slice_name, "--dataset-dir", str(dataset_dir),
                    "--data-seed", "0", "--gen-seeds", "0", "--temperature", "0.0", "--limit", "250",
                    "--batch-size", "15" if is_pack else "32",
                    "--max-new-tokens", "6144" if is_pack else "2048",
                    "--output-json", str(eval_out_dir / f"{prefix}_{slice_name}_eval_raw.json"),
                    "--predictions-jsonl", str(eval_out_dir / f"{prefix}_{slice_name}_preds.jsonl"),
                ],
                cwd="/workspace", check=True,
            )
        (upload_dir / "v3_eval_summary.json").write_text(
            json.dumps({
                "stage": "v3-eval",
                "run_id": args.run_id,
                "sft_adapter_path": args.sft_adapter_path,
                "grpo_adapter_path": args.grpo_adapter_path,
                "eval_pack": args.eval_pack,
                "status": "completed",
                "total_elapsed_s": round(time.monotonic() - t_all0, 2),
            }, indent=2),
            encoding="utf-8",
        )
        _upload_dir_to_private_repo(
            api, repo_id=args.staging_repo, local_dir=upload_dir,
            path_in_repo=f"runs/{args.run_id}", commit_message=f"v3 full eval ({args.run_id})", logger=logger,
        )
        return 0
    finally:
        logger.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("sft-v3", "v3-eval", "v3-grpo"), default=None)
    parser.add_argument("--container-stage", choices=("sft-v3", "v3-eval", "v3-grpo"), default=None)
    parser.add_argument("--staging-repo", default=DEFAULT_STAGING_REPO)
    parser.add_argument("--staging-revision", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--sft-adapter-path", default="runs/v3-sft/adapter")
    parser.add_argument("--grpo-adapter-path", default="")
    parser.add_argument("--sft-max-steps", type=int, default=1850)
    parser.add_argument("--kl-beta", type=float, default=DEFAULT_KL_BETA)
    parser.add_argument("--grpo-max-steps", type=int, default=250)
    parser.add_argument("--grpo-save-steps", type=int, default=50)
    parser.add_argument("--max-train-groups", type=int, default=320)
    parser.add_argument("--pool-size", type=int, default=2400)
    parser.add_argument("--eval-pack", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.container_stage == "sft-v3":
        return _run_container_sft_v3(args)
    if args.container_stage == "v3-eval":
        return _run_container_v3_eval(args)
    if args.container_stage == "v3-grpo":
        return _run_container_v3_grpo(args)
    if not args.stage:
        parser.error("Specify --stage sft-v3|v3-eval|v3-grpo")

    spec = build_v3_spec(
        stage=args.stage,
        staging_revision=args.staging_revision,
        run_id=args.run_id,
        sft_adapter_path=args.sft_adapter_path,
        grpo_adapter_path=args.grpo_adapter_path,
        sft_max_steps=args.sft_max_steps,
        kl_beta=args.kl_beta,
        grpo_max_steps=args.grpo_max_steps,
        grpo_save_steps=args.grpo_save_steps,
        max_train_groups=args.max_train_groups,
        pool_size=args.pool_size,
        eval_pack=args.eval_pack,
        seed=args.seed,
    )
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return 0
    submitted = submit_hf_job(spec)
    print(json.dumps(submitted, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
