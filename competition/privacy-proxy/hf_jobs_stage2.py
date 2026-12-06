#!/usr/bin/env python3
"""Hugging Face Jobs launcher & in-container runner for Halo 1.3.0 Stage 2 Offline GRPO.

Runs on Hugging Face Jobs (`rtx-pro-6000`, 96 GB Blackwell, `$2.75/hr`) under the
`galerna-admin` namespace using the official Halo 1.3.0 Blackwell Docker image
(`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), with hard budget-to-timeout
enforcement (`prior_spend_usd + max_timeout_cost <= max_budget_usd - reserve_margin_usd`).

Local launcher examples:
    python3 competition/privacy-proxy/hf_jobs_stage2.py --dry-run --stage smoke
    python3 competition/privacy-proxy/hf_jobs_stage2.py --stage smoke --timeout-seconds 900
    python3 competition/privacy-proxy/hf_jobs_stage2.py --dry-run --stage round1 --prior-spend-usd 0.55
    python3 competition/privacy-proxy/hf_jobs_stage2.py --stage round1 --prior-spend-usd 0.55 --n-prompts 2400
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

# Ensure sibling packages (`proxy`, `reward`, `eval`, `datagen`) are importable both locally and in-container.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

BLACKWELL_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
DEFAULT_FLAVOR = "rtx-pro-6000"
DEFAULT_HOURLY_RATE_USD = 2.75
DEFAULT_NAMESPACE = "galerna-admin"
DEFAULT_STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
DEFAULT_MAX_BUDGET_USD = 12.0
DEFAULT_RESERVE_MARGIN_USD = 0.50
DEFAULT_SMOKE_TIMEOUT_SECONDS = 900  # 15m -> $0.6875 max at $2.75/hr
DEFAULT_KL_BETA = 0.02
DEFAULT_ATTN_IMPL = "sdpa"  # Per Halo huggingface-jobs.md: FA4 does not run on RTX PRO 6000 (SM120)
DEFAULT_VLLM_VERSION = "0.32.0"
LATER_ROUND_POOL_SIZE = 2300
ROUND3_ADAPTER_PATH = "runs/stage2-r3/adapter"
# The "cliente difícil" pack is evaluation-only; its longest documents need more than the 2,048-token default.
PACK_SLICE = "cliente-dificil"
PACK_MAX_NEW_TOKENS = 6144
PACK_BATCH_SIZE = 15

EVAL_SLICES_ALL4 = (
    "heldout-biz-es",
    "adversarial-nonpii",
    "fresh",
    "ood-unstructured-es-en",
)

# Priority order if budget ever requires scaling prompts below 2,400:
# keep 100% of comma_inverted_names_coref (#1 real SFT error mode) first.
BUCKET_PRIORITY = (
    "comma_inverted_names_coref",
    "unstructured_messy_es_en_mixed",
    "dense_ocr_multiparty_structured",
    "adversarial_nonpii_retention",
)


# ---------------------------------------------------------------------------
# Budget & timeout enforcement
# ---------------------------------------------------------------------------

def compute_timeout_budget(
    *,
    stage: str,
    hourly_rate_usd: float = DEFAULT_HOURLY_RATE_USD,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    prior_spend_usd: float = 0.0,
    reserve_margin_usd: float = DEFAULT_RESERVE_MARGIN_USD,
    requested_timeout_seconds: int | None = None,
    min_timeout_seconds: int = 300,
) -> dict[str, Any]:
    """Translate remaining USD budget strictly into an enforceable HF Jobs `--timeout` in seconds.

    Guarantees:
        prior_spend_usd + (timeout_seconds / 3600) * hourly_rate_usd <= max_budget_usd - reserve_margin_usd
    """
    if hourly_rate_usd <= 0:
        raise ValueError(f"hourly_rate_usd must be positive, got {hourly_rate_usd}")
    if max_budget_usd <= 0:
        raise ValueError(f"max_budget_usd must be positive, got {max_budget_usd}")
    if prior_spend_usd < 0:
        raise ValueError(f"prior_spend_usd cannot be negative, got {prior_spend_usd}")
    if reserve_margin_usd < 0:
        raise ValueError(f"reserve_margin_usd cannot be negative, got {reserve_margin_usd}")

    effective_cap_usd = max_budget_usd - reserve_margin_usd
    available_usd = effective_cap_usd - prior_spend_usd
    if available_usd <= 0:
        raise ValueError(
            f"No budget headroom left: prior_spend_usd={prior_spend_usd:.4f} already meets/exceeds "
            f"effective_cap_usd={effective_cap_usd:.4f} (max_budget_usd={max_budget_usd:.2f} - "
            f"reserve_margin_usd={reserve_margin_usd:.2f})."
        )

    max_allowed_seconds = int(math.floor((available_usd / hourly_rate_usd) * 3600.0))
    if max_allowed_seconds < min_timeout_seconds:
        raise ValueError(
            f"Remaining budget ${available_usd:.4f} allows only {max_allowed_seconds}s at "
            f"${hourly_rate_usd:.2f}/hr (< min_timeout_seconds={min_timeout_seconds}s)."
        )

    if requested_timeout_seconds is not None:
        if requested_timeout_seconds <= 0:
            raise ValueError(f"requested_timeout_seconds must be > 0, got {requested_timeout_seconds}")
        if requested_timeout_seconds > max_allowed_seconds:
            req_cost = (requested_timeout_seconds / 3600.0) * hourly_rate_usd
            raise ValueError(
                f"Requested timeout {requested_timeout_seconds}s (${req_cost:.4f} max) exceeds "
                f"remaining capped budget ${available_usd:.4f} (max_allowed_seconds={max_allowed_seconds}s; "
                f"prior=${prior_spend_usd:.4f}, effective_cap=${effective_cap_usd:.2f}, hard_cap=${max_budget_usd:.2f})."
            )
        timeout_seconds = int(requested_timeout_seconds)
    else:
        if stage == "smoke":
            timeout_seconds = min(DEFAULT_SMOKE_TIMEOUT_SECONDS, max_allowed_seconds)
        elif stage in ("round1", "round2", "round3", "round4", "round5"):
            timeout_seconds = max_allowed_seconds
        else:
            raise ValueError(f"Unsupported stage {stage!r}; expected 'smoke' or 'round1' to 'round5'.")

    job_max_cost_usd = (timeout_seconds / 3600.0) * hourly_rate_usd
    total_worst_case_usd = prior_spend_usd + job_max_cost_usd
    if total_worst_case_usd > effective_cap_usd + 1e-9 or total_worst_case_usd >= max_budget_usd:
        raise ValueError(
            f"Budget safety invariant violated: total_worst_case_usd=${total_worst_case_usd:.4f} "
            f"vs effective_cap=${effective_cap_usd:.4f}, hard_cap=${max_budget_usd:.4f}."
        )

    return {
        "stage": stage,
        "hourly_rate_usd": round(hourly_rate_usd, 4),
        "max_budget_usd": round(max_budget_usd, 4),
        "reserve_margin_usd": round(reserve_margin_usd, 4),
        "effective_cap_usd": round(effective_cap_usd, 4),
        "prior_spend_usd": round(prior_spend_usd, 4),
        "available_usd": round(available_usd, 4),
        "max_allowed_seconds": max_allowed_seconds,
        "timeout_seconds": timeout_seconds,
        "timeout_human": f"{timeout_seconds // 60}m{timeout_seconds % 60:02d}s",
        "job_max_cost_usd": round(job_max_cost_usd, 4),
        "total_worst_case_usd": round(total_worst_case_usd, 4),
    }


def select_grpo_prompts(
    rows: list[dict[str, Any]],
    n_prompts: int,
    *,
    smoke_balanced: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically select prompts from `grpo_prompts_v1.jsonl`.

    - If `n_prompts >= len(rows)`: returns all rows in original deterministic order.
    - If `smoke_balanced`: prioritizes high-variance buckets (`comma_inverted_names_coref` 50%,
      `unstructured_messy_es_en_mixed` 25%, `dense_ocr_multiparty_structured` 25%) so a tiny
      16-prompt smoke test exercises real non-tie reward variance.
    - Otherwise (budget-scaled Round 1 subset): keeps 100% of `comma_inverted_names_coref` first
      and fills the remainder proportionally across the other buckets in deterministic order.
    """
    if n_prompts <= 0:
        raise ValueError(f"n_prompts must be positive, got {n_prompts}")
    if n_prompts >= len(rows):
        return list(rows)

    by_bucket: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        bucket = str(row.get("grpo_bucket") or row.get("bucket") or "other")
        by_bucket[bucket].append(row)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _take(bucket_name: str, count: int) -> None:
        taken = 0
        for r in by_bucket.get(bucket_name, ()):
            rid = str(r.get("id", ""))
            if rid in seen_ids:
                continue
            selected.append(r)
            seen_ids.add(rid)
            taken += 1
            if taken >= count:
                break

    if smoke_balanced:
        n_comma = max(1, n_prompts // 2)
        n_unstruct = max(1, (n_prompts - n_comma) // 2)
        n_dense = max(0, n_prompts - n_comma - n_unstruct)
        _take("comma_inverted_names_coref", n_comma)
        _take("unstructured_messy_es_en_mixed", n_unstruct)
        _take("dense_ocr_multiparty_structured", n_dense)
    else:
        # Keep all comma_inverted_names_coref up to n_prompts, then fill proportionally from other buckets.
        comma_rows = by_bucket.get("comma_inverted_names_coref", [])
        _take("comma_inverted_names_coref", min(len(comma_rows), n_prompts))
        rem = n_prompts - len(selected)
        if rem > 0:
            other_buckets = [b for b in BUCKET_PRIORITY if b != "comma_inverted_names_coref" and by_bucket.get(b)]
            other_total = sum(len(by_bucket[b]) for b in other_buckets)
            if other_total > 0:
                allocs: list[tuple[str, int]] = []
                used = 0
                for idx, b in enumerate(other_buckets):
                    if idx == len(other_buckets) - 1:
                        k = rem - used
                    else:
                        k = min(len(by_bucket[b]), int(round(rem * len(by_bucket[b]) / other_total)))
                    allocs.append((b, max(0, k)))
                    used += max(0, k)
                for b, k in allocs:
                    if k > 0:
                        _take(b, k)

    # Top up deterministically if any bucket had fewer items than allocated.
    if len(selected) < n_prompts:
        for r in rows:
            rid = str(r.get("id", ""))
            if rid not in seen_ids:
                selected.append(r)
                seen_ids.add(rid)
                if len(selected) >= n_prompts:
                    break

    return selected[:n_prompts]


def select_train_groups(
    breakdowns: list[dict[str, Any]], buckets_by_id: dict[str, str], max_groups: int,
) -> list[int]:
    """Return indices into the kept (non-tie) groups, capped at ``max_groups`` proportionally per bucket.

    ``breakdowns`` is the scorer sidecar in output order; kept groups are its non-dropped records.
    """
    kept = [record["id"] for record in breakdowns if not record["dropped_tie"]]
    if len(kept) <= max_groups:
        return list(range(len(kept)))
    by_bucket: dict[str, list[int]] = collections.defaultdict(list)
    for index, item_id in enumerate(kept):
        by_bucket[buckets_by_id[item_id]].append(index)
    chosen = {index for rows in by_bucket.values() for index in rows[: len(rows) * max_groups // len(kept)]}
    for index in range(len(kept)):
        if len(chosen) >= max_groups:
            break
        chosen.add(index)
    return sorted(chosen)


def select_round2_prompts(rows: list[dict[str, Any]], n_prompts: int) -> list[dict[str, Any]]:
    """A small Round 2 smoke samples every bucket without favoring the first file rows."""
    grouped: dict[str, collections.deque] = collections.defaultdict(collections.deque)
    for row in rows:
        grouped[row["grpo_bucket"]].append(row)
    if n_prompts < len(grouped) or n_prompts > len(rows):
        raise ValueError("Round 2 prompt count must cover every bucket and fit the staged pool")
    selected = []
    while len(selected) < n_prompts:
        for bucket_rows in grouped.values():
            if bucket_rows and len(selected) < n_prompts:
                selected.append(bucket_rows.popleft())
    return selected


def build_hf_job_spec(
    *,
    stage: str,
    namespace: str = DEFAULT_NAMESPACE,
    staging_repo: str = DEFAULT_STAGING_REPO,
    flavor: str = DEFAULT_FLAVOR,
    image: str = BLACKWELL_IMAGE_TAG,
    hourly_rate_usd: float = DEFAULT_HOURLY_RATE_USD,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    prior_spend_usd: float = 0.0,
    reserve_margin_usd: float = DEFAULT_RESERVE_MARGIN_USD,
    timeout_seconds: int | None = None,
    run_id: str | None = None,
    n_prompts: int | None = None,
    n_samples: int | None = None,
    kl_beta: float = DEFAULT_KL_BETA,
    attn_impl: str = DEFAULT_ATTN_IMPL,
    sampler_backend: str = "auto",
    paired_eval: bool = False,
    smoke_grpo_steps: int = 4,
    grpo_eval_steps: int = 100,
    grpo_save_steps: int = 200,
    vllm_version: str = DEFAULT_VLLM_VERSION,
    staging_revision: str | None = None,
    rollout_only: bool = False,
    max_train_groups: int | None = None,
    eval_adapter: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Build a dry-runnable Hugging Face Jobs specification with enforceable budget->timeout cap.

    ``eval_adapter`` (a staging-repo path) skips sampling and training and runs only the paired
    evaluation of that adapter against the kept Round 1 model (Rounds 2 and 3).
    """
    if namespace == "galerna":
        raise ValueError(
            "Refusing --namespace galerna (0 credits); jobs must run under personal paid namespace 'galerna-admin'."
        )
    if stage not in ("smoke", "round1", "round2", "round3", "round4", "round5"):
        raise ValueError(f"Unknown stage {stage!r}; expected 'smoke' or 'round1' to 'round5'.")

    budget = compute_timeout_budget(
        stage=stage,
        hourly_rate_usd=hourly_rate_usd,
        max_budget_usd=max_budget_usd,
        prior_spend_usd=prior_spend_usd,
        reserve_margin_usd=reserve_margin_usd,
        requested_timeout_seconds=timeout_seconds,
    )

    later_round = stage in ("round2", "round3", "round4", "round5")
    if rollout_only and not later_round:
        raise ValueError("--rollout-only is available for Rounds 2 to 5")
    if eval_adapter is not None and (stage not in ("round2", "round3", "round5") or rollout_only):
        raise ValueError("--eval-adapter is available for Rounds 2, 3 and 5 and excludes --rollout-only")
    default_run_id = {"smoke": "smoke-rtx6000", "round1": "stage2-r1", "round2": "stage2-r2", "round3": "stage2-r3",
                      "round4": "stage2-r4", "round5": "stage2-r5"}[stage]
    defaults = {"smoke": 16, "round1": 2400, "round2": 128 if rollout_only else 2500,
                "round3": 144 if rollout_only else LATER_ROUND_POOL_SIZE,
                "round4": 144 if rollout_only else LATER_ROUND_POOL_SIZE,
                "round5": 144 if rollout_only else LATER_ROUND_POOL_SIZE}
    # Round 4 evaluates alone against saved Round 1 and 3 predictions, plus the slices they lack.
    paired = paired_eval or (stage in ("round2", "round3") and not rollout_only)
    resolved_run_id = run_id or (f"{default_run_id}-rollout-smoke" if rollout_only
                                 else f"{default_run_id}-eval" if eval_adapter else default_run_id)
    resolved_n_prompts = int(n_prompts if n_prompts is not None else defaults[stage])
    if resolved_n_prompts < 1:
        raise ValueError("n_prompts must be positive")
    resolved_n_samples = int(n_samples if n_samples is not None else (4 if stage == "smoke" else 8))

    worker_args = [
        "--container-stage", stage,
        "--staging-repo", staging_repo,
        "--run-id", resolved_run_id,
        "--n-prompts", str(resolved_n_prompts),
        "--n-samples", str(resolved_n_samples),
        "--kl-beta", str(kl_beta),
        "--attn-impl", attn_impl,
        "--sampler-backend", sampler_backend,
        "--smoke-grpo-steps", str(smoke_grpo_steps),
        "--grpo-eval-steps", str(grpo_eval_steps),
        "--grpo-save-steps", str(grpo_save_steps),
        "--vllm-version", vllm_version,
        "--seed", str(seed),
    ]
    if paired:
        worker_args.append("--paired-eval")
    if rollout_only:
        worker_args.append("--rollout-only")
    if max_train_groups is not None:
        worker_args.extend(["--max-train-groups", str(max_train_groups)])
    if eval_adapter is not None:
        worker_args.extend(["--eval-adapter", eval_adapter])
    if staging_revision:
        worker_args.extend(["--staging-revision", staging_revision])

    quoted_args = " ".join(_sh_quote(a) for a in worker_args)
    code_prefix = {"round2": "code-round2", "round3": "code-round3", "round4": "code-round4",
                   "round5": "code-round5"}.get(stage, "code")
    if staging_revision and not re.fullmatch(r"[a-f0-9]{40}", staging_revision):
        raise ValueError("staging_revision must be a full lowercase Hub commit SHA")
    revision_arg = f', revision="{staging_revision}"' if staging_revision else ""
    bootstrap = (
        "set -euo pipefail; "
        f"python3 -c 'from huggingface_hub import snapshot_download; "
        f"snapshot_download(\"{staging_repo}\", repo_type=\"dataset\", "
        f"allow_patterns=[\"{code_prefix}/**\"], local_dir=\"/tmp/stage2_bundle\"{revision_arg})'; "
        f"PYTHONPATH=/workspace:/tmp/stage2_bundle/{code_prefix} python3 -u "
        f"/tmp/stage2_bundle/{code_prefix}/hf_jobs_stage2.py {quoted_args}"
    )

    env = {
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
    }

    return {
        "provider": "huggingface_jobs",
        "namespace": namespace,
        "staging_repo": staging_repo,
        "staging_repo_private_required": True,
        "image": image,
        "flavor": flavor,
        "timeout_seconds": budget["timeout_seconds"],
        "budget": budget,
        "stage": stage,
        "run_id": resolved_run_id,
        "n_prompts": resolved_n_prompts,
        "n_samples": resolved_n_samples,
        "kl_beta": kl_beta,
        "attn_impl": attn_impl,
        "sampler_backend": sampler_backend,
        "paired_eval": paired,
        "rollout_only": rollout_only,
        "max_train_groups": max_train_groups,
        "eval_adapter": eval_adapter,
        "staging_revision": staging_revision,
        "command": ["bash", "-lc", bootstrap],
        "env": env,
        "secrets_keys": ["HF_TOKEN"],
        "labels": {
            "project": "halo-privacy-proxy",
            "stage": f"stage2-{stage}",
            "run_id": resolved_run_id,
        },
    }


def _sh_quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


# ---------------------------------------------------------------------------
# In-container execution helpers (executed ONLY inside the HF Job container)
# ---------------------------------------------------------------------------

class _TeeLogger:
    """Write timestamped lines to both stdout and a persistent log file."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = log_path.open("a", encoding="utf-8")
        self.t0 = time.monotonic()

    def log(self, msg: str) -> None:
        elapsed = time.monotonic() - self.t0
        now_utc = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
        line = f"[{now_utc} +{elapsed:6.1f}s] {msg}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def run_cmd(
        self,
        cmd: list[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        check: bool = True,
    ) -> int:
        self.log(f"$ {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            s = raw_line.rstrip("\n")
            print(s, flush=True)
            self._fh.write(s + "\n")
            self._fh.flush()
        rc = proc.wait()
        self.log(f"-> exit_code={rc}")
        if check and rc != 0:
            raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
        return rc

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def _assert_private_staging_repo(api: Any, repo_id: str) -> None:
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if not getattr(info, "private", False):
        raise RuntimeError(f"REFUSING upload/download: staging repo {repo_id!r} is NOT private!")


def _build_grpo_yaml(
    base_yaml: Path,
    out_yaml: Path,
    *,
    model_path: str,
    dataset_jsonl: str,
    output_dir: str,
    kl_beta: float,
    attn_impl: str,
    test_size: float,
    max_steps: int = -1,
    num_train_epochs: float = 1.0,
    eval_strategy: str = "steps",
    eval_steps: int = 100,
    save_strategy: str = "steps",
    save_steps: int = 200,
    save_total_limit: int = 2,
    dataloader_num_workers: int = 0,
    seed: int = 42,
) -> Path:
    """Materialize a Halo 1.3.0 Offline GRPO YAML config cleanly (validating generate_eval_examples rules)."""
    import yaml

    cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = model_path
    cfg["dataset"] = [dataset_jsonl]
    cfg["test_size"] = float(test_size)
    cfg["kl_beta"] = float(kl_beta)
    cfg["attn_implementation"] = str(attn_impl)
    cfg["output_dir"] = output_dir
    cfg["report_to"] = "none"
    cfg["dataloader_num_workers"] = int(dataloader_num_workers)
    cfg["seed"] = int(seed)
    cfg["generate_eval_examples"] = False
    # Halo script_arguments.py refuses non-default num_eval_examples when generate_eval_examples is False.
    cfg.pop("num_eval_examples", None)

    cfg["eval_strategy"] = eval_strategy
    if eval_strategy == "no":
        cfg.pop("eval_steps", None)
    else:
        cfg["eval_steps"] = int(eval_steps)

    cfg["save_strategy"] = save_strategy
    if save_strategy == "no":
        cfg.pop("save_steps", None)
        cfg.pop("save_total_limit", None)
    else:
        cfg["save_steps"] = int(save_steps)
        cfg["save_total_limit"] = int(save_total_limit)
        cfg["save_only_model"] = True

    if max_steps > 0:
        cfg["max_steps"] = int(max_steps)
        cfg["warmup_steps"] = min(int(cfg.get("warmup_steps", 10)), max(1, max_steps // 2))
    else:
        cfg.pop("max_steps", None)
        cfg["num_train_epochs"] = float(num_train_epochs)

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def _sample_rollouts_vllm_isolated(
    *,
    logger: _TeeLogger,
    model_dir: Path,
    prompts_jsonl: Path,
    output_jsonl: Path,
    n_samples: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_model_len: int,
    seed: int,
    vllm_version: str,
) -> dict[str, Any]:
    """Install vLLM in an isolated `/tmp/vllm-venv` (leaving Halo's system torch untouched) and sample rollouts."""
    venv_dir = Path("/tmp/vllm-venv")
    venv_py = venv_dir / "bin" / "python"
    clean_env = {k: v for k, v in os.environ.items() if k not in ("UV_SYSTEM_PYTHON", "UV_BREAK_SYSTEM_PACKAGES")}
    clean_env["UV_CACHE_DIR"] = "/tmp/uv_vllm_cache"

    t_inst0 = time.monotonic()
    if not venv_py.is_file():
        logger.log(f"Creating isolated vLLM venv at {venv_dir} for vllm=={vllm_version}...")
        logger.run_cmd(["uv", "venv", str(venv_dir), "--python", "3.12"], env=clean_env, check=True)
        logger.run_cmd(
            ["uv", "pip", "install", "--python", str(venv_py), f"vllm=={vllm_version}"],
            env=clean_env,
            check=True,
        )
    install_s = round(time.monotonic() - t_inst0, 2)

    helper_script = Path("/tmp/work/run_vllm_sample.py")
    helper_script.parent.mkdir(parents=True, exist_ok=True)
    helper_code = '''#!/usr/bin/env python3
import json, sys, time
from pathlib import Path
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
try:
    from vllm.inputs import TokensPrompt
except ImportError:
    TokensPrompt = None

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["code_dir"])
from proxy.prompts import PRIVACY_PROXY_SYSTEM_PROMPT, build_messages

model_id = cfg["model_dir"]
model_path = Path(model_id)
if model_path.is_dir() and (model_path / "adapter_config.json").is_file() and not (model_path / "config.json").is_file():
    raise RuntimeError(f"Refusing raw PEFT adapter dir {model_id!r}; merge first.")

resolved_cfg_fmt = "hf" if (model_path.is_dir() and (model_path / "config.json").is_file() and not (model_path / "params.json").is_file()) else "mistral"
rows = [json.loads(line) for line in Path(cfg["prompts_jsonl"]).read_text(encoding="utf-8").splitlines() if line.strip()]

t_load0 = time.monotonic()
tokenizer = AutoTokenizer.from_pretrained(model_id)
llm = LLM(
    model=model_id,
    config_format=resolved_cfg_fmt,
    dtype="bfloat16",
    max_model_len=int(cfg["max_model_len"]),
    enable_prefix_caching=True,
)
load_s = round(time.monotonic() - t_load0, 2)

prompt_msgs_list = [build_messages(r["source_text"], system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT) for r in rows]
rendered = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompt_msgs_list]
token_id_lists = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in rendered]

bos_id = getattr(tokenizer, "bos_token_id", None)
if token_id_lists and bos_id is not None:
    bos_count = token_id_lists[0].count(int(bos_id))
    print(f"[vllm] Single-BOS check: len={len(token_id_lists[0])}, bos_id={bos_id}, bos_count={bos_count}, first_3_ids={token_id_lists[0][:3]}", flush=True)
    if bos_count != 1:
        raise RuntimeError(f"Single-BOS invariant violated in vLLM sampling: bos_count={bos_count}, first_3={token_id_lists[0][:3]}")

tok_inputs = [
    TokensPrompt(prompt_token_ids=ids) if TokensPrompt is not None else {"prompt_token_ids": ids}
    for ids in token_id_lists
]
params = SamplingParams(
    n=int(cfg["n_samples"]),
    temperature=float(cfg["temperature"]),
    top_p=float(cfg["top_p"]),
    max_tokens=int(cfg["max_tokens"]),
    seed=int(cfg["seed"]),
)

t_gen0 = time.monotonic()
outputs = llm.generate(tok_inputs, params)
gen_s = round(time.monotonic() - t_gen0, 2)

out_path = Path(cfg["output_jsonl"])
out_path.parent.mkdir(parents=True, exist_ok=True)
total_comp_tokens = 0
with out_path.open("w", encoding="utf-8") as fh:
    for row, prompt_msgs, out in zip(rows, prompt_msgs_list, outputs):
        for cand in out.outputs:
            total_comp_tokens += len(cand.token_ids)
        rec = {
            "id": row["id"],
            "prompt": prompt_msgs,
            "completions": [[{"role": "assistant", "content": cand.text}] for cand in out.outputs],
        }
        fh.write(json.dumps(rec, ensure_ascii=False) + "\\n")

stats = {
    "backend": "vllm",
    "config_format": resolved_cfg_fmt,
    "max_model_len": int(cfg["max_model_len"]),
    "n_prompts": len(rows),
    "n_samples": int(cfg["n_samples"]),
    "total_completions": len(rows) * int(cfg["n_samples"]),
    "total_completion_tokens": total_comp_tokens,
    "load_s": load_s,
    "gen_s": gen_s,
    "prompts_per_min": round(len(rows) / max(gen_s / 60.0, 1e-6), 2),
    "completions_per_min": round((len(rows) * int(cfg["n_samples"])) / max(gen_s / 60.0, 1e-6), 2),
    "tok_per_s": round(total_comp_tokens / max(gen_s, 1e-6), 1),
    "bos_verified": True,
}
Path(cfg["stats_json"]).write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("[vllm] stats:", json.dumps(stats), flush=True)
'''
    helper_script.write_text(helper_code, encoding="utf-8")
    cfg_path = Path("/tmp/work/vllm_sample_cfg.json")
    stats_path = Path("/tmp/work/vllm_sample_stats.json")
    cfg_path.write_text(
        json.dumps(
            {
                "code_dir": str(_THIS_DIR),
                "model_dir": str(model_dir),
                "prompts_jsonl": str(prompts_jsonl),
                "output_jsonl": str(output_jsonl),
                "stats_json": str(stats_path),
                "n_samples": n_samples,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "max_model_len": max_model_len,
                "seed": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    sub_env = dict(clean_env)
    # Prevent Halo's /workspace from shadowing vLLM's own packages, keep code_dir injected explicitly.
    sub_env["PYTHONPATH"] = str(_THIS_DIR)
    logger.run_cmd([str(venv_py), "-u", str(helper_script), str(cfg_path)], env=sub_env, check=True)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats["install_s"] = install_s
    return stats


def _sample_rollouts_transformers_batched(
    *,
    logger: _TeeLogger,
    model_dir: Path,
    prompts_jsonl: Path,
    output_jsonl: Path,
    n_samples: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    attn_impl: str,
    target_seq_batch: int = 64,
) -> dict[str, Any]:
    """Length-bucketed batched `transformers` fallback rollout sampler (zero extra installs)."""
    helper_script = Path("/tmp/work/run_hf_sample.py")
    helper_script.parent.mkdir(parents=True, exist_ok=True)
    helper_code = '''#!/usr/bin/env python3
import json, sys, time
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["code_dir"])
from proxy.prompts import PRIVACY_PROXY_SYSTEM_PROMPT, build_messages

model_id = cfg["model_dir"]
n_samples = int(cfg["n_samples"])
target_seq_batch = int(cfg["target_seq_batch"])
prompt_batch = max(1, target_seq_batch // max(1, n_samples))

rows = [json.loads(line) for line in Path(cfg["prompts_jsonl"]).read_text(encoding="utf-8").splitlines() if line.strip()]
t_load0 = time.monotonic()
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
tokenizer.padding_side = "left"
if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
    tokenizer.pad_token = tokenizer.eos_token

mcfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
cls = AutoModelForCausalLM
if getattr(mcfg, "model_type", "") in ("mistral3", "pixtral"):
    from transformers import AutoModelForImageTextToText
    cls = AutoModelForImageTextToText

model = cls.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation=cfg["attn_impl"],
)
model.eval()
load_s = round(time.monotonic() - t_load0, 2)

torch.manual_seed(int(cfg["seed"]))
torch.cuda.manual_seed_all(int(cfg["seed"]))

indexed = []
for i, r in enumerate(rows):
    msgs = build_messages(r["source_text"], system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT)
    rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    indexed.append((i, r, msgs, rendered))

# Sort by prompt length to minimize left-padding waste.
indexed.sort(key=lambda x: len(x[3]))

results_by_idx = {}
bos_checked = False
total_comp_tokens = 0
t_gen0 = time.monotonic()
device = next(model.parameters()).device

for start in range(0, len(indexed), prompt_batch):
    chunk = indexed[start : start + prompt_batch]
    prompts_txt = [x[3] for x in chunk]
    inputs = tokenizer(prompts_txt, return_tensors="pt", padding=True, add_special_tokens=False)
    if not bos_checked and tokenizer.bos_token_id is not None:
        bos_id = int(tokenizer.bos_token_id)
        pad_id = tokenizer.pad_token_id
        first_seq = [int(t) for t in inputs["input_ids"][0].tolist() if pad_id is None or int(t) != int(pad_id)]
        bos_count = first_seq.count(bos_id)
        print(f"[transformers-sampler] Single-BOS check: len={len(first_seq)}, bos_id={bos_id}, bos_count={bos_count}", flush=True)
        if bos_count != 1:
            raise RuntimeError(f"Single-BOS invariant violated: bos_count={bos_count}")
        bos_checked = True
    inputs = {k: v.to(device) for k, v in inputs.items()}
    in_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            do_sample=True,
            temperature=float(cfg["temperature"]),
            top_p=float(cfg["top_p"]),
            num_return_sequences=n_samples,
            max_new_tokens=int(cfg["max_tokens"]),
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    gen_only = out_ids[:, in_len:]
    total_comp_tokens += int((gen_only != (tokenizer.pad_token_id or -1)).sum().item())
    decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
    for bi, (orig_i, row, msgs, _) in enumerate(chunk):
        cands = decoded[bi * n_samples : (bi + 1) * n_samples]
        results_by_idx[orig_i] = {
            "id": row["id"],
            "prompt": msgs,
            "completions": [[{"role": "assistant", "content": c}] for c in cands],
        }
    if (start // prompt_batch) % 5 == 0 or start + len(chunk) == len(indexed):
        el = time.monotonic() - t_gen0
        done = start + len(chunk)
        print(f"[transformers-sampler] {done}/{len(indexed)} prompts ({el:.1f}s, {done / max(el/60.0, 1e-6):.1f} prompts/min)", flush=True)

gen_s = round(time.monotonic() - t_gen0, 2)
out_path = Path(cfg["output_jsonl"])
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as fh:
    for i in range(len(rows)):
        fh.write(json.dumps(results_by_idx[i], ensure_ascii=False) + "\\n")

stats = {
    "backend": "transformers",
    "attn_impl": cfg["attn_impl"],
    "prompt_batch": prompt_batch,
    "seq_batch": prompt_batch * n_samples,
    "n_prompts": len(rows),
    "n_samples": n_samples,
    "total_completions": len(rows) * n_samples,
    "total_completion_tokens": total_comp_tokens,
    "load_s": load_s,
    "gen_s": gen_s,
    "prompts_per_min": round(len(rows) / max(gen_s / 60.0, 1e-6), 2),
    "completions_per_min": round((len(rows) * n_samples) / max(gen_s / 60.0, 1e-6), 2),
    "tok_per_s": round(total_comp_tokens / max(gen_s, 1e-6), 1),
    "bos_verified": True,
}
Path(cfg["stats_json"]).write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("[transformers-sampler] stats:", json.dumps(stats), flush=True)
'''
    helper_script.write_text(helper_code, encoding="utf-8")
    cfg_path = Path("/tmp/work/hf_sample_cfg.json")
    stats_path = Path("/tmp/work/hf_sample_stats.json")
    cfg_path.write_text(
        json.dumps(
            {
                "code_dir": str(_THIS_DIR),
                "model_dir": str(model_dir),
                "prompts_jsonl": str(prompts_jsonl),
                "output_jsonl": str(output_jsonl),
                "stats_json": str(stats_path),
                "n_samples": n_samples,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "seed": seed,
                "attn_impl": attn_impl,
                "target_seq_batch": target_seq_batch,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.run_cmd([sys.executable, "-u", str(helper_script), str(cfg_path)], check=True)
    return json.loads(stats_path.read_text(encoding="utf-8"))


def _find_latest_adapter_checkpoint(output_dir: Path) -> Path:
    """Return the highest-step PEFT checkpoint dir inside `output_dir` (or `output_dir` itself)."""
    candidates: list[tuple[int, Path]] = []
    if output_dir.is_dir():
        for child in output_dir.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-"):
                try:
                    step = int(child.name.split("-", 1)[1])
                except ValueError:
                    continue
                if (child / "adapter_model.safetensors").is_file() or (child / "adapter_model.bin").is_file():
                    candidates.append((step, child))
    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[-1][1]
    if (output_dir / "adapter_model.safetensors").is_file() or (output_dir / "adapter_model.bin").is_file():
        return output_dir
    raise FileNotFoundError(f"No PEFT adapter_model.safetensors found in {output_dir} or its checkpoint-* subdirs.")


def _rescore_predictions_both_granularities(
    *,
    preds_jsonl: Path,
    dataset_dir: Path,
    out_strict_json: Path,
    out_compound_json: Path,
    per_slice_dir: Path,
    prefix: str,
    eval_slices: tuple[str, ...] = EVAL_SLICES_ALL4,
) -> dict[str, Any]:
    """Split combined predictions JSONL into per-slice files and compute both strict & compound metrics."""
    from eval.run import aggregate_metrics, load_jsonl
    from reward.scorer import score_proxy_output

    preds = load_jsonl(preds_jsonl)
    gold_by_slice_id: dict[tuple[str, str], dict[str, Any]] = {}
    for sname in eval_slices:
        p = dataset_dir / f"{sname}.jsonl"
        if p.is_file():
            for row in load_jsonl(p):
                gold_by_slice_id[(sname, str(row["id"]))] = row

    per_slice_preds: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in preds:
        per_slice_preds[str(rec["slice"])].append(rec)

    per_slice_dir.mkdir(parents=True, exist_ok=True)
    written_slice_files: dict[str, str] = {}
    for sname, srows in per_slice_preds.items():
        sp = per_slice_dir / f"{prefix}_{sname}_preds.jsonl"
        with sp.open("w", encoding="utf-8") as fh:
            for r in srows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        written_slice_files[sname] = str(sp)

    summaries: dict[str, Any] = {}
    for gran, out_path in (("strict", out_strict_json), ("compound", out_compound_json)):
        all_rescored: list[dict[str, Any]] = []
        per_slice_metrics: dict[str, Any] = {}
        for sname in eval_slices:
            srows = per_slice_preds.get(sname, [])
            if not srows:
                continue
            s_rescored: list[dict[str, Any]] = []
            for rec in srows:
                gold = gold_by_slice_id.get((sname, str(rec["id"])))
                if gold is None:
                    s_rescored.append(rec)
                    continue
                bd = score_proxy_output(
                    gold["source_text"],
                    rec["model_output"],
                    gold["mentions"],
                    address_granularity=gran,  # type: ignore[arg-type]
                )
                r2 = dict(rec)
                r2["reward"] = bd.to_dict()
                s_rescored.append(r2)
            metrics = aggregate_metrics(s_rescored)
            metrics["raw_output_policy_violations"] = dict(collections.Counter(
                violation for rec in s_rescored for violation in rec.get("raw_output_policy_violations", [])
            ))
            if sname in ("round2-challenge", "round3-challenge", "round4-challenge"):
                by_template: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
                for rec in s_rescored:
                    by_template[str(rec["template"])].append(rec)
                metrics["by_template"] = {key: aggregate_metrics(rows) for key, rows in by_template.items()}
            per_slice_metrics[sname] = metrics
            all_rescored.extend(s_rescored)
        rep = {
            "address_granularity": gran,
            "overall": aggregate_metrics(all_rescored),
            "slices": per_slice_metrics,
        }
        out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        summaries[gran] = rep

    return {"written_slice_files": written_slice_files, "summaries": summaries}


def _upload_dir_to_private_repo(
    api: Any,
    *,
    repo_id: str,
    local_dir: Path,
    path_in_repo: str,
    commit_message: str,
    logger: _TeeLogger,
) -> None:
    _assert_private_staging_repo(api, repo_id)
    logger.log(f"Uploading {local_dir} -> hf://datasets/{repo_id}/{path_in_repo} (private=True verified)...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        commit_message=commit_message,
    )
    logger.log(f"Upload complete: {path_in_repo}")


def _run_container_smoke(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, snapshot_download

    work_dir = Path("/tmp/work")
    upload_dir = work_dir / "upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    Path("/tmp/work_tmp").mkdir(parents=True, exist_ok=True)
    logger = _TeeLogger(upload_dir / "run.log")
    api = HfApi()

    summary: dict[str, Any] = {
        "stage": "smoke",
        "run_id": args.run_id,
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "running",
        "timings_s": {},
    }
    t_all0 = time.monotonic()

    try:
        _assert_private_staging_repo(api, args.staging_repo)
        logger.log(f"=== Stage 2 Smoke Test ({args.run_id}) ===")
        logger.run_cmd(["nvidia-smi"], check=True)
        logger.run_cmd(["df", "-h", "/", "/tmp", "/dev/shm"], check=False)

        # 1. PyTorch + Attention (SDPA & FA2) + whitehalo doctor check
        t0 = time.monotonic()
        diag_script = "\n".join([
            "import json, torch, transformers, peft, trl",
            "cap = torch.cuda.get_device_capability(0)",
            "name = torch.cuda.get_device_name(0)",
            "vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)",
            "q = torch.randn(1, 4, 128, 64, device='cuda', dtype=torch.bfloat16)",
            "out = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)",
            "fa2_ok, fa2_err = False, None",
            "try:",
            "    from flash_attn import flash_attn_func",
            "    q2 = q.transpose(1, 2).contiguous()",
            "    _ = flash_attn_func(q2, q2, q2, causal=True)",
            "    fa2_ok = True",
            "except Exception as e:",
            "    fa2_err = f'{type(e).__name__}: {e}'",
            "print(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__, "
            "'peft': peft.__version__, 'trl': trl.__version__, 'gpu': name, 'cc': list(cap), "
            "'vram_gb': vram_gb, 'sdpa_ok': bool(torch.isfinite(out).all().item()), "
            "'fa2_ok': fa2_ok, 'fa2_err': fa2_err}))",
        ])
        diag_cmd = [sys.executable, "-c", diag_script]
        diag_out = subprocess.check_output(diag_cmd, text=True).strip().splitlines()[-1]
        summary["gpu_diag"] = json.loads(diag_out)
        logger.log(f"GPU diagnostics: {diag_out}")

        clean_env = {k: v for k, v in os.environ.items() if k not in ("UV_SYSTEM_PYTHON", "UV_BREAK_SYSTEM_PACKAGES")}
        clean_env["HALO_IN_CONTAINER"] = "1"
        clean_env["UV_CACHE_DIR"] = "/tmp/uv_vllm_cache"
        wh_rc = logger.run_cmd(["uvx", "whitehalo==1.3.0", "doctor"], env=clean_env, check=False)
        halo_rc = logger.run_cmd(["halo", "launch", "--list"], check=False)
        summary["whitehalo_doctor_rc"] = wh_rc
        summary["halo_launch_list_rc"] = halo_rc
        summary["timings_s"]["diagnostics_s"] = round(time.monotonic() - t0, 2)

        # 2. Download Stage 1 adapter + grpo_prompts_v1.jsonl
        t0 = time.monotonic()
        bundle_dir = work_dir / "bundle"
        logger.log(f"Downloading adapter & grpo_prompts_v1.jsonl from {args.staging_repo}...")
        snapshot_download(
            repo_id=args.staging_repo,
            repo_type="dataset",
            allow_patterns=["adapter/checkpoint-2540/**", "data/grpo_prompts_v1.jsonl"],
            local_dir=str(bundle_dir),
        )
        summary["timings_s"]["download_staging_s"] = round(time.monotonic() - t0, 2)
        logger.log(f"Downloaded staging bundle in {summary['timings_s']['download_staging_s']}s")

        # 3. Merge Stage 1 checkpoint-2540 -> BF16
        t0 = time.monotonic()
        merged_dir = work_dir / "sft-merged"
        logger.run_cmd(
            [
                sys.executable,
                "/workspace/scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir", str(bundle_dir / "adapter" / "checkpoint-2540"),
                "--output_dir", str(merged_dir),
                "--dtype", "bfloat16",
            ],
            cwd="/workspace",
            check=True,
        )
        summary["timings_s"]["merge_s"] = round(time.monotonic() - t0, 2)
        logger.log(f"Merged checkpoint-2540 in {summary['timings_s']['merge_s']}s")

        # 4. Select 16 balanced high-variance smoke prompts
        all_prompts = [
            json.loads(line)
            for line in (bundle_dir / "data" / "grpo_prompts_v1.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        smoke_prompts = select_grpo_prompts(all_prompts, args.n_prompts, smoke_balanced=True)
        smoke_prompts_path = work_dir / "smoke_prompts.jsonl"
        smoke_prompts_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in smoke_prompts) + "\n",
            encoding="utf-8",
        )
        logger.log(f"Prepared {len(smoke_prompts)} smoke prompts (buckets: {dict(collections.Counter(r.get('grpo_bucket') for r in smoke_prompts))})")

        # 5. Rollout sampling test (vLLM isolated venv first, automatic transformers fallback on failure)
        smoke_rollouts_path = work_dir / "smoke_rollouts.jsonl"
        sampler_stats: dict[str, Any] = {}
        if args.sampler_backend in ("auto", "vllm"):
            try:
                sampler_stats = _sample_rollouts_vllm_isolated(
                    logger=logger,
                    model_dir=merged_dir,
                    prompts_jsonl=smoke_prompts_path,
                    output_jsonl=smoke_rollouts_path,
                    n_samples=args.n_samples,
                    temperature=0.8,
                    top_p=0.95,
                    max_tokens=2048,
                    max_model_len=8192,
                    seed=0,
                    vllm_version=args.vllm_version,
                )
                summary["vllm_smoke_ok"] = True
            except Exception as exc:
                summary["vllm_smoke_ok"] = False
                summary["vllm_smoke_error"] = f"{type(exc).__name__}: {exc}"
                logger.log(f"vLLM isolated sampling failed: {exc}")
                if args.sampler_backend == "vllm":
                    raise
                logger.log("Falling back to length-bucketed batched transformers sampler...")
                sampler_stats = _sample_rollouts_transformers_batched(
                    logger=logger,
                    model_dir=merged_dir,
                    prompts_jsonl=smoke_prompts_path,
                    output_jsonl=smoke_rollouts_path,
                    n_samples=args.n_samples,
                    temperature=0.8,
                    top_p=0.95,
                    max_tokens=2048,
                    seed=0,
                    attn_impl=args.attn_impl,
                    target_seq_batch=64,
                )
        else:
            sampler_stats = _sample_rollouts_transformers_batched(
                logger=logger,
                model_dir=merged_dir,
                prompts_jsonl=smoke_prompts_path,
                output_jsonl=smoke_rollouts_path,
                n_samples=args.n_samples,
                temperature=0.8,
                top_p=0.95,
                max_tokens=2048,
                seed=0,
                attn_impl=args.attn_impl,
                target_seq_batch=64,
            )
        summary["sampler_stats"] = sampler_stats
        summary["timings_s"]["sampling_total_s"] = round(
            float(sampler_stats.get("install_s", 0.0)) + float(sampler_stats.get("load_s", 0.0)) + float(sampler_stats.get("gen_s", 0.0)),
            2,
        )

        # 6. Score smoke rollouts with reward/score_rollouts.py --address-granularity compound
        t0 = time.monotonic()
        smoke_scored_path = work_dir / "smoke_scored.jsonl"
        smoke_bd_path = upload_dir / "smoke_scored.breakdowns.jsonl"
        score_out = subprocess.check_output(
            [
                sys.executable,
                str(_THIS_DIR / "reward" / "score_rollouts.py"),
                "--gold", str(smoke_prompts_path),
                "--rollouts", str(smoke_rollouts_path),
                "--output", str(smoke_scored_path),
                "--breakdowns-out", str(smoke_bd_path),
                "--address-granularity", "compound",
            ],
            text=True,
        )
        score_stats = json.loads(score_out)
        summary["score_stats"] = score_stats
        summary["timings_s"]["score_s"] = round(time.monotonic() - t0, 2)
        logger.log(f"Smoke score stats: {json.dumps(score_stats)}")

        # 7. Ensure at least 12 non-tie groups exist for exact 4-step grad_accum=8 timing measurement
        scored_lines = [l for l in smoke_scored_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        grpo_smoke_input = work_dir / "smoke_grpo_train.jsonl"
        if scored_lines:
            padded_lines = list(scored_lines)
            while len(padded_lines) < 12:
                padded_lines.extend(scored_lines)
            padded_lines = padded_lines[: max(12, len(scored_lines))]
            grpo_smoke_input.write_text("\n".join(padded_lines) + "\n", encoding="utf-8")
            summary["smoke_grpo_synthetic_fallback"] = False
        else:
            # Extremely unlikely given 8 comma-inverted prompts; synthesize non-tie rewards solely for GPU step timing.
            raw_r = [json.loads(l) for l in smoke_rollouts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            synth = []
            for row in raw_r[:12]:
                n_c = len(row["completions"])
                synth.append({
                    "prompt": row["prompt"],
                    "completions": row["completions"],
                    "rewards": [1.0 if i == 0 else 0.25 for i in range(n_c)],
                })
            grpo_smoke_input.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in synth) + "\n", encoding="utf-8")
            summary["smoke_grpo_synthetic_fallback"] = True
            logger.log("WARNING: 0 real non-tie groups in 16 smoke prompts; using synthetic reward spread for 4-step GPU kernel timing only.")

        # 8. 4-step Offline GRPO smoke (kl_beta=0.02, attn_implementation=sdpa, generate_eval_examples=false)
        t0 = time.monotonic()
        smoke_yaml = _build_grpo_yaml(
            _THIS_DIR / "configs" / "offline_grpo_ministral3_8b.yaml",
            work_dir / "smoke_grpo.yaml",
            model_path=str(merged_dir),
            dataset_jsonl=str(grpo_smoke_input),
            output_dir=str(work_dir / "smoke-grpo-out"),
            kl_beta=args.kl_beta,
            attn_impl=args.attn_impl,
            test_size=0.15,
            max_steps=args.smoke_grpo_steps,
            eval_strategy="no",
            save_strategy="no",
            dataloader_num_workers=0,
        )
        logger.log(f"Running {args.smoke_grpo_steps}-step Offline GRPO smoke with attn={args.attn_impl}, kl_beta={args.kl_beta}...")
        logger.run_cmd(
            ["halo", "launch", "grpo/offline", str(smoke_yaml), "--nproc", "1"],
            cwd="/workspace",
            check=True,
        )
        grpo_total_s = round(time.monotonic() - t0, 2)
        summary["timings_s"]["grpo_smoke_total_s"] = grpo_total_s
        summary["timings_s"]["grpo_smoke_steps"] = int(args.smoke_grpo_steps)
        summary["timings_s"]["grpo_smoke_s_per_step_incl_overhead"] = round(grpo_total_s / max(args.smoke_grpo_steps, 1), 2)

        # Parse exact per-step training runtime from Halo trainer log lines if present
        log_text = (upload_dir / "run.log").read_text(encoding="utf-8", errors="ignore")
        import re
        m_rt = re.search(r"'train_runtime':\s*([0-9.]+)", log_text)
        if m_rt:
            tr_s = float(m_rt.group(1))
            summary["timings_s"]["grpo_train_runtime_s"] = round(tr_s, 2)
            summary["timings_s"]["grpo_s_per_step"] = round(tr_s / max(args.smoke_grpo_steps, 1), 2)

        summary["status"] = "completed"
        summary["total_elapsed_s"] = round(time.monotonic() - t_all0, 2)
        summary["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        logger.log(f"=== Smoke test COMPLETED in {summary['total_elapsed_s']}s ===")
        return 0
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
        summary["total_elapsed_s"] = round(time.monotonic() - t_all0, 2)
        summary["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        logger.log(f"SMOKE FAILED: {exc}\n{traceback.format_exc()}")
        return 1
    finally:
        (upload_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        try:
            _upload_dir_to_private_repo(
                api,
                repo_id=args.staging_repo,
                local_dir=upload_dir,
                path_in_repo=f"runs/{args.run_id}",
                commit_message=f"Stage 2 smoke artifacts ({args.run_id}, status={summary['status']})",
                logger=logger,
            )
        except Exception as up_exc:
            logger.log(f"ERROR uploading smoke artifacts: {up_exc}")
        logger.close()


def _run_round4_extra_evals(
    logger: Any, api: Any, args: argparse.Namespace, *, eval_out_dir: Path, dataset_dir: Path, round4_adapter: Path,
    round3_merged: Path, round1_merged: Path, round3_adapter: Path, upload_dir: Path,
) -> None:
    """Score Round 4 on the pack, then Round 1 and Round 3 on the slices their saved predictions lack.

    Round 3 merges in place onto Round 1, as the Round 3 job evaluated it; each pass uploads at once.
    """
    passes = (
        (["--model", str(round4_adapter), "--base-model", str(round3_merged)], PACK_SLICE, None),
        (["--model", str(round1_merged)], "round4-challenge", round3_adapter),
        (["--model", str(round1_merged)], PACK_SLICE, round3_adapter),
    )
    for model_args, slice_name, compare in passes:
        pack = slice_name == PACK_SLICE
        name = "stage2_r1_merged" if compare else "stage2_r4"
        cmd = [
            sys.executable, "-u", str(_THIS_DIR / "eval" / "run.py"), *model_args,
            "--backend", "transformers", "--slices", slice_name, "--dataset-dir", str(dataset_dir),
            "--data-seed", "0", "--gen-seeds", "0", "--temperature", "0.0", "--limit", "250",
            "--batch-size", str(PACK_BATCH_SIZE if pack else 32),
            "--max-new-tokens", str(PACK_MAX_NEW_TOKENS if pack else 2048),
            "--output-json", str(eval_out_dir / f"{name}_{slice_name}_eval_raw.json"),
            "--predictions-jsonl", str(eval_out_dir / f"{name}_{slice_name}_preds.jsonl"),
        ]
        if compare:
            cmd += ["--compare-adapter", str(compare),
                    "--compare-output-json", str(eval_out_dir / f"stage2_r3_{slice_name}_eval_raw.json"),
                    "--compare-predictions-jsonl", str(eval_out_dir / f"stage2_r3_{slice_name}_preds.jsonl")]
        logger.log(f"Round 4 extra evaluation: {name}{' + Round 3' if compare else ''} on {slice_name}")
        logger.run_cmd(cmd, cwd="/workspace", check=True)
        _upload_dir_to_private_repo(
            api, repo_id=args.staging_repo, local_dir=upload_dir, path_in_repo=f"runs/{args.run_id}",
            commit_message=f"Stage 2 Round 4 evaluation on {slice_name} ({args.run_id})", logger=logger,
        )


def _select_best_round5_checkpoint(
    logger: Any,
    api: Any,
    args: argparse.Namespace,
    *,
    grpo_out_dir: Path,
    round1_merged: Path,
    dataset_dir: Path,
    work_dir: Path,
    upload_dir: Path,
) -> Path:
    """Evaluate every saved Round 5 checkpoint on a quick regression + dev + T=0.8 degeneration suite and pick the best."""
    from eval.round2_review import load_gold, score_cases
    from eval.run import load_jsonl
    from proxy.parser import parse_proxy_output

    ckpts = sorted(
        [p for p in grpo_out_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-") and (p / "adapter_config.json").is_file()],
        key=lambda p: int(p.name.split("-")[1]),
    )
    if not ckpts:
        return _find_latest_adapter_checkpoint(grpo_out_dir)

    reg_dir = work_dir / "ckpt_reg_data"
    reg_dir.mkdir(parents=True, exist_ok=True)
    est_slices = ("heldout-biz-es", "adversarial-nonpii", "fresh", "ood-unstructured-es-en")
    est_pool: list[dict[str, Any]] = []
    for sname in est_slices:
        rows = load_jsonl(dataset_dir / f"{sname}.jsonl")[:50]
        (reg_dir / f"{sname}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        if sname in ("heldout-biz-es", "ood-unstructured-es-en"):
            est_pool.extend(rows)

    dev_path = dataset_dir / "messy-dev.jsonl"
    has_dev = dev_path.is_file()
    if has_dev:
        dev_rows = load_jsonl(dev_path)
        shutil.copy2(dev_path, reg_dir / "messy-dev.jsonl")
        est_pool.extend(dev_rows)
    long_docs = sorted(est_pool, key=lambda r: len(r["source_text"]), reverse=True)[:40]
    (reg_dir / "long-degen.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in long_docs) + "\n", encoding="utf-8")

    quick_slices = list(est_slices) + (["messy-dev"] if has_dev else [])
    gold = load_gold(reg_dir / f"{s}.jsonl" for s in quick_slices)

    candidates: list[tuple[str, int, Path | None]] = [("step-0-r1", 0, None)] + [
        (p.name, int(p.name.split("-")[1]), p) for p in ckpts
    ]
    curve: list[dict[str, Any]] = []
    ckpt_eval_dir = work_dir / "ckpt_evals"
    ckpt_eval_dir.mkdir(parents=True, exist_ok=True)

    for label, step, ckpt_path in candidates:
        t0 = time.monotonic()
        model_args = ["--model", str(ckpt_path), "--base-model", str(round1_merged)] if ckpt_path else ["--model", str(round1_merged)]
        preds_path = ckpt_eval_dir / f"{label}_quick_preds.jsonl"
        raw_path = ckpt_eval_dir / f"{label}_quick_raw.json"
        logger.run_cmd(
            [
                sys.executable, "-u", str(_THIS_DIR / "eval" / "run.py"), *model_args,
                "--backend", "transformers", "--slices", ",".join(quick_slices),
                "--dataset-dir", str(reg_dir), "--data-seed", "0", "--gen-seeds", "0",
                "--temperature", "0.0", "--batch-size", "32", "--limit", "200",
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
                "--temperature", "0.8", "--batch-size", "32", "--limit", "40",
                "--output-json", str(degen_raw_path), "--predictions-jsonl", str(degen_preds_path),
            ],
            cwd="/workspace", check=True,
        )

        scored = score_cases(load_jsonl(preds_path), gold)
        est_cases = [c for k, c in scored.items() if k[0] in est_slices]
        adv_cases = [c for k, c in scored.items() if k[0] == "adversarial-nonpii"]
        dev_cases = [c for k, c in scored.items() if k[0] == "messy-dev"]

        def _read(c: dict[str, Any], pref: str = "") -> bool:
            return bool(c[f"{pref}visible_leaked_mentions"] or c[f"{pref}leaked_structured_ids"])

        degen_rows = load_jsonl(degen_preds_path)
        degen_bad = sum(
            not (parse_proxy_output(r["model_output"]).valid_xml and parse_proxy_output(r["model_output"]).valid_json)
            for r in degen_rows
        )
        degen_rate = round(degen_bad / max(len(degen_rows), 1), 4)

        entry = {
            "label": label,
            "step": step,
            "est_n": len(est_cases),
            "est_leaks_before": sum(_read(c, "model_") for c in est_cases),
            "est_leaks_after": sum(_read(c) for c in est_cases),
            "est_blocked": sum(c["guard"]["blocked"] for c in est_cases),
            "est_clean": sum(c["clean_proxy"] for c in est_cases),
            "est_restored": sum(c["roundtrip_clean"] for c in est_cases),
            "adv_clean": sum(c["clean_proxy"] for c in adv_cases),
            "dev_n": len(dev_cases),
            "dev_leaks_before": sum(_read(c, "model_") for c in dev_cases),
            "dev_leaks_after": sum(_read(c) for c in dev_cases),
            "dev_blocked": sum(c["guard"]["blocked"] for c in dev_cases),
            "dev_clean": sum(c["clean_proxy"] for c in dev_cases),
            "dev_restored": sum(c["roundtrip_clean"] for c in dev_cases),
            "degen_t08_bad": degen_bad,
            "degen_t08_total": len(degen_rows),
            "degen_rate_t08": degen_rate,
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        curve.append(entry)
        logger.log(f"Checkpoint curve {label}: {json.dumps(entry)}")

    trained_entries = [e for e in curve if e["step"] > 0]
    best_entry = max(
        trained_entries,
        key=lambda e: (
            e["est_leaks_after"] == 0,
            e["adv_clean"] == 50,
            e["degen_rate_t08"] <= 0.05,
            -e["est_leaks_after"],
            -e["est_leaks_before"],
            -e["est_blocked"],
            e["est_clean"] + e["dev_clean"],
            -e["dev_leaks_after"],
            -e["degen_rate_t08"],
        ),
    )
    best_path = grpo_out_dir / best_entry["label"]
    (upload_dir / "checkpoint_curve.json").write_text(
        json.dumps({"selected": best_entry["label"], "curve": curve}, indent=2),
        encoding="utf-8",
    )
    logger.log(f"Selected best Round 5 checkpoint: {best_entry['label']} (from {len(trained_entries)} checkpoints)")
    _upload_dir_to_private_repo(
        api, repo_id=args.staging_repo, local_dir=upload_dir, path_in_repo=f"runs/{args.run_id}",
        commit_message=f"Stage 2 Round 5 checkpoint curve ({args.run_id}, best={best_entry['label']})", logger=logger,
    )
    return best_path


def _run_round5_extra_evals(
    logger: Any, api: Any, args: argparse.Namespace, *, eval_out_dir: Path, dataset_dir: Path, round5_adapter: Path,
    round1_merged: Path, upload_dir: Path,
) -> None:
    """Evaluate Round 5 on messy-dev and cliente-dificil pack, plus Round 1 on messy-dev."""
    passes: list[tuple[list[str], str, str, bool]] = [
        (["--model", str(round5_adapter), "--base-model", str(round1_merged)], PACK_SLICE, "stage2_r5", True),
    ]
    if (dataset_dir / "messy-dev.jsonl").is_file():
        passes.append((["--model", str(round5_adapter), "--base-model", str(round1_merged)], "messy-dev", "stage2_r5", False))
        passes.append((["--model", str(round1_merged)], "messy-dev", "stage2_r1_merged", False))
    for model_args, slice_name, name, is_pack in passes:
        cmd = [
            sys.executable, "-u", str(_THIS_DIR / "eval" / "run.py"), *model_args,
            "--backend", "transformers", "--slices", slice_name, "--dataset-dir", str(dataset_dir),
            "--data-seed", "0", "--gen-seeds", "0", "--temperature", "0.0", "--limit", "250",
            "--batch-size", str(PACK_BATCH_SIZE if is_pack else 32),
            "--max-new-tokens", str(PACK_MAX_NEW_TOKENS if is_pack else 2048),
            "--output-json", str(eval_out_dir / f"{name}_{slice_name}_eval_raw.json"),
            "--predictions-jsonl", str(eval_out_dir / f"{name}_{slice_name}_preds.jsonl"),
        ]
        logger.log(f"Round 5 extra evaluation: {name} on {slice_name}")
        logger.run_cmd(cmd, cwd="/workspace", check=True)
        _upload_dir_to_private_repo(
            api, repo_id=args.staging_repo, local_dir=upload_dir, path_in_repo=f"runs/{args.run_id}",
            commit_message=f"Stage 2 Round 5 evaluation on {slice_name} ({args.run_id})", logger=logger,
        )


def _run_container_grpo(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, snapshot_download

    work_dir = Path("/tmp/work")
    upload_dir = work_dir / "upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    Path("/tmp/work_tmp").mkdir(parents=True, exist_ok=True)
    logger = _TeeLogger(upload_dir / "run.log")
    api = HfApi()
    round_number = {"round1": 1, "round2": 2, "round3": 3, "round4": 4, "round5": 5}[args.container_stage]
    round2 = round_number >= 2  # Later rounds all train on top of the kept Round 1 adapter.
    round3 = round_number == 3
    round4 = round_number == 4  # Round 4 trains on Round 3 merged onto Round 1.
    round5 = round_number == 5  # Round 5 trains on Round 1 merged with frozen R4 reward + checkpoint selection.
    artifact_prefix = f"stage2_r{round_number}"
    baseline_prefix = "stage2_r1_merged" if round2 else "stage1_sft_merged"
    round1_adapter_path = "runs/stage2-r1/adapter"
    prompts_file = {1: "grpo_prompts_v1.jsonl", 2: "grpo_prompts_v2.jsonl", 3: "grpo_prompts_v3.jsonl",
                    4: "grpo_prompts_v4.jsonl", 5: "grpo_prompts_v5.jsonl"}[round_number]

    summary: dict[str, Any] = {
        "stage": args.container_stage,
        "staging_revision": args.staging_revision,
        "rollout_only": args.rollout_only,
        "eval_adapter": args.eval_adapter,
        "run_id": args.run_id,
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "running",
        "config": {
            "n_prompts": args.n_prompts,
            "n_samples": args.n_samples,
            "kl_beta": args.kl_beta,
            "attn_impl": args.attn_impl,
            "sampler_backend": args.sampler_backend,
            "paired_eval": args.paired_eval,
            "vllm_version": args.vllm_version,
        },
        "timings_s": {},
    }
    t_all0 = time.monotonic()

    try:
        _assert_private_staging_repo(api, args.staging_repo)
        logger.log(f"=== Stage 2 Offline GRPO Round {round_number} ({args.run_id}) ===")
        logger.run_cmd(["nvidia-smi"], check=True)
        logger.run_cmd(["df", "-h", "/", "/tmp", "/dev/shm"], check=False)

        # 1. Download staging bundle (adapter + all 5 synthetic datasets)
        t0 = time.monotonic()
        bundle_dir = work_dir / "bundle"
        snapshot_download(
            repo_id=args.staging_repo,
            repo_type="dataset",
            allow_patterns=["adapter/checkpoint-2540/**", "data/**"]
            + ([f"{round1_adapter_path}/**"] if round2 else [])
            + ([f"{ROUND3_ADAPTER_PATH}/**"] if round4 else [])
            + ([f"{args.eval_adapter}/**"] if args.eval_adapter else []),
            revision=args.staging_revision,
            local_dir=str(bundle_dir),
        )
        summary["timings_s"]["download_staging_s"] = round(time.monotonic() - t0, 2)
        logger.log(f"Downloaded staging bundle in {summary['timings_s']['download_staging_s']}s")

        # 2. Merge Stage 1 checkpoint-2540 -> BF16 on local NVMe
        t0 = time.monotonic()
        merged_dir = work_dir / "sft-merged"
        logger.run_cmd(
            [
                sys.executable,
                "/workspace/scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir", str(bundle_dir / "adapter" / "checkpoint-2540"),
                "--output_dir", str(merged_dir),
                "--dtype", "bfloat16",
            ],
            cwd="/workspace",
            check=True,
        )
        summary["timings_s"]["merge_s"] = round(time.monotonic() - t0, 2)
        logger.log(f"Merged Stage 1 checkpoint-2540 in {summary['timings_s']['merge_s']}s")
        if round2:
            t0 = time.monotonic()
            adapter = bundle_dir / round1_adapter_path
            config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
            last_base = Path(config["base_model_name_or_path"])
            if last_base != merged_dir:
                raise RuntimeError(f"Round 1 adapter expects {last_base}; rebuilt Stage 1 is {merged_dir}")
            merged_dir = work_dir / "round1-merged"
            logger.run_cmd(
                [sys.executable, "/workspace/scripts/after_training/merge_peft_adapters.py",
                 "--adapter_dir", str(adapter), "--output_dir", str(merged_dir), "--dtype", "bfloat16"],
                cwd="/workspace", check=True,
            )
            summary["timings_s"]["merge_round1_s"] = round(time.monotonic() - t0, 2)
        round1_merged_dir = merged_dir
        if round4:
            t0 = time.monotonic()
            adapter = bundle_dir / ROUND3_ADAPTER_PATH
            config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
            if Path(config["base_model_name_or_path"]) != round1_merged_dir:
                raise RuntimeError(f"Round 3 adapter expects {config['base_model_name_or_path']}; "
                                   f"rebuilt Round 1 is {round1_merged_dir}")
            merged_dir = work_dir / "round3-merged"
            logger.run_cmd(
                [sys.executable, "/workspace/scripts/after_training/merge_peft_adapters.py",
                 "--adapter_dir", str(adapter), "--output_dir", str(merged_dir), "--dtype", "bfloat16"],
                cwd="/workspace", check=True,
            )
            summary["timings_s"]["merge_round3_s"] = round(time.monotonic() - t0, 2)

        if args.eval_adapter:
            final_ckpt_dir = bundle_dir / args.eval_adapter
            config = json.loads((final_ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
            if Path(config["base_model_name_or_path"]) != merged_dir:
                raise RuntimeError(
                    f"{args.eval_adapter} expects {config['base_model_name_or_path']}; rebuilt base is {merged_dir}"
                )
            logger.log(f"Evaluation only: {args.eval_adapter} on the rebuilt base, no sampling or training")
        else:
            # 3. Select prompts (full 2,400 or deterministic priority subset)
            all_prompts = [
                json.loads(line)
                for line in (bundle_dir / "data" / prompts_file).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if round2:
                selected_prompts = select_round2_prompts(all_prompts, args.n_prompts)
            else:
                selected_prompts = select_grpo_prompts(all_prompts, args.n_prompts, smoke_balanced=False)
            prompts_path = work_dir / "r1_prompts.jsonl"
            prompts_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in selected_prompts) + "\n",
                encoding="utf-8",
            )
            bucket_counts = dict(collections.Counter(str(r.get("grpo_bucket") or "other") for r in selected_prompts))
            summary["prompt_selection"] = {"n_prompts": len(selected_prompts), "by_bucket": bucket_counts}
            logger.log(f"Selected {len(selected_prompts)} GRPO prompts: {bucket_counts}")

            # 4. Rollout sampling (n=8, T=0.8, top_p=0.95, bos_count==1 asserted)
            rollouts_path = work_dir / "r1_rollouts.jsonl"
            if args.sampler_backend in ("auto", "vllm"):
                try:
                    sampler_stats = _sample_rollouts_vllm_isolated(
                        logger=logger,
                        model_dir=merged_dir,
                        prompts_jsonl=prompts_path,
                        output_jsonl=rollouts_path,
                        n_samples=args.n_samples,
                        temperature=0.8,
                        top_p=0.95,
                        max_tokens=2048,
                        max_model_len=8192,
                        seed=args.seed,
                        vllm_version=args.vllm_version,
                    )
                except Exception as exc:
                    logger.log(f"vLLM sampling failed ({exc}); sampler_backend={args.sampler_backend}")
                    if args.sampler_backend == "vllm":
                        raise
                    sampler_stats = _sample_rollouts_transformers_batched(
                        logger=logger,
                        model_dir=merged_dir,
                        prompts_jsonl=prompts_path,
                        output_jsonl=rollouts_path,
                        n_samples=args.n_samples,
                        temperature=0.8,
                        top_p=0.95,
                        max_tokens=2048,
                        seed=args.seed,
                        attn_impl=args.attn_impl,
                        target_seq_batch=64,
                    )
            else:
                sampler_stats = _sample_rollouts_transformers_batched(
                    logger=logger,
                    model_dir=merged_dir,
                    prompts_jsonl=prompts_path,
                    output_jsonl=rollouts_path,
                    n_samples=args.n_samples,
                    temperature=0.8,
                    top_p=0.95,
                    max_tokens=2048,
                    seed=args.seed,
                    attn_impl=args.attn_impl,
                    target_seq_batch=64,
                )
            summary["sampler_stats"] = sampler_stats
            if round_number >= 3:
                shutil.copy2(rollouts_path, upload_dir / "rollouts.jsonl")
            summary["timings_s"]["sampling_total_s"] = round(
                float(sampler_stats.get("install_s", 0.0)) + float(sampler_stats.get("load_s", 0.0)) + float(sampler_stats.get("gen_s", 0.0)),
                2,
            )

            # 5. In-container CPU scoring via reward/score_rollouts.py --address-granularity compound
            t0 = time.monotonic()
            scored_path = work_dir / "r1_scored.jsonl"
            breakdowns_path = upload_dir / "r1_scored.breakdowns.jsonl"
            score_out = subprocess.check_output(
                [
                    sys.executable,
                    str(_THIS_DIR / "reward" / "score_rollouts.py"),
                    "--gold", str(prompts_path),
                    "--rollouts", str(rollouts_path),
                    "--output", str(scored_path),
                    "--breakdowns-out", str(breakdowns_path),
                    "--address-granularity", "compound",
                ] + (["--round4-policy", "--anchor-subperfect-ties"] if (round4 or round5)
                     else ["--round3-policy", "--anchor-subperfect-ties"] if round3
                     else ["--round2-policy", "--anchor-subperfect-ties"] if round2 else []),
                text=True,
            )
            score_stats = json.loads(score_out)
            buckets_by_id = {row["id"]: row.get("grpo_bucket", "other") for row in selected_prompts}
            variance_by_bucket = collections.defaultdict(collections.Counter)
            with breakdowns_path.open(encoding="utf-8") as file:
                for line in file:
                    record = json.loads(line)
                    bucket = buckets_by_id[record["id"]]
                    rewards = record["rewards"]
                    if not rewards:
                        raise RuntimeError(f"No sampled completions for {record['id']}")
                    summary_key = "kept"
                    if record["dropped_tie"]:
                        summary_key = "tied_perfect" if min(rewards) >= 0.9999 else "tied_subperfect"
                    variance_by_bucket[bucket][summary_key] += 1
                    if record.get("gold_anchor_added"):
                        variance_by_bucket[bucket]["gold_anchored"] += 1
            score_stats["variance_by_bucket"] = {key: dict(value) for key, value in variance_by_bucket.items()}
            # Compute per-group reward variance diagnostics
            kept_stds: list[float] = []
            with scored_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rw = json.loads(line)["rewards"]
                        if len(rw) >= 2:
                            kept_stds.append(statistics.pstdev(rw))
            score_stats["tie_drop_rate"] = round(
                score_stats["dropped_tie_groups"] / max(score_stats["input_groups"], 1), 4
            )
            score_stats["mean_kept_group_reward_std"] = round(statistics.mean(kept_stds), 4) if kept_stds else 0.0
            score_stats["median_kept_group_reward_std"] = round(statistics.median(kept_stds), 4) if kept_stds else 0.0
            summary["score_stats"] = score_stats
            summary["timings_s"]["score_s"] = round(time.monotonic() - t0, 2)
            (upload_dir / "rollout_stats.json").write_text(
                json.dumps({"sampler_stats": sampler_stats, "score_stats": score_stats, "prompt_selection": summary["prompt_selection"]}, indent=2),
                encoding="utf-8",
            )
            logger.log(f"Rollout scoring stats: {json.dumps(score_stats)}")

            if args.rollout_only:
                summary["status"] = "completed_rollout_only"
                summary["total_elapsed_s"] = round(time.monotonic() - t_all0, 2)
                summary["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                return 0
            if int(score_stats["kept_groups"]) < 100:
                raise RuntimeError(
                    f"Aborting Round {round_number}: only {score_stats['kept_groups']} non-tie groups kept (< 100 minimum)."
                )
            if args.max_train_groups is not None and score_stats["kept_groups"] > args.max_train_groups:
                # Training time grows with kept groups; the cap keeps the run inside its timeout.
                with breakdowns_path.open(encoding="utf-8") as file:
                    sidecar = [json.loads(line) for line in file]
                chosen = select_train_groups(sidecar, buckets_by_id, args.max_train_groups)
                kept_ids = [record["id"] for record in sidecar if not record["dropped_tie"]]
                scored_rows = scored_path.read_text(encoding="utf-8").splitlines()
                scored_path.write_text("\n".join(scored_rows[index] for index in chosen) + "\n", encoding="utf-8")
                score_stats["train_groups"] = len(chosen)
                score_stats["train_groups_by_bucket"] = dict(collections.Counter(buckets_by_id[kept_ids[i]] for i in chosen))
                summary["score_stats"] = score_stats
                (upload_dir / "rollout_stats.json").write_text(
                    json.dumps({"sampler_stats": sampler_stats, "score_stats": score_stats,
                                "prompt_selection": summary["prompt_selection"]}, indent=2),
                    encoding="utf-8",
                )
                logger.log(f"Capped training to {len(chosen)} of {score_stats['kept_groups']} kept groups")

            # Persist rollout stats early before training begins
            _upload_dir_to_private_repo(
                api,
                repo_id=args.staging_repo,
                local_dir=upload_dir,
                path_in_repo=f"runs/{args.run_id}",
                commit_message=f"Stage 2 Round {round_number} rollout & scoring stats ({args.run_id})",
                logger=logger,
            )

            # 6. 1 Round Halo 1.3.0 Offline GRPO (kl_beta=0.02, 1 epoch, generate_eval_examples=false)
            t0 = time.monotonic()
            grpo_out_dir = work_dir / "grpo-r1-ckpt"
            r1_yaml = _build_grpo_yaml(
                _THIS_DIR / "configs" / "offline_grpo_ministral3_8b.yaml",
                work_dir / "r1_grpo.yaml",
                model_path=str(merged_dir),
                dataset_jsonl=str(scored_path),
                output_dir=str(grpo_out_dir),
                kl_beta=args.kl_beta,
                attn_impl=args.attn_impl,
                test_size=0.05,
                num_train_epochs=1.0,
                eval_strategy="steps",
                eval_steps=args.grpo_eval_steps,
                save_strategy="steps",
                save_steps=args.grpo_save_steps,
                save_total_limit=10 if round5 else 2,
                dataloader_num_workers=0,
                seed=args.seed if args.seed else 42,
            )
            shutil.copy2(r1_yaml, upload_dir / "r1_grpo_resolved.yaml")
            logger.log(f"Starting Offline GRPO Round {round_number} (kept_groups={score_stats['kept_groups']}, kl_beta={args.kl_beta}, seed={args.seed}, attn={args.attn_impl})...")
            logger.run_cmd(
                ["halo", "launch", "grpo/offline", str(r1_yaml), "--nproc", "1"],
                cwd="/workspace",
                check=True,
            )
            summary["timings_s"]["grpo_train_s"] = round(time.monotonic() - t0, 2)

            if round5:
                t_sel = time.monotonic()
                final_ckpt_dir = _select_best_round5_checkpoint(
                    logger, api, args,
                    grpo_out_dir=grpo_out_dir,
                    round1_merged=round1_merged_dir,
                    dataset_dir=bundle_dir / "data",
                    work_dir=work_dir,
                    upload_dir=upload_dir,
                )
                summary["timings_s"]["ckpt_select_s"] = round(time.monotonic() - t_sel, 2)
            else:
                final_ckpt_dir = _find_latest_adapter_checkpoint(grpo_out_dir)
            summary["final_checkpoint_name"] = final_ckpt_dir.name
            logger.log(f"Offline GRPO completed in {summary['timings_s']['grpo_train_s']}s; final adapter: {final_ckpt_dir}")

            # Copy adapter files into upload_dir/adapter and upload immediately (before eval!)
            adapter_out = upload_dir / "adapter"
            if adapter_out.exists():
                shutil.rmtree(adapter_out)
            shutil.copytree(final_ckpt_dir, adapter_out)
            # Write manifest noting base checkpoint provenance
            (adapter_out / "stage2_provenance.json").write_text(
                json.dumps(
                    {
                        "run_id": args.run_id,
                        "stage1_base_adapter": "adapter/checkpoint-2540",
                        "round1_adapter": round1_adapter_path if round2 else None,
                        "round3_adapter": ROUND3_ADAPTER_PATH if round4 else None,
                        "staging_revision": args.staging_revision,
                        "base_model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                        "final_checkpoint_name": final_ckpt_dir.name,
                        "kl_beta": args.kl_beta,
                        "kept_groups": score_stats["kept_groups"],
                        "note": "LoRA adapter trained on top of BF16-merged "
                        + ("Round 3 (itself on Round 1)" if round4 else "Round 1" if round2 else "Stage 1") + ".",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            _upload_dir_to_private_repo(
                api,
                repo_id=args.staging_repo,
                local_dir=adapter_out,
                path_in_repo=f"runs/{args.run_id}/adapter",
                commit_message=f"Stage 2 Round 1 trained LoRA adapter ({args.run_id}/{final_ckpt_dir.name})",
                logger=logger,
            )

        # 7. In-container evaluation on ALL 4 held-out slices (250/150/250/200, batch_size=32, greedy seed=0) + 20 general check
        t0 = time.monotonic()
        eval_out_dir = upload_dir / "eval"
        eval_out_dir.mkdir(parents=True, exist_ok=True)
        dataset_dir = bundle_dir / "data"
        eval_slices = EVAL_SLICES_ALL4 + (("round2-challenge", "round3-challenge", "round4-challenge") if (round4 or round5)
                                          else ("round2-challenge", "round3-challenge") if round3
                                          else ("round2-challenge",) if round2 else ())
        slices_arg = ",".join(eval_slices)
        gen_check_json = eval_out_dir / f"{artifact_prefix}_general_check.json"

        if args.paired_eval:
            s1_json = eval_out_dir / f"{baseline_prefix}_eval_raw.json"
            s1_preds = eval_out_dir / f"{baseline_prefix}_all4_preds.jsonl"
            s2_json = eval_out_dir / f"{artifact_prefix}_eval_raw.json"
            s2_preds = eval_out_dir / f"{artifact_prefix}_all4_preds.jsonl"
            eval_cmd = [
                sys.executable, "-u", str(_THIS_DIR / "eval" / "run.py"),
                "--model", str(merged_dir),
                "--backend", "transformers",
                "--slices", slices_arg,
                "--dataset-dir", str(dataset_dir),
                "--data-seed", "0",
                "--gen-seeds", "0",
                "--temperature", "0.0",
                "--batch-size", "32",
                "--limit", "250",
                "--output-json", str(s1_json),
                "--predictions-jsonl", str(s1_preds),
                "--compare-adapter", str(final_ckpt_dir),
                "--compare-output-json", str(s2_json),
                "--compare-predictions-jsonl", str(s2_preds),
                "--general-check-json", str(gen_check_json),
            ]
        else:
            s2_json = eval_out_dir / f"{artifact_prefix}_eval_raw.json"
            s2_preds = eval_out_dir / f"{artifact_prefix}_all4_preds.jsonl"
            eval_cmd = [
                sys.executable, "-u", str(_THIS_DIR / "eval" / "run.py"),
                "--model", str(final_ckpt_dir),
                "--base-model", str(merged_dir),
                "--backend", "transformers",
                "--slices", slices_arg,
                "--dataset-dir", str(dataset_dir),
                "--data-seed", "0",
                "--gen-seeds", "0",
                "--temperature", "0.0",
                "--batch-size", "32",
                "--limit", "250",
                "--output-json", str(s2_json),
                "--predictions-jsonl", str(s2_preds),
                "--general-check-json", str(gen_check_json),
            ]

        logger.log(f"Running evaluation on {slices_arg}, paired={args.paired_eval}, plus general capability check")
        logger.run_cmd(eval_cmd, cwd="/workspace", check=True)
        summary["timings_s"]["eval_s"] = round(time.monotonic() - t0, 2)

        # Split per-slice prediction files & compute strict + compound metrics
        s2_rescored = _rescore_predictions_both_granularities(
            preds_jsonl=s2_preds,
            dataset_dir=dataset_dir,
            out_strict_json=eval_out_dir / f"{artifact_prefix}_eval_strict.json",
            out_compound_json=eval_out_dir / f"{artifact_prefix}_eval_compound.json",
            per_slice_dir=eval_out_dir,
            prefix=artifact_prefix,
            eval_slices=eval_slices,
        )
        summary["eval_stage2_strict_overall"] = s2_rescored["summaries"]["strict"]["overall"]
        summary["eval_stage2_compound_overall"] = s2_rescored["summaries"]["compound"]["overall"]
        summary["eval_stage2_compound_slices"] = {
            k: {m: v[m] for m in ("n", "mean_reward", "clean_proxy_rate", "zero_leak_rate", "hard_id_leak_rate", "mean_coref_f1", "vault_valid_rate", "roundtrip_clean_rate") if m in v}
            for k, v in s2_rescored["summaries"]["compound"]["slices"].items()
        }
        if args.paired_eval:
            s1_rescored = _rescore_predictions_both_granularities(
                preds_jsonl=s1_preds,
                dataset_dir=dataset_dir,
                out_strict_json=eval_out_dir / f"{baseline_prefix}_eval_strict.json",
                out_compound_json=eval_out_dir / f"{baseline_prefix}_eval_compound.json",
                per_slice_dir=eval_out_dir,
                prefix=baseline_prefix,
                eval_slices=eval_slices,
            )
            summary["eval_stage1_compound_overall"] = s1_rescored["summaries"]["compound"]["overall"]

        if gen_check_json.is_file():
            gc = json.loads(gen_check_json.read_text(encoding="utf-8"))
            summary["general_check"] = {
                "n": gc["n"],
                "spurious_tag_count": gc["spurious_tag_count"],
                "spurious_any_count": gc["spurious_any_count"],
                "non_empty_count": gc["non_empty_count"],
                "objective_passed": gc["objective_passed"],
                "objective_total": gc["objective_total"],
            }

        if round4:
            _run_round4_extra_evals(
                logger, api, args, eval_out_dir=eval_out_dir, dataset_dir=dataset_dir, round4_adapter=final_ckpt_dir,
                round3_merged=merged_dir, round1_merged=round1_merged_dir,
                round3_adapter=bundle_dir / ROUND3_ADAPTER_PATH, upload_dir=upload_dir,
            )
            summary["timings_s"]["eval_s"] = round(time.monotonic() - t0, 2)
        elif round5:
            _run_round5_extra_evals(
                logger, api, args, eval_out_dir=eval_out_dir, dataset_dir=dataset_dir, round5_adapter=final_ckpt_dir,
                round1_merged=round1_merged_dir, upload_dir=upload_dir,
            )
            summary["timings_s"]["eval_s"] = round(time.monotonic() - t0, 2)
        elif round2:
            from eval.round2_review import CLEAN_GAIN_SLICES, ROUND3_CLEAN_GAIN_SLICES, load_gold, review, score_cases
            from eval.run import load_jsonl
            general = json.loads(gen_check_json.read_text(encoding="utf-8"))
            gold = load_gold(dataset_dir / f"{name}.jsonl" for name in eval_slices)
            decision = review(
                score_cases(load_jsonl(s1_preds), gold), score_cases(load_jsonl(s2_preds), gold), general,
                slices=eval_slices, clean_gain_slices=ROUND3_CLEAN_GAIN_SLICES if round3 else CLEAN_GAIN_SLICES,
            )
            review_name = "round3_review" if round3 else "round2_review"
            summary[review_name] = decision
            (eval_out_dir / f"{review_name}.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

        summary["status"] = "completed"
        summary["total_elapsed_s"] = round(time.monotonic() - t_all0, 2)
        summary["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        logger.log(f"=== Stage 2 Round {round_number} COMPLETED in {summary['total_elapsed_s']}s ===")
        return 0
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
        summary["total_elapsed_s"] = round(time.monotonic() - t_all0, 2)
        summary["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        logger.log(f"ROUND 1 FAILED: {exc}\n{traceback.format_exc()}")
        return 1
    finally:
        (upload_dir / f"{artifact_prefix}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        try:
            _upload_dir_to_private_repo(
                api,
                repo_id=args.staging_repo,
                local_dir=upload_dir,
                path_in_repo=f"runs/{args.run_id}",
                commit_message=f"Stage 2 Round {round_number} final artifacts ({args.run_id}, status={summary['status']})",
                logger=logger,
            )
        except Exception as up_exc:
            logger.log(f"ERROR uploading Round 1 artifacts: {up_exc}")
        logger.close()


# ---------------------------------------------------------------------------
# Local submission (live HF Jobs API with strict preflight gates)
# ---------------------------------------------------------------------------

def submit_hf_job(spec: dict[str, Any], *, token: str | None = None) -> dict[str, Any]:
    """Verify HF auth/canPay/hardware/private-repo and submit the job via `HfApi.run_job`."""
    from huggingface_hub import HfApi, get_token

    hf_token = token or os.environ.get("HF_TOKEN") or get_token()
    if not hf_token:
        raise RuntimeError("HF_TOKEN not found; source keys.env or run `hf auth login`.")

    api = HfApi(token=hf_token)
    who = api.whoami()
    if who.get("name") != spec["namespace"]:
        raise RuntimeError(
            f"Authenticated HF user is {who.get('name')!r}, expected namespace {spec['namespace']!r}."
        )
    if not who.get("canPay", False):
        raise RuntimeError(
            f"HF account {who.get('name')!r} reports canPay=False; refusing to submit paid HF Job."
        )

    # Verify private staging repo exists and is private=True
    _assert_private_staging_repo(api, spec["staging_repo"])

    # Verify hardware flavor exists and matches expected hourly rate (within 1%)
    hw_list = api.list_jobs_hardware()
    matched = [h for h in hw_list if h.name == spec["flavor"]]
    if not matched:
        raise RuntimeError(f"Hardware flavor {spec['flavor']!r} not available in `hf jobs hardware`.")
    live_hourly = float(matched[0].unit_cost_usd) * 60.0
    if abs(live_hourly - float(spec["budget"]["hourly_rate_usd"])) > 0.05:
        raise RuntimeError(
            f"Live hourly rate for {spec['flavor']!r} is ${live_hourly:.4f}/hr, "
            f"expected ${spec['budget']['hourly_rate_usd']:.4f}/hr."
        )

    job = api.run_job(
        image=spec["image"],
        command=spec["command"],
        env=spec["env"],
        secrets={"HF_TOKEN": hf_token},
        flavor=spec["flavor"],
        timeout=int(spec["timeout_seconds"]),
        labels=spec["labels"],
        namespace=spec["namespace"],
    )
    return {
        "job_id": job.id,
        "url": getattr(job, "url", f"https://huggingface.co/jobs/{spec['namespace']}/{job.id}"),
        "namespace": spec["namespace"],
        "flavor": spec["flavor"],
        "image": spec["image"],
        "timeout_seconds": int(spec["timeout_seconds"]),
        "budget": spec["budget"],
        "stage": spec["stage"],
        "run_id": spec["run_id"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Budget-capped Hugging Face Jobs launcher & container runner for Halo 1.3.0 Stage 2 Offline GRPO."
    )
    parser.add_argument("--stage", choices=("smoke", "round1", "round2", "round3", "round4", "round5"), default=None,
                        help="Local launch stage")
    parser.add_argument("--container-stage", choices=("smoke", "round1", "round2", "round3", "round4", "round5"), default=None,
                        help="In-container execution mode")
    parser.add_argument("--staging-revision", help="Exact private HF staging dataset commit")
    parser.add_argument("--rollout-only", action="store_true", help="Sample and score Rounds 2 to 4, then exit before training")
    parser.add_argument("--max-train-groups", type=int, default=None,
                        help="Train on at most this many kept groups, proportionally per bucket")
    parser.add_argument("--eval-adapter", default=None,
                        help="Staging-repo adapter path to evaluate against Round 1, with no sampling or training")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved HF Jobs spec without submitting ($0)")
    parser.add_argument("--namespace", type=str, default=DEFAULT_NAMESPACE)
    parser.add_argument("--staging-repo", type=str, default=DEFAULT_STAGING_REPO)
    parser.add_argument("--flavor", type=str, default=DEFAULT_FLAVOR)
    parser.add_argument("--image", type=str, default=BLACKWELL_IMAGE_TAG)
    parser.add_argument("--hourly-rate-usd", type=float, default=DEFAULT_HOURLY_RATE_USD)
    parser.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD)
    parser.add_argument("--prior-spend-usd", type=float, default=0.0)
    parser.add_argument("--reserve-margin-usd", type=float, default=DEFAULT_RESERVE_MARGIN_USD)
    parser.add_argument("--timeout-seconds", type=int, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--n-prompts", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--kl-beta", type=float, default=DEFAULT_KL_BETA)
    parser.add_argument("--attn-impl", type=str, default=DEFAULT_ATTN_IMPL)
    parser.add_argument("--sampler-backend", choices=("auto", "vllm", "transformers"), default="auto")
    parser.add_argument("--paired-eval", action="store_true")
    parser.add_argument("--smoke-grpo-steps", type=int, default=4)
    parser.add_argument("--grpo-eval-steps", type=int, default=100)
    parser.add_argument("--grpo-save-steps", type=int, default=200)
    parser.add_argument("--vllm-version", type=str, default=DEFAULT_VLLM_VERSION)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.container_stage == "smoke":
        args.n_prompts = int(args.n_prompts or 16)
        args.n_samples = int(args.n_samples or 4)
        args.run_id = args.run_id or "smoke-rtx6000"
        return _run_container_smoke(args)
    if args.container_stage in ("round1", "round2", "round3", "round4", "round5"):
        later_round = args.container_stage in ("round2", "round3", "round4", "round5")
        if later_round and not args.staging_revision:
            parser.error("Rounds 2 to 5 require --staging-revision")
        if args.eval_adapter and (args.container_stage not in ("round2", "round3", "round5") or args.rollout_only):
            parser.error("--eval-adapter is available for Rounds 2, 3 and 5 and excludes --rollout-only")
        default_prompts = {"round1": 2400, "round2": 128 if args.rollout_only else 2500,
                           "round3": 144 if args.rollout_only else LATER_ROUND_POOL_SIZE,
                           "round4": 144 if args.rollout_only else LATER_ROUND_POOL_SIZE,
                           "round5": 144 if args.rollout_only else LATER_ROUND_POOL_SIZE}[args.container_stage]
        args.n_prompts = int(args.n_prompts or default_prompts)
        args.n_samples = int(args.n_samples or 8)
        args.run_id = args.run_id or ({"round1": "stage2-r1", "round2": "stage2-r2", "round3": "stage2-r3",
                                       "round4": "stage2-r4", "round5": "stage2-r5"}[args.container_stage]
                                      + ("-eval" if args.eval_adapter else ""))
        if args.container_stage in ("round2", "round3") and not args.rollout_only:
            args.paired_eval = True
        return _run_container_grpo(args)

    if not args.stage:
        parser.error("Specify --stage smoke|round1 (or --container-stage inside HF Jobs).")

    spec = build_hf_job_spec(
        stage=args.stage,
        namespace=args.namespace,
        staging_repo=args.staging_repo,
        flavor=args.flavor,
        image=args.image,
        hourly_rate_usd=args.hourly_rate_usd,
        max_budget_usd=args.max_budget_usd,
        prior_spend_usd=args.prior_spend_usd,
        reserve_margin_usd=args.reserve_margin_usd,
        timeout_seconds=args.timeout_seconds,
        run_id=args.run_id,
        n_prompts=args.n_prompts,
        n_samples=args.n_samples,
        kl_beta=args.kl_beta,
        attn_impl=args.attn_impl,
        sampler_backend=args.sampler_backend,
        paired_eval=args.paired_eval,
        smoke_grpo_steps=args.smoke_grpo_steps,
        grpo_eval_steps=args.grpo_eval_steps,
        grpo_save_steps=args.grpo_save_steps,
        vllm_version=args.vllm_version,
        staging_revision=args.staging_revision,
        rollout_only=args.rollout_only,
        max_train_groups=args.max_train_groups,
        eval_adapter=args.eval_adapter,
        seed=args.seed,
    )
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return 0

    if args.stage in ("round2", "round3", "round4", "round5") and not args.staging_revision:
        parser.error("Round 2 to 5 submissions require an exact --staging-revision")
    submitted = submit_hf_job(spec)
    print(json.dumps(submitted, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
