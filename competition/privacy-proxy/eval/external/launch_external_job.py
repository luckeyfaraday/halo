#!/usr/bin/env python3
"""Stage external datasets + current proxy/eval/reward code and launch 3-seed external eval on HF Jobs.

Runs both:
  1. galerna/galerna-anon-1.0-8b (merged BF16 R5-s2)
  2. mistralai/Ministral-3-8B-Instruct-2512-BF16 (base model)

on all three external datasets (`meddocan_test`, `mapa_es`, `spanish_business_pii_bench`),
3 seeds (`0,1,2`), `T=0.2`, in a single HF Job on `galerna-admin` (`rtx-pro-6000`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data")) / "external"
STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
CODE_PREFIX = "code-external-eval"
DATA_PREFIX = "data-external-eval"
RUN_PREFIX = "runs/external-eval"

RUNNER_SCRIPT = r'''
import json, os, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

token = os.environ["HF_TOKEN"]
api = HfApi(token=token)
work = Path("/tmp/external-eval")
work.mkdir(parents=True, exist_ok=True)

t0 = time.time()
print("[job] Downloading staged code and external datasets...", flush=True)
dl = Path(snapshot_download(
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    allow_patterns=["code-external-eval/**", "data-external-eval/**"],
    token=token,
))
code_dir = dl / "code-external-eval"
data_dir = dl / "data-external-eval"
env = dict(os.environ)
env["PYTHONPATH"] = str(code_dir)

slices = "meddocan_test,mapa_es,spanish_business_pii_bench"

# 1. Run 3-seed eval on merged Galerna Anon 1.0 8B (R5-s2)
out_final = work / "eval-final"
cmd_final = [
    sys.executable, str(code_dir / "eval" / "run_multiseed.py"),
    "--model", "galerna/galerna-anon-1.0-8b",
    "--dataset-dir", str(data_dir),
    "--slices", slices,
    "--gen-seeds", "0,1,2",
    "--temperature", "0.2",
    "--batch-size", "16",
    "--max-new-tokens", "3584",
    "--output-dir", str(out_final),
]
print("[job] Running 3-seed external eval on galerna/galerna-anon-1.0-8b (R5-s2)...", flush=True)
t_f0 = time.time()
subprocess.run(cmd_final, env=env, check=True)
t_f = round(time.time() - t_f0, 1)
print(f"[job] Final model external eval done in {t_f}s", flush=True)

api.upload_folder(
    folder_path=str(out_final),
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    path_in_repo="runs/external-eval/final",
    commit_message="Upload external 3-seed eval results for R5-s2",
)

# 2. Run 3-seed eval on unmodified base Ministral-3-8B-Instruct-2512-BF16
out_base = work / "eval-base"
cmd_base = [
    sys.executable, str(code_dir / "eval" / "run_multiseed.py"),
    "--model", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "--dataset-dir", str(data_dir),
    "--slices", slices,
    "--gen-seeds", "0,1,2",
    "--temperature", "0.2",
    "--batch-size", "16",
    "--max-new-tokens", "3584",
    "--output-dir", str(out_base),
]
print("[job] Running 3-seed external eval on mistralai/Ministral-3-8B-Instruct-2512-BF16...", flush=True)
t_b0 = time.time()
subprocess.run(cmd_base, env=env, check=True)
t_b = round(time.time() - t_b0, 1)
print(f"[job] Base model external eval done in {t_b}s", flush=True)

api.upload_folder(
    folder_path=str(out_base),
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    path_in_repo="runs/external-eval/base",
    commit_message="Upload external 3-seed eval results for base Ministral-3-8B",
)

meta = {
    "final_eval_s": t_f,
    "base_eval_s": t_b,
    "total_job_s": round(time.time() - t0, 1),
    "slices": slices.split(","),
    "gen_seeds": [0, 1, 2],
    "temperature": 0.2,
    "batch_size": 16,
    "max_new_tokens": 3584,
}
meta_path = work / "job_meta.json"
meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
api.upload_file(
    path_or_fileobj=str(meta_path),
    path_in_repo="runs/external-eval/job_meta.json",
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    commit_message="Upload external 3-seed eval job metadata",
)
print("[job] ALL DONE:", json.dumps(meta), flush=True)
'''


def main() -> int:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)

    ops: list[CommitOperationAdd] = []
    for sub in ("eval", "proxy", "reward", "datagen"):
        for p in sorted((ROOT / sub).rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            rel = p.relative_to(ROOT)
            ops.append(CommitOperationAdd(path_in_repo=f"{CODE_PREFIX}/{rel}", path_or_fileobj=str(p)))
    ops.append(CommitOperationAdd(path_in_repo=f"{CODE_PREFIX}/__init__.py", path_or_fileobj=str(ROOT / "__init__.py")))
    ops.append(CommitOperationAdd(path_in_repo=f"{CODE_PREFIX}/run_job.py", path_or_fileobj=RUNNER_SCRIPT.encode("utf-8")))

    for name in ("meddocan_test.jsonl", "mapa_es.jsonl", "spanish_business_pii_bench.jsonl"):
        dp = DATA_DIR / name
        if not dp.is_file():
            raise FileNotFoundError(f"Missing converted external dataset {dp}; run prepare_external.py first.")
        ops.append(CommitOperationAdd(path_in_repo=f"{DATA_PREFIX}/{name}", path_or_fileobj=str(dp)))

    api.create_commit(
        repo_id=STAGING_REPO,
        repo_type="dataset",
        operations=ops,
        commit_message="Stage external 3-seed eval code + datasets (meddocan, mapa, spanish-business-pii-bench)",
    )
    print(f"Staged {len(ops)} files to {STAGING_REPO} ({CODE_PREFIX}/ and {DATA_PREFIX}/)")

    cmd = [
        "bash", "-lc",
        "python3 -c \"import os; from huggingface_hub import hf_hub_download; "
        "p = hf_hub_download('galerna-admin/halo-privacy-proxy-stage2-work', 'code-external-eval/run_job.py', repo_type='dataset', token=os.environ['HF_TOKEN']); "
        "exec(compile(open(p).read(), p, 'exec'))\"",
    ]
    job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=cmd,
        flavor="rtx-pro-6000",
        namespace="galerna-admin",
        timeout=14400,
        secrets={"HF_TOKEN": token},
        env={"HF_HUB_DISABLE_XET": "1"},
    )
    info = {
        "job_id": job.id,
        "url": getattr(job, "url", f"https://huggingface.co/jobs/galerna-admin/{job.id}"),
        "flavor": "rtx-pro-6000",
        "timeout": 14400,
    }
    out_meta = DATA_DIR / "external-eval-job.json"
    out_meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("LAUNCHED HF JOB:", json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
