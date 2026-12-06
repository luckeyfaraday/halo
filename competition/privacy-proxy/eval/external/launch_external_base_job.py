#!/usr/bin/env python3
"""Launch a 1-seed (`--gen-seeds 0`, T=0.2) external eval HF Job for base Ministral-3-8B-Instruct-2512-BF16.

Reuses the already-staged code (`code-external-eval/`) and external datasets (`data-external-eval/`)
in `galerna-admin/halo-privacy-proxy-stage2-work` and uploads outputs to `runs/external-eval/base`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

DATA_DIR = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data")) / "external"
STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
CODE_PREFIX = "code-external-eval"

RUNNER_SCRIPT = r'''
import json, os, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

token = os.environ["HF_TOKEN"]
api = HfApi(token=token)
work = Path("/tmp/external-eval-base")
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
out_base = work / "eval-base"
cmd_base = [
    sys.executable, str(code_dir / "eval" / "run_multiseed.py"),
    "--model", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "--dataset-dir", str(data_dir),
    "--slices", slices,
    "--gen-seeds", "0",
    "--temperature", "0.2",
    "--batch-size", "16",
    "--max-new-tokens", "3584",
    "--output-dir", str(out_base),
]
print("[job] Running 1-seed external eval on mistralai/Ministral-3-8B-Instruct-2512-BF16...", flush=True)
t_b0 = time.time()
subprocess.run(cmd_base, env=env, check=True)
t_b = round(time.time() - t_b0, 1)
print(f"[job] Base model 1-seed external eval done in {t_b}s", flush=True)

api.upload_folder(
    folder_path=str(out_base),
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    path_in_repo="runs/external-eval/base",
    commit_message="Upload external 1-seed eval results for base Ministral-3-8B",
)

meta = {
    "base_eval_s": t_b,
    "total_job_s": round(time.time() - t0, 1),
    "slices": slices.split(","),
    "gen_seeds": [0],
    "temperature": 0.2,
    "batch_size": 16,
    "max_new_tokens": 3584,
}
meta_path = work / "base_job_meta.json"
meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
api.upload_file(
    path_or_fileobj=str(meta_path),
    path_in_repo="runs/external-eval/base_job_meta.json",
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    commit_message="Upload base 1-seed external eval job metadata",
)
print("[job] ALL DONE:", json.dumps(meta), flush=True)
'''


def main() -> int:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)

    api.create_commit(
        repo_id=STAGING_REPO,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(
                path_in_repo=f"{CODE_PREFIX}/run_base_job.py",
                path_or_fileobj=RUNNER_SCRIPT.encode("utf-8"),
            )
        ],
        commit_message="Stage 1-seed base external eval runner script",
    )

    cmd = [
        "bash", "-lc",
        "python3 -c \"import os; from huggingface_hub import hf_hub_download; "
        "p = hf_hub_download('galerna-admin/halo-privacy-proxy-stage2-work', 'code-external-eval/run_base_job.py', repo_type='dataset', token=os.environ['HF_TOKEN']); "
        "exec(compile(open(p).read(), p, 'exec'))\"",
    ]
    job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=cmd,
        flavor="rtx-pro-6000",
        namespace="galerna-admin",
        timeout=7200,
        secrets={"HF_TOKEN": token},
        env={"HF_HUB_DISABLE_XET": "1"},
    )
    info = {
        "job_id": job.id,
        "url": getattr(job, "url", f"https://huggingface.co/jobs/galerna-admin/{job.id}"),
        "flavor": "rtx-pro-6000",
        "timeout": 7200,
    }
    out_meta = DATA_DIR / "external-eval-base-job.json"
    out_meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("LAUNCHED BASE HF JOB:", json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
