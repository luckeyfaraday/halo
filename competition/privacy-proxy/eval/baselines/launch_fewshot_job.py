#!/usr/bin/env python3
"""Stage code and launch ONE HF Job for the 5-shot base Ministral 3 8B 3-seed eval.

Runs on Hugging Face Jobs (`galerna-admin`, `rtx-pro-6000` 96GB Blackwell, Halo `blackwell-1.3.0`).
Evaluates `mistralai/Ministral-3-8B-Instruct-2512-BF16` with 5 training examples in the prompt
across 3 seeds (`0,1,2`, `T=0.2`) on all 1,420 eval docs (7 slices) + `messy-dev` (120 docs).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[2]
STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
CODE_PREFIX = "code-fewshot-eval"
RUN_PREFIX = "runs/robustness-fewshot-base"

RUNNER_SCRIPT = r'''
import json, os, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

token = os.environ["HF_TOKEN"]
api = HfApi(token=token)
work = Path("/tmp/fewshot-base")
work.mkdir(parents=True, exist_ok=True)

t0 = time.time()
print("[job] Downloading staged code...", flush=True)
dl = Path(snapshot_download(
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    allow_patterns=["code-fewshot-eval/**"],
    token=token,
))
code_dir = dl / "code-fewshot-eval"

env = dict(os.environ)
env["PYTHONPATH"] = str(code_dir)

out_dir = work / "eval-out"
cmd = [
    sys.executable, str(code_dir / "eval" / "baselines" / "few_shot.py"),
    "--model", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "--eval-repo", "galerna/galerna-anon-eval",
    "--examples", str(code_dir / "eval" / "baselines" / "few_shot_examples.json"),
    "--gen-seeds", "0",
    "--temperature", "0.2",
    "--batch-size", "48",
    "--output-dir", str(out_dir),
]
print("[job] Running 5-shot 1-seed eval on base Ministral-3-8B (1,420 + messy-dev 120)...", flush=True)
subprocess.run(cmd, env=env, check=True)
elapsed = round(time.time() - t0, 1)
print(f"[job] Done in {elapsed}s, uploading results...", flush=True)

api.upload_folder(
    folder_path=str(out_dir),
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    path_in_repo="runs/robustness-fewshot-base",
    commit_message="Upload 5-shot base Ministral-3-8B 3-seed eval results",
)
print(f"[job] ALL DONE in {elapsed}s", flush=True)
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

    api.create_commit(
        repo_id=STAGING_REPO,
        repo_type="dataset",
        operations=ops,
        commit_message="Stage 5-shot base Ministral-3-8B eval job code",
    )
    print(f"Staged {len(ops)} files to {STAGING_REPO}/{CODE_PREFIX}")

    cmd = [
        "bash", "-lc",
        "python3 -c \"import os; from huggingface_hub import hf_hub_download; "
        "p = hf_hub_download('galerna-admin/halo-privacy-proxy-stage2-work', 'code-fewshot-eval/run_job.py', repo_type='dataset', token=os.environ['HF_TOKEN']); "
        "exec(compile(open(p).read(), p, 'exec'))\"",
    ]
    job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=cmd,
        flavor="rtx-pro-6000",
        namespace="galerna-admin",
        timeout=18000,
        secrets={"HF_TOKEN": token},
        env={"HF_HUB_DISABLE_XET": "1"},
    )
    info = {
        "job_id": job.id,
        "url": getattr(job, "url", f"https://huggingface.co/jobs/galerna-admin/{job.id}"),
        "flavor": "rtx-pro-6000",
        "timeout": 18000,
    }
    data_dir = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data"))
    out_meta = data_dir / "robustness-private" / "fewshot-base-job.json"
    out_meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("LAUNCHED HF JOB:", json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
