#!/usr/bin/env python3
"""Stage current proxy/eval/reward code and launch the final 3-seed eval + BF16 merge HF Job.

Runs on Hugging Face Jobs (`galerna-admin`, `rtx-pro-6000` 96GB Blackwell, Halo `blackwell-1.3.0`).
Merges R5-s2 adapter chain in GPU VRAM (zero local disk usage), pushes merged BF16 weights to
private `galerna/galerna-anon-1.0-8b`, and runs 3-seed evaluation (`gen-seeds 0,1,2`, `T=0.2`)
on both the merged final model and unmodified `mistralai/Ministral-3-8B-Instruct-2512-BF16`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

ROOT = Path(__file__).resolve().parents[1]
STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
CODE_PREFIX = "code-final-eval"
MODEL_REPO = "galerna/galerna-anon-1.0-8b"
EVAL_REPO = "galerna/galerna-anon-eval"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
RUN_PREFIX = "runs/final-multiseed-eval"

RUNNER_SCRIPT = r'''
import json, os, shutil, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

token = os.environ["HF_TOKEN"]
api = HfApi(token=token)
work = Path("/tmp/final-eval")
work.mkdir(parents=True, exist_ok=True)

t0 = time.time()
print("[job] Downloading staged code...", flush=True)
dl = Path(snapshot_download(
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    allow_patterns=["code-final-eval/**"],
    token=token,
))
code_dir = dl / "code-final-eval"
sys.path.insert(0, str(code_dir))

# 1. Load & merge R5-s2 adapter chain on GPU, save merged BF16 locally, push to private galerna/galerna-anon-1.0-8b
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from eval.run import load_and_merge_peft_adapter

print("[job] Downloading R5-s2 adapter chain from galerna/galerna-anon-1.0-8b...", flush=True)
model_dl = Path(snapshot_download(repo_id="galerna/galerna-anon-1.0-8b", repo_type="model", token=token))
chain_path = model_dl / "adapter_chain.json"
merged_dir = work / "merged-bf16"

if chain_path.is_file():
    chain = json.loads(chain_path.read_text(encoding="utf-8"))
    base_id = chain["base_model"]
    print(f"[job] Merging {len(chain['adapters'])} adapters onto {base_id}...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
    for idx, rel in enumerate(chain["adapters"], 1):
        adir = str(model_dl / rel)
        model, nt, nc = load_and_merge_peft_adapter(model, adir, torch)
        print(f"[job]   merged {idx}/{len(chain['adapters'])}: {rel} ({nt} tensors, {nc} copied)", flush=True)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(base_id)

    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    # Preserve model card & processor_config.json from staged repo
    if (model_dl / "README.md").is_file():
        shutil.copy2(model_dl / "README.md", merged_dir / "README.md")
    for ad in reversed(chain["adapters"]):
        pc = model_dl / ad / "processor_config.json"
        if pc.is_file():
            shutil.copy2(pc, merged_dir / "processor_config.json")
            break
    print("[job] Pushing merged BF16 weights to private galerna/galerna-anon-1.0-8b...", flush=True)
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id="galerna/galerna-anon-1.0-8b",
        repo_type="model",
        delete_patterns=["adapters/*", "adapter_chain.json"],
        commit_message="Upload merged BF16 weights for final pick R5-s2 (private)",
    )
    info = api.repo_info("galerna/galerna-anon-1.0-8b", repo_type="model")
    assert info.private is True, "SECURITY: model repo is not private!"
    print(f"[job] Merged BF16 pushed (private={info.private}) in {time.time() - t0:.1f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    eval_model_arg = str(merged_dir)
else:
    print("[job] Model repo already merged BF16; evaluating directly.", flush=True)
    eval_model_arg = str(model_dl)

# 2. Run 3-seed eval on merged final model (R5-s2) with current nickname-linking proxy
env = dict(os.environ)
env["PYTHONPATH"] = str(code_dir)

out_final = work / "eval-final"
cmd_final = [
    sys.executable, str(code_dir / "eval" / "run_multiseed.py"),
    "--model", eval_model_arg,
    "--eval-repo", "galerna/galerna-anon-eval",
    "--gen-seeds", "0,1,2",
    "--temperature", "0.2",
    "--batch-size", "32",
    "--general-check",
    "--output-dir", str(out_final),
]
print("[job] Running 3-seed eval on R5-s2...", flush=True)
t_f0 = time.time()
subprocess.run(cmd_final, env=env, check=True)
t_f = round(time.time() - t_f0, 1)
print(f"[job] Final model 3-seed eval done in {t_f}s", flush=True)

# Upload final results immediately so progress is persisted even before base finishes
api.upload_folder(
    folder_path=str(out_final),
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    path_in_repo="runs/final-multiseed-eval/final",
    commit_message="Upload final R5-s2 3-seed eval results",
)

# 3. Run 3-seed eval on unmodified base model in the same job
out_base = work / "eval-base"
cmd_base = [
    sys.executable, str(code_dir / "eval" / "run_multiseed.py"),
    "--model", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "--eval-repo", "galerna/galerna-anon-eval",
    "--gen-seeds", "0,1,2",
    "--temperature", "0.2",
    "--batch-size", "32",
    "--general-check",
    "--output-dir", str(out_base),
]
print("[job] Running 3-seed eval on base Ministral-3-8B-Instruct-2512-BF16...", flush=True)
t_b0 = time.time()
subprocess.run(cmd_base, env=env, check=True)
t_b = round(time.time() - t_b0, 1)
print(f"[job] Base model 3-seed eval done in {t_b}s", flush=True)

api.upload_folder(
    folder_path=str(out_base),
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    path_in_repo="runs/final-multiseed-eval/base",
    commit_message="Upload base Ministral-3-8B 3-seed eval results",
)

meta = {
    "final_eval_s": t_f,
    "base_eval_s": t_b,
    "total_job_s": round(time.time() - t0, 1),
    "merged_bf16_pushed": True,
}
meta_path = work / "job_meta.json"
meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
api.upload_file(
    path_or_fileobj=str(meta_path),
    path_in_repo="runs/final-multiseed-eval/job_meta.json",
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    commit_message="Upload final 3-seed eval job metadata",
)
print("[job] ALL DONE:", json.dumps(meta), flush=True)
'''


def main() -> int:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)

    # 1. Stage lightweight Python code (eval/, proxy/, reward/, datagen/) to private staging repo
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
        commit_message="Stage final eval + BF16 merge job code (with nickname-linking proxy)",
    )
    print(f"Staged {len(ops)} files to {STAGING_REPO}/{CODE_PREFIX}")

    # 2. Launch HF Job on galerna-admin 1x rtx-pro-6000 (3h timeout, Halo blackwell-1.3.0)
    cmd = [
        "bash", "-lc",
        "python3 -c \"import os; from huggingface_hub import hf_hub_download; "
        "p = hf_hub_download('galerna-admin/halo-privacy-proxy-stage2-work', 'code-final-eval/run_job.py', repo_type='dataset', token=os.environ['HF_TOKEN']); "
        "exec(compile(open(p).read(), p, 'exec'))\"",
    ]
    job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=cmd,
        flavor="rtx-pro-6000",
        namespace="galerna-admin",
        timeout=10800,
        secrets={"HF_TOKEN": token},
        env={"HF_HUB_DISABLE_XET": "1"},
    )
    info = {"job_id": job.id, "url": getattr(job, "url", f"https://huggingface.co/jobs/galerna-admin/{job.id}"), "flavor": "rtx-pro-6000", "timeout": 10800}
    out_meta = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data")) / "round5" / "final-multiseed-job.json"
    out_meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("LAUNCHED HF JOB:", json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
