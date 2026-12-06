#!/usr/bin/env python3
"""Launch ONE small GPU HF Job (`l4x1`, ~3-5 min, ~$0.05) to run all 3 neural PII tool baselines
(GLiNER, OpenMed, Anonimizador GLiNER+rules) on the 1,420 eval docs + `messy-dev` (120 docs).

The private human-written stress pack (30 texts) is NEVER uploaded to HF.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[2]
PF_SRC = (
    Path(os.environ.get("PRIVACY_FILTER_SRC", Path.home() / "home_ai" / "projects" / "privacy-filter" / "src"))
    / "privacy_filter"
)
STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
CODE_PREFIX = "code-tools-gpu-eval"

RUNNER_SCRIPT = r'''
import json, os, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

token = os.environ["HF_TOKEN"]
api = HfApi(token=token)
t0 = time.time()

dl = Path(snapshot_download(
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    allow_patterns=["code-tools-gpu-eval/**"],
    token=token,
))
code_dir = dl / "code-tools-gpu-eval"
sys.path.insert(0, str(code_dir))
sys.path.insert(0, str(code_dir / "pf_src"))

eval_dir = Path(snapshot_download(
    repo_id="galerna/galerna-anon-eval",
    repo_type="dataset",
    allow_patterns=["*.jsonl"],
    token=token,
))

import torch
from eval.baselines.linking_analysis import analyze_linking
from eval.round2_review import ROUND5_SLICES, load_gold, score_cases
from eval.run import AnonimizadorBaseline, GLiNERBaseline, OpenMedBaseline, load_jsonl
from eval.run_multiseed import _summarize_scored

eval_slices = list(ROUND5_SLICES)
all_slices = eval_slices + ["messy-dev"]
slices_data = {sl: load_jsonl(eval_dir / f"{sl}.jsonl") for sl in all_slices}
gold = load_gold([eval_dir / f"{sl}.jsonl" for sl in all_slices])

out_dir = Path("/tmp/tools-gpu-out")
out_dir.mkdir(parents=True, exist_ok=True)

def run_one(tname, label, tool, load_s):
    def run_slice(rows, sl):
        recs = []
        ts = time.perf_counter()
        for r in rows:
            out = tool(r)
            recs.append({"id": str(r["id"]), "slice": sl, "raw_output": out, "model_output": out})
        dt = round(time.perf_counter() - ts, 2)
        print(f"[tools-job:{tname}] {sl}: {len(rows)} docs in {dt}s", flush=True)
        return recs, dt

    eval_recs = []
    eval_s = 0.0
    for sl in eval_slices:
        recs, dt = run_slice(slices_data[sl], sl)
        eval_recs.extend(recs)
        eval_s += dt
    messy_recs, messy_s = run_slice(slices_data["messy-dev"], "messy-dev")

    scored_eval = score_cases(eval_recs, gold)
    summary_eval = _summarize_scored(scored_eval, eval_slices)
    scored_messy = score_cases(messy_recs, gold)
    summary_messy = _summarize_scored(scored_messy, ["messy-dev"])

    result = {
        "tool": tname,
        "label": label,
        "load_s": load_s,
        "eval_1420": {
            "elapsed_s": round(eval_s, 2),
            **summary_eval,
            "linking_raw": analyze_linking(eval_recs, gold, apply_proxy=False),
            "linking_pipeline": analyze_linking(eval_recs, gold, apply_proxy=True, scored_cases=scored_eval),
        },
        "messy_dev": {
            "elapsed_s": round(messy_s, 2),
            **summary_messy["by_slice"]["messy-dev"],
            "linking_raw": analyze_linking(messy_recs, gold, apply_proxy=False),
            "linking_pipeline": analyze_linking(messy_recs, gold, apply_proxy=True, scored_cases=scored_messy),
        },
    }
    p = out_dir / f"tool_{tname}.json"
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    preds_path = out_dir / f"preds_{tname}.jsonl"
    with preds_path.open("w", encoding="utf-8") as fh:
        for rec in eval_recs + messy_recs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    api.upload_file(
        path_or_fileobj=str(p),
        path_in_repo=f"runs/robustness-tools-gpu-v2/tool_{tname}.json",
        repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
        repo_type="dataset",
        commit_message=f"Upload {tname} GPU baseline results (current proxy)",
    )
    api.upload_file(
        path_or_fileobj=str(preds_path),
        path_in_repo=f"runs/robustness-tools-gpu-v2/preds_{tname}.jsonl",
        repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
        repo_type="dataset",
        commit_message=f"Upload {tname} raw predictions (1,420 + messy-dev)",
    )
    print(
        f"[DONE {tname}] eval clean={summary_eval['overall']['clean_proxy_rate']}% "
        f"rt={summary_eval['overall']['roundtrip_clean_rate']}% "
        f"leaks={summary_eval['overall']['leaks_before_guard']}/{summary_eval['overall']['leaks_after_guard']} "
        f"blocked={summary_eval['overall']['blocked']} | "
        f"messy-dev clean={summary_messy['by_slice']['messy-dev']['clean_proxy_rate']}%",
        flush=True,
    )

mode = sys.argv[1] if len(sys.argv) > 1 else "all"

if mode in ("all", "openmed"):
    # 1. OpenMed (runs on native transformers 5.x)
    tl = time.perf_counter()
    om = OpenMedBaseline(
        model_name="OpenMed/privacy-filter-multilingual",
        privacy_filter_src=str(code_dir / "pf_src"),
        o_bias=0.0,
        local_files_only=False,
        dtype="bfloat16",
        device="cuda",
    )
    run_one("openmed", "OpenMed (privacy-filter-multilingual)", om, round(time.perf_counter() - tl, 2))
    del om
    torch.cuda.empty_cache()

if mode in ("all", "gliner_anon"):
    # 2. Standalone GLiNER (runs on transformers 4.x + upgraded protobuf)
    tl = time.perf_counter()
    gl = GLiNERBaseline(
        model_name="urchade/gliner_multi_pii-v1",
        threshold=0.45,
        chunk_chars=900,
        local_files_only=False,
        device="cuda",
    )
    run_one("gliner", "GLiNER (urchade/gliner_multi_pii-v1)", gl, round(time.perf_counter() - tl, 2))
    del gl
    torch.cuda.empty_cache()

    # 3. Anonimizador (real privacy-filter GLiNER + rules + default_config.yaml)
    tl = time.perf_counter()
    an = AnonimizadorBaseline(
        privacy_filter_src=str(code_dir / "pf_src"),
        device="cuda",
        local_files_only=False,
    )
    run_one("anonimizador", "Anonimizador (GLiNER + rules, default_config.yaml)", an, round(time.perf_counter() - tl, 2))
    del an
    torch.cuda.empty_cache()

print(f"[tools-job:{mode}] DONE in {round(time.time() - t0, 1)}s", flush=True)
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

    # Stage core privacy_filter package (excluding web/datagen/finetune/gliner_ft)
    skip_dirs = {"web", "datagen", "finetune", "gliner_ft", "__pycache__"}
    for p in sorted(PF_SRC.rglob("*")):
        if not p.is_file() or p.suffix == ".pyc" or any(part in skip_dirs for part in p.relative_to(PF_SRC).parts):
            continue
        rel = p.relative_to(PF_SRC)
        ops.append(CommitOperationAdd(path_in_repo=f"{CODE_PREFIX}/pf_src/privacy_filter/{rel}", path_or_fileobj=str(p)))

    ops.append(CommitOperationAdd(path_in_repo=f"{CODE_PREFIX}/run_job.py", path_or_fileobj=RUNNER_SCRIPT.encode("utf-8")))

    api.create_commit(
        repo_id=STAGING_REPO,
        repo_type="dataset",
        operations=ops,
        commit_message="Stage OpenMed + GLiNER + Anonimizador GPU baseline job",
    )
    print(f"Staged {len(ops)} files to {STAGING_REPO}/{CODE_PREFIX}")

    cmd = [
        "bash", "-lc",
        "python3 -c \"import os, sys; from huggingface_hub import hf_hub_download; "
        "p = hf_hub_download('galerna-admin/halo-privacy-proxy-stage2-work', 'code-tools-gpu-eval/run_job.py', repo_type='dataset', token=os.environ['HF_TOKEN']); "
        "sys.argv = [p, 'openmed']; exec(compile(open(p).read(), p, 'exec'))\" && "
        "pip install -q --no-deps gliner==0.2.30 && "
        "pip install -q -U 'transformers>=4.48,<5.0' sentencepiece pyyaml protobuf && "
        "python3 -c \"import os, sys; from huggingface_hub import hf_hub_download; "
        "p = hf_hub_download('galerna-admin/halo-privacy-proxy-stage2-work', 'code-tools-gpu-eval/run_job.py', repo_type='dataset', token=os.environ['HF_TOKEN']); "
        "sys.argv = [p, 'gliner_anon']; exec(compile(open(p).read(), p, 'exec'))\"",
    ]
    job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        command=cmd,
        flavor="a10g-small",
        namespace="galerna-admin",
        timeout=3600,
        secrets={"HF_TOKEN": token},
        env={"HF_HUB_DISABLE_XET": "1"},
    )
    info = {
        "job_id": job.id,
        "url": getattr(job, "url", f"https://huggingface.co/jobs/galerna-admin/{job.id}"),
        "flavor": "a10g-small",
        "timeout": 3600,
    }
    data_dir = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data"))
    (data_dir / "robustness-private" / "tools-gpu-job.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    print("LAUNCHED TOOLS GPU HF JOB:", json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
