#!/usr/bin/env python3
"""Stage proxy/eval code and launch the GGUF parity check HF Job.

Runs on Hugging Face Jobs (`galerna-admin`, `l4x1`, `ghcr.io/ggml-org/llama.cpp:full-cuda`).
- Verifies chat template and tokenization parity vs `transformers` AutoTokenizer on 20 prompts.
- Serves each quant (Q8_0, Q5_K_M, Q4_K_M) from private `galerna/galerna-anon-1.0-8b-GGUF`
  with `llama-server` (T=0.2, top_p=0.95, seed=0, matching `final_multiseed`).
- Evaluates 200 held-out docs from `galerna/galerna-anon-eval` (balanced across all 7 slices)
  through `prepare_proxy_output` + `guard_outbound` + `score_cases`.
- Compares against BF16 predictions from `final-multiseed-eval` on the exact same 200 docs.
- Measures single-stream and batched tokens/s from `llama-server` timings.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
CODE_PREFIX = "code-gguf-parity"
PRIVACY_PROXY_ROOT = Path(__file__).resolve().parents[1]

RUNNER_SCRIPT = r'''#!/usr/bin/env python3
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

t0 = time.time()


def log(msg: str) -> None:
    print(f"[gguf-parity +{time.time() - t0:6.1f}s] {msg}", flush=True)


def find_tool(name: str) -> str:
    p = shutil.which(name)
    if p:
        return p
    for base in ("/app", "/usr/local/bin", "/usr/bin"):
        cand = Path(base) / name
        if cand.is_file():
            return str(cand)
    for cand in Path("/app").rglob(name):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(f"Could not find tool {name}")


def ensure_pkg(pkg: str, import_name: str | None = None) -> None:
    mod = import_name or pkg
    try:
        __import__(mod)
        return
    except ImportError:
        pass
    log(f"Installing missing Python package: {pkg}")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], capture_output=True, text=True)
    if r.returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", pkg], check=True)


log("Ensuring transformers>=5.0.0 and huggingface_hub...")
r_tf = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers>=5.0.0", "huggingface_hub"],
    capture_output=True, text=True,
)
if r_tf.returncode != 0:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "--upgrade", "transformers>=5.0.0", "huggingface_hub"],
        check=True,
    )
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

token = os.environ["HF_TOKEN"]
api = HfApi(token=token)
work = Path("/tmp/gguf-parity")
work.mkdir(parents=True, exist_ok=True)

llama_server = find_tool("llama-server")
log(f"Using llama-server: {llama_server}")

# 1. Download staged proxy/eval/reward code
log("Downloading staged proxy/eval/reward code...")
dl_code = Path(snapshot_download(
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    allow_patterns=["code-gguf-parity/**"],
    token=token,
))
code_dir = dl_code / "code-gguf-parity"
sys.path.insert(0, str(code_dir))

from eval.round2_review import ROUND5_SLICES, load_gold, score_cases
from eval.run import load_jsonl, render_prompt_for_eval
from proxy.grounding import prepare_proxy_output
from proxy.prompts import PRIVACY_PROXY_SYSTEM_PROMPT, build_messages

# 2. Download eval dataset (galerna/galerna-anon-eval) and select deterministic 200-doc mix
log("Downloading galerna/galerna-anon-eval...")
eval_dir = Path(snapshot_download(
    repo_id="galerna/galerna-anon-eval",
    repo_type="dataset",
    allow_patterns=["*.jsonl"],
    token=token,
))

SLICE_QUOTAS: dict[str, int] = {
    "heldout-biz-es": 40,
    "adversarial-nonpii": 20,
    "fresh": 30,
    "ood-unstructured-es-en": 30,
    "round2-challenge": 25,
    "round3-challenge": 30,
    "round4-challenge": 25,
}
assert sum(SLICE_QUOTAS.values()) == 200

selected_rows: list[tuple[str, dict[str, Any]]] = []
selected_keys: set[tuple[str, str]] = set()
gold_paths: list[Path] = []
rng = random.Random(2026)

for sl in ROUND5_SLICES:
    p = eval_dir / f"{sl}.jsonl"
    gold_paths.append(p)
    rows = load_jsonl(p)
    rows_sorted = sorted(rows, key=lambda r: str(r["id"]))
    q = SLICE_QUOTAS[sl]
    picked = rng.sample(rows_sorted, q) if len(rows_sorted) > q else rows_sorted
    for r in picked:
        selected_rows.append((sl, r))
        selected_keys.add((sl, str(r["id"])))

gold = load_gold(gold_paths)
log(f"Selected {len(selected_rows)} held-out docs across {len(SLICE_QUOTAS)} slices: {SLICE_QUOTAS}")


def summarize_scored(cases: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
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
        mean_rw = statistics.mean(float(c["total_reward"]) for c in items)
        return {
            "n": n,
            "clean_proxy": clean,
            "clean_proxy_rate": round(100.0 * clean / n, 2),
            "roundtrip_clean": restored,
            "roundtrip_clean_rate": round(100.0 * restored / n, 2),
            "leaks_before_guard": leaks_before,
            "leaks_after_guard": leaks_after,
            "unsourced_vault": unsourced,
            "blocked": blocked,
            "coref_collisions": collisions,
            "type_mismatches": type_mm,
            "mean_reward": round(mean_rw, 4),
        }

    all_items = list(cases.values())
    by_slice = {s: _agg([v for (sl, _), v in cases.items() if sl == s]) for s in ROUND5_SLICES}
    return {"overall": _agg(all_items), "by_slice": by_slice}


# 3. Compute exact BF16 baseline on the same 200 docs from final-multiseed-eval
log("Loading BF16 predictions from runs/final-multiseed-eval/final/preds_seed{0,1,2}.jsonl...")
bf16_seeds: dict[str, dict[str, Any]] = {}
for seed in (0, 1, 2):
    pred_file = hf_hub_download(
        repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
        filename=f"runs/final-multiseed-eval/final/preds_seed{seed}.jsonl",
        repo_type="dataset",
        token=token,
    )
    recs = [r for r in load_jsonl(Path(pred_file)) if (str(r["slice"]), str(r["id"])) in selected_keys]
    assert len(recs) == 200, f"Expected 200 BF16 recs for seed {seed}, got {len(recs)}"
    scored = score_cases(recs, gold)
    bf16_seeds[f"seed{seed}"] = summarize_scored(scored)

bf16_seed0 = bf16_seeds["seed0"]
log(f"BF16 (seed0, n=200): {json.dumps(bf16_seed0['overall'])}")

# 4. Load HF tokenizer (only tokenizer files, no weights) for 20-prompt tokenization parity check
log("Downloading tokenizer files from galerna/galerna-anon-1.0-8b...")
tok_dir = Path(snapshot_download(
    repo_id="galerna/galerna-anon-1.0-8b",
    repo_type="model",
    allow_patterns=["tokenizer*", "chat_template.jinja", "config.json"],
    token=token,
))
from transformers import AutoTokenizer
hf_tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)


def http_post_json(url: str, payload: dict[str, Any], timeout: int = 300) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server(port: int, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server on port {port} did not become healthy in {timeout_s}s")


def check_tokenization_parity(port: int, sample_rows: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    prompt_matches = 0
    token_matches = 0
    single_bos_ok = 0
    mismatches: list[dict[str, Any]] = []
    for sl, row in sample_rows:
        msgs = build_messages(row["source_text"], system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT)
        hf_prompt = render_prompt_for_eval(hf_tok, row["source_text"])
        hf_ids = hf_tok(hf_prompt, add_special_tokens=False)["input_ids"]

        llama_prompt = http_post_json(f"http://127.0.0.1:{port}/apply-template", {"messages": msgs})["prompt"]
        llama_ids = http_post_json(
            f"http://127.0.0.1:{port}/tokenize",
            {"content": llama_prompt, "add_special": True, "parse_special": True},
        )["tokens"]

        p_ok = (llama_prompt == hf_prompt)
        t_ok = (llama_ids == hf_ids)
        b_ok = (llama_ids.count(1) == 1 and llama_ids[0] == 1)
        prompt_matches += int(p_ok)
        token_matches += int(t_ok)
        single_bos_ok += int(b_ok)
        if not (p_ok and t_ok and b_ok) and len(mismatches) < 3:
            mismatches.append({
                "id": f"{sl}:{row['id']}",
                "prompt_match": p_ok,
                "token_match": t_ok,
                "hf_len": len(hf_ids),
                "llama_len": len(llama_ids),
                "hf_first5": hf_ids[:5],
                "llama_first5": llama_ids[:5],
            })
    return {
        "n_checked": len(sample_rows),
        "prompt_exact_matches": prompt_matches,
        "token_id_exact_matches": token_matches,
        "single_bos_ok": single_bos_ok,
        "mismatches": mismatches,
    }


def eval_quant(qname: str, gguf_filename: str, do_tok_check: bool) -> dict[str, Any]:
    log(f"=== Evaluating {qname} ({gguf_filename}) ===")
    q_path = Path(hf_hub_download(
        repo_id="galerna/galerna-anon-1.0-8b-GGUF",
        filename=gguf_filename,
        repo_type="model",
        local_dir=str(work / "models"),
        token=token,
    ))
    port = 8080
    n_slots = 6
    ctx_total = 49152  # 8192 per slot x 6 slots
    srv_log = open(work / f"llama_server_{qname}.log", "w", encoding="utf-8")
    srv = subprocess.Popen(
        [
            llama_server,
            "-m", str(q_path),
            "-ngl", "99",
            "-c", str(ctx_total),
            "-np", str(n_slots),
            "--host", "127.0.0.1",
            "--port", str(port),
        ],
        stdout=srv_log,
        stderr=subprocess.STDOUT,
    )
    tok_parity = None
    try:
        wait_server(port)
        log(f"llama-server ready for {qname}")

        if do_tok_check:
            tok_parity = check_tokenization_parity(port, selected_rows[:20])
            log(f"Tokenization parity (20 prompts): {json.dumps(tok_parity)}")

        def call_one(item: tuple[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
            sl, row = item
            msgs = build_messages(row["source_text"], system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT)
            t_req0 = time.perf_counter()
            resp = http_post_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": gguf_filename,
                    "messages": msgs,
                    "temperature": 0.2,
                    "top_p": 0.95,
                    "seed": 0,
                    "max_tokens": 2048,
                },
                timeout=300,
            )
            elapsed_ms = (time.perf_counter() - t_req0) * 1000.0
            raw_out = resp["choices"][0]["message"]["content"]
            model_out = prepare_proxy_output(row["source_text"], raw_out)
            timings = resp.get("timings") or {}
            rec = {
                "id": row["id"],
                "slice": sl,
                "latency_ms": round(elapsed_ms, 2),
                "model_output": model_out,
            }
            return rec, timings

        # First 5 docs sequentially for clean single-stream tok/s
        single_prompt_tps: list[float] = []
        single_gen_tps: list[float] = []
        recs: list[dict[str, Any]] = []
        t_eval0 = time.time()

        for item in selected_rows[:5]:
            rec, timings = call_one(item)
            recs.append(rec)
            if timings.get("prompt_per_second"):
                single_prompt_tps.append(float(timings["prompt_per_second"]))
            if timings.get("predicted_per_second"):
                single_gen_tps.append(float(timings["predicted_per_second"]))

        log(
            f"{qname} single-stream (5 docs): prompt_tps={round(statistics.mean(single_prompt_tps), 1) if single_prompt_tps else None}, "
            f"gen_tps={round(statistics.mean(single_gen_tps), 1) if single_gen_tps else None}"
        )

        # Remaining 195 docs with 4 concurrent workers
        total_gen_tokens = 0
        t_batch0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_slots) as ex:
            futs = [ex.submit(call_one, item) for item in selected_rows[5:]]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=6):
                rec, timings = fut.result()
                recs.append(rec)
                total_gen_tokens += int(timings.get("predicted_n", 0) or 0)
                if idx % 50 == 0 or idx == len(selected_rows):
                    log(f"  {qname}: {idx}/{len(selected_rows)} done ({time.time() - t_eval0:.1f}s)")
        t_batch = time.time() - t_batch0
        t_eval = round(time.time() - t_eval0, 1)

        scored = score_cases(recs, gold)
        summary = summarize_scored(scored)
        summary["eval_s"] = t_eval
        summary["speed"] = {
            "single_stream_prompt_tps": round(statistics.mean(single_prompt_tps), 1) if single_prompt_tps else None,
            "single_stream_gen_tps": round(statistics.mean(single_gen_tps), 1) if single_gen_tps else None,
            "batched4_agg_gen_tps": round(total_gen_tokens / max(t_batch, 1e-6), 1),
            "p50_latency_ms": round(statistics.median(r["latency_ms"] for r in recs), 1),
        }
        if tok_parity is not None:
            summary["tokenization_parity"] = tok_parity
        log(f"{qname} RESULT: {json.dumps(summary['overall'])} speed={json.dumps(summary['speed'])}")
        return summary
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
        srv_log.close()
        if q_path.is_file():
            q_path.unlink()
            log(f"Removed local {q_path.name} to keep disk clean")


quant_results: dict[str, Any] = {}
for idx, (qname, fname) in enumerate([
    ("Q8_0", "galerna-anon-1.0-8b-Q8_0.gguf"),
    ("Q5_K_M", "galerna-anon-1.0-8b-Q5_K_M.gguf"),
    ("Q4_K_M", "galerna-anon-1.0-8b-Q4_K_M.gguf"),
]):
    quant_results[qname] = eval_quant(qname, fname, do_tok_check=(idx == 0))

# Build deltas vs BF16 (seed 0)
deltas: dict[str, dict[str, Any]] = {}
b0 = bf16_seed0["overall"]
for qname, res in quant_results.items():
    o = res["overall"]
    deltas[qname] = {
        "clean_proxy_rate_pp": round(o["clean_proxy_rate"] - b0["clean_proxy_rate"], 2),
        "roundtrip_clean_rate_pp": round(o["roundtrip_clean_rate"] - b0["roundtrip_clean_rate"], 2),
        "leaks_before_guard_delta": o["leaks_before_guard"] - b0["leaks_before_guard"],
        "leaks_after_guard_delta": o["leaks_after_guard"] - b0["leaks_after_guard"],
        "blocked_delta": o["blocked"] - b0["blocked"],
        "mean_reward_delta": round(o["mean_reward"] - b0["mean_reward"], 4),
        "gate_zero_leaks_after_guard": (o["leaks_after_guard"] == 0),
    }

report = {
    "n_docs": len(selected_rows),
    "slice_quotas": SLICE_QUOTAS,
    "decoding": {"temperature": 0.2, "top_p": 0.95, "seed": 0, "max_tokens": 2048},
    "bf16_seed0": bf16_seed0,
    "bf16_all_seeds": {k: v["overall"] for k, v in bf16_seeds.items()},
    "quants": quant_results,
    "deltas_vs_bf16_seed0": deltas,
    "total_job_s": round(time.time() - t0, 1),
}

out_path = work / "parity_summary.json"
out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
api.upload_file(
    path_or_fileobj=str(out_path),
    path_in_repo="runs/gguf-parity/parity_summary.json",
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    commit_message="Upload GGUF 200-doc parity check results",
)
log("ALL DONE: " + json.dumps(deltas))
'''


def main() -> int:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)

    ops: list[CommitOperationAdd] = []
    for sub in ("eval", "proxy", "reward", "datagen"):
        for p in sorted((PRIVACY_PROXY_ROOT / sub).rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            rel = p.relative_to(PRIVACY_PROXY_ROOT)
            ops.append(CommitOperationAdd(path_in_repo=f"{CODE_PREFIX}/{rel}", path_or_fileobj=str(p)))
    ops.append(CommitOperationAdd(path_in_repo=f"{CODE_PREFIX}/__init__.py", path_or_fileobj=str(PRIVACY_PROXY_ROOT / "__init__.py")))
    ops.append(CommitOperationAdd(path_in_repo=f"{CODE_PREFIX}/run_parity.py", path_or_fileobj=RUNNER_SCRIPT.encode("utf-8")))

    api.create_commit(
        repo_id=STAGING_REPO,
        repo_type="dataset",
        operations=ops,
        commit_message="Stage GGUF 200-doc parity check job code",
    )
    print(f"Staged {len(ops)} files to {STAGING_REPO}/{CODE_PREFIX}")

    cmd = [
        "bash",
        "-lc",
        (
            "python3 -c \"import os, urllib.request; "
            "url='https://huggingface.co/datasets/galerna-admin/halo-privacy-proxy-stage2-work/resolve/main/code-gguf-parity/run_parity.py'; "
            "req=urllib.request.Request(url, headers={'Authorization': 'Bearer ' + os.environ['HF_TOKEN']}); "
            "open('/tmp/run_parity.py','wb').write(urllib.request.urlopen(req).read())\" "
            "&& python3 /tmp/run_parity.py"
        ),
    ]
    job = api.run_job(
        image="ghcr.io/ggml-org/llama.cpp:full-cuda",
        command=cmd,
        flavor="a10g-large",
        namespace="galerna-admin",
        timeout=7200,
        secrets={"HF_TOKEN": token},
        env={"HF_HUB_DISABLE_XET": "1"},
    )
    info = {
        "job_id": job.id,
        "url": getattr(job, "url", f"https://huggingface.co/jobs/galerna-admin/{job.id}"),
        "flavor": "a10g-large",
        "image": "ghcr.io/ggml-org/llama.cpp:full-cuda",
        "timeout": 7200,
    }
    out_meta = Path(__file__).resolve().parent / "parity_job.json"
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("LAUNCHED HF JOB:", json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
