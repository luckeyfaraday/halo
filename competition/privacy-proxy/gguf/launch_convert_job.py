#!/usr/bin/env python3
"""Stage and launch the CPU-only GGUF conversion + plain quantisation HF Job (no inference).

Runs on Hugging Face Jobs (`galerna-admin`, `cpu-xl`, `ghcr.io/ggml-org/llama.cpp:full`).
- Converts private `galerna/galerna-anon-1.0-8b` (BF16) to text-only GGUF (drops vision tower).
- Verifies `tokenizer.chat_template` in GGUF metadata matches HF `chat_template.jinja` and
  matches `eval/run.py` prompt format (tokenizer-only check, zero model inference).
- Plain-quantises to Q8_0, Q5_K_M, and Q4_K_M (no imatrix, no llama-server).
- Uploads the three quants + README.md to new private repo `galerna/galerna-anon-1.0-8b-GGUF`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

STAGING_REPO = "galerna-admin/halo-privacy-proxy-stage2-work"
CODE_PREFIX = "code-gguf-convert"
PRIVACY_PROXY_ROOT = Path(__file__).resolve().parents[1]

RUNNER_SCRIPT = r'''#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

t0 = time.time()


def log(msg: str) -> None:
    print(f"[gguf-convert +{time.time() - t0:6.1f}s] {msg}", flush=True)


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

work = Path("/tmp/gguf-work")
hf_dir = work / "hf-model"
upload_dir = work / "upload"
work.mkdir(parents=True, exist_ok=True)
upload_dir.mkdir(parents=True, exist_ok=True)

convert_py = find_tool("convert_hf_to_gguf.py")
llama_quantize = find_tool("llama-quantize")
log(f"Tools: convert={convert_py}, quantize={llama_quantize}")

# Download staged prompts.py to verify chat template rendering against eval/run.py
staged_prompts = hf_hub_download(
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    filename="code-gguf-convert/prompts.py",
    repo_type="dataset",
    token=token,
)
sys.path.insert(0, str(Path(staged_prompts).parent))
from prompts import PRIVACY_PROXY_SYSTEM_PROMPT, build_messages

# 1. Download BF16 HF weights
log("Downloading galerna/galerna-anon-1.0-8b...")
t_dl0 = time.time()
snapshot_download(
    repo_id="galerna/galerna-anon-1.0-8b",
    repo_type="model",
    local_dir=str(hf_dir),
    token=token,
)
t_dl = round(time.time() - t_dl0, 1)
cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
log(f"Downloaded HF model in {t_dl}s: architectures={cfg.get('architectures')}, has_vision_config={'vision_config' in cfg}")

# 2. Convert to text-only BF16 GGUF (omitting --mmproj drops vision_tower & projector)
bf16_gguf = work / "galerna-anon-1.0-8b-BF16.gguf"
log("Running convert_hf_to_gguf.py --outtype bf16 (text-only)...")
t_conv0 = time.time()
subprocess.run(
    [
        sys.executable,
        convert_py,
        str(hf_dir),
        "--outtype", "bf16",
        "--outfile", str(bf16_gguf),
    ],
    check=True,
)
t_conv = round(time.time() - t_conv0, 1)
bf16_size = bf16_gguf.stat().st_size
log(f"BF16 GGUF created in {t_conv}s: {bf16_size / 1e9:.3f} GB")

# 3. Inspect GGUF metadata & tensors (zero inference)
sys.path.insert(0, str(Path(convert_py).parent / "gguf-py"))
import gguf  # type: ignore

reader = gguf.GGUFReader(str(bf16_gguf))
tensor_names = [t.name for t in reader.tensors]
vision_tensors = [
    n for n in tensor_names
    if n.lower().startswith(("v.", "mm.", "vision")) or "vision" in n.lower() or "projector" in n.lower()
]
log(f"GGUF tensor count: {len(tensor_names)}, vision_tensors: {len(vision_tensors)}")
assert len(vision_tensors) == 0, f"Unexpected vision tensors in text-only GGUF: {vision_tensors[:5]}"

chat_tmpl_field = reader.get_field("tokenizer.chat_template")
gguf_chat_template = ""
if chat_tmpl_field is not None:
    gguf_chat_template = bytes(chat_tmpl_field.parts[-1]).decode("utf-8")
hf_chat_template = (hf_dir / "chat_template.jinja").read_text(encoding="utf-8")
chat_template_exact_match = (gguf_chat_template == hf_chat_template)
log(f"GGUF tokenizer.chat_template len={len(gguf_chat_template)}, exact_match_with_hf={chat_template_exact_match}")
assert chat_template_exact_match, "GGUF tokenizer.chat_template does not match HF chat_template.jinja!"

# Tokenizer-only check: render with AutoTokenizer (matches eval/run.py render_prompt_for_eval)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=False)
sample_text = "Hola, soy Juan García López (NIF 12345678Z) de Acme S.L."
msgs = build_messages(sample_text, system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT)
rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
expected = f"<s>[SYSTEM_PROMPT]{PRIVACY_PROXY_SYSTEM_PROMPT}[/SYSTEM_PROMPT][INST]{sample_text}[/INST]"
ids = tok(rendered, add_special_tokens=False)["input_ids"]
assert rendered == expected, "Rendered prompt does not match expected Ministral-3 format!"
assert ids[0] == 1 and ids.count(1) == 1, f"Expected single BOS (id=1), got first={ids[:5]}, count={ids.count(1)}"
log(f"Tokenizer check OK: exact prompt match, single BOS (len={len(ids)}, first_5={ids[:5]})")

# Free 17.8 GB of safetensors immediately
for st in hf_dir.glob("*.safetensors"):
    st.unlink()
    log(f"Removed {st.name} to free disk")

# 4. Plain quantise to Q8_0, Q5_K_M, Q4_K_M (no imatrix, no inference)
quants = ["Q8_0", "Q5_K_M", "Q4_K_M"]
quant_meta: dict[str, dict] = {}
for qname in quants:
    out_file = upload_dir / f"galerna-anon-1.0-8b-{qname}.gguf"
    log(f"Plain-quantising {qname}...")
    t_q0 = time.time()
    subprocess.run([llama_quantize, str(bf16_gguf), str(out_file), qname], check=True)
    t_q = round(time.time() - t_q0, 1)
    sz = out_file.stat().st_size
    quant_meta[qname] = {
        "filename": out_file.name,
        "bytes": sz,
        "gb": round(sz / 1e9, 3),
        "gib": round(sz / (1024 ** 3), 3),
        "imatrix": False,
        "quant_s": t_q,
    }
    log(f"  {out_file.name}: {sz / 1e9:.3f} GB ({sz / (1024 ** 3):.3f} GiB) in {t_q}s")

# Remove BF16 GGUF to free disk before upload
bf16_gguf.unlink()
log("Removed BF16 GGUF after quantisation")

# 5. Write README.md and upload to private galerna/galerna-anon-1.0-8b-GGUF
readme = f"""---
base_model: galerna/galerna-anon-1.0-8b
tags:
- gguf
- llama.cpp
- ministral
- privacy
- pii
- anonymization
---

# Galerna Anon 1.0 8B — GGUF

Text-only GGUF builds of **Galerna Anon 1.0 8B** (`galerna/galerna-anon-1.0-8b`, Ministral 3 8B + Stage 1 SFT + Round 5 GRPO), converted with `llama.cpp` (`convert_hf_to_gguf.py`, vision tower dropped) and plain-quantised with `llama-quantize`.

## Files

| Quant | Filename | Size (GB) | Size (GiB) | Notes |
|---|---|---:|---:|---|
| Q8_0 | `{quant_meta['Q8_0']['filename']}` | {quant_meta['Q8_0']['gb']:.2f} | {quant_meta['Q8_0']['gib']:.2f} | Highest fidelity; ~10.3 GB with 8k f16 KV cache |
| Q5_K_M | `{quant_meta['Q5_K_M']['filename']}` | {quant_meta['Q5_K_M']['gb']:.2f} | {quant_meta['Q5_K_M']['gib']:.2f} | Suggested 16 GB laptop default; ~7.3 GB with 8k f16 KV cache |
| Q4_K_M | `{quant_meta['Q4_K_M']['filename']}` | {quant_meta['Q4_K_M']['gb']:.2f} | {quant_meta['Q4_K_M']['gib']:.2f} | Smallest footprint; ~6.4 GB with 8k f16 KV cache |

## Chat Template

The embedded `tokenizer.chat_template` matches `galerna/galerna-anon-1.0-8b` (`chat_template.jinja`) byte-for-byte.

**Important:** Always pass the fixed `PRIVACY_PROXY_SYSTEM_PROMPT` as the `system` message. Ministral 3's default chat template injects the current calendar date whenever no system message is supplied.

## Usage

### llama.cpp (`llama-server`)

```bash
llama-server -m galerna-anon-1.0-8b-Q5_K_M.gguf -c 8192 --host 127.0.0.1 --port 8080
```

### Ollama

```dockerfile
FROM ./galerna-anon-1.0-8b-Q5_K_M.gguf
PARAMETER num_ctx 8192
PARAMETER temperature 0
```

```bash
ollama create galerna-anon-1.0-8b -f Modelfile
```
"""
(upload_dir / "README.md").write_text(readme, encoding="utf-8")

target_repo = "galerna/galerna-anon-1.0-8b-GGUF"
log(f"Creating/verifying private repo {target_repo}...")
api.create_repo(repo_id=target_repo, repo_type="model", private=True, exist_ok=True)
info = api.repo_info(target_repo, repo_type="model")
assert info.private is True, f"SECURITY: {target_repo} is not private!"

log(f"Uploading 3 GGUFs + README.md to {target_repo} (private={info.private})...")
t_up0 = time.time()
api.upload_folder(
    folder_path=str(upload_dir),
    repo_id=target_repo,
    repo_type="model",
    commit_message="Upload text-only plain-quantised GGUFs (Q8_0, Q5_K_M, Q4_K_M) and README",
)
t_up = round(time.time() - t_up0, 1)
info_after = api.repo_info(target_repo, repo_type="model")
assert info_after.private is True, f"SECURITY: {target_repo} is not private after upload!"
log(f"Upload complete in {t_up}s (private={info_after.private})")

meta = {
    "target_repo": target_repo,
    "private": info_after.private,
    "bf16_gguf_gb": round(bf16_size / 1e9, 3),
    "tensor_count": len(tensor_names),
    "vision_tensors_in_gguf": len(vision_tensors),
    "chat_template_exact_match_with_hf": chat_template_exact_match,
    "tokenizer_single_bos_ok": True,
    "quants": quant_meta,
    "timings_s": {
        "download_hf": t_dl,
        "convert_bf16": t_conv,
        "upload": t_up,
        "total": round(time.time() - t0, 1),
    },
}
meta_path = work / "convert_meta.json"
meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
api.upload_file(
    path_or_fileobj=str(meta_path),
    path_in_repo="runs/gguf-convert/convert_meta.json",
    repo_id="galerna-admin/halo-privacy-proxy-stage2-work",
    repo_type="dataset",
    commit_message="Upload CPU-only GGUF conversion job metadata",
)
log("ALL DONE: " + json.dumps(meta))
'''


def main() -> int:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)

    ops = [
        CommitOperationAdd(
            path_in_repo=f"{CODE_PREFIX}/prompts.py",
            path_or_fileobj=str(PRIVACY_PROXY_ROOT / "proxy" / "prompts.py"),
        ),
        CommitOperationAdd(
            path_in_repo=f"{CODE_PREFIX}/run_convert.py",
            path_or_fileobj=RUNNER_SCRIPT.encode("utf-8"),
        ),
    ]
    api.create_commit(
        repo_id=STAGING_REPO,
        repo_type="dataset",
        operations=ops,
        commit_message="Stage CPU-only GGUF conversion + plain quantisation job (no inference)",
    )
    print(f"Staged {len(ops)} files to {STAGING_REPO}/{CODE_PREFIX}")

    cmd = [
        "bash",
        "-lc",
        (
            "python3 -c \"import os, urllib.request; "
            "url='https://huggingface.co/datasets/galerna-admin/halo-privacy-proxy-stage2-work/resolve/main/code-gguf-convert/run_convert.py'; "
            "req=urllib.request.Request(url, headers={'Authorization': 'Bearer ' + os.environ['HF_TOKEN']}); "
            "open('/tmp/run_convert.py','wb').write(urllib.request.urlopen(req).read())\" "
            "&& python3 /tmp/run_convert.py"
        ),
    ]
    job = api.run_job(
        image="ghcr.io/ggml-org/llama.cpp:full",
        command=cmd,
        flavor="cpu-xl",
        namespace="galerna-admin",
        timeout=3600,
        secrets={"HF_TOKEN": token},
        env={"HF_HUB_DISABLE_XET": "1"},
    )
    info = {
        "job_id": job.id,
        "url": getattr(job, "url", f"https://huggingface.co/jobs/galerna-admin/{job.id}"),
        "flavor": "cpu-xl",
        "image": "ghcr.io/ggml-org/llama.cpp:full",
        "timeout": 3600,
    }
    out_meta = Path(__file__).resolve().parent / "convert_job.json"
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("LAUNCHED HF JOB:", json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
