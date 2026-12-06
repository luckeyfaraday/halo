#!/usr/bin/env python3
"""Modal runner for Halo 1.3.0 Local Round-Trip Privacy Proxy (G1 -> G5).

Follows `halo-private/human-docs/modal.md` and `whitehalo==1.3.0` conventions:
- Training & transformers eval image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (H100/H200)
- Rollout sampling image:            `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`--config-format mistral`)
- Persistent storage:                Modal Volume v2 (`halo-privacy-proxy`, mounted at `/mnt/halo`)
- Zero GPU launches on `--dry-run`:  `python3 competition/privacy-proxy/modal_app.py --dry-run --stage sft`

Real Modal launches (only after operator [GO] and `modal setup` + `huggingface-secret`):
    modal run competition/privacy-proxy/modal_app.py::doctor
    modal run competition/privacy-proxy/modal_app.py::g1_compare --limit 250
    modal run competition/privacy-proxy/modal_app.py::sft --config-name sft_ministral3_8b_lora.yaml --max-steps 100
    modal run competition/privacy-proxy/modal_app.py::sample --model-id /mnt/halo/checkpoints/sft-8b-lora --prompts-jsonl /mnt/halo/data/grpo_prompts.jsonl
    modal run competition/privacy-proxy/modal_app.py::grpo --config-name offline_grpo_ministral3_8b.yaml --max-steps 20
    modal run competition/privacy-proxy/modal_app.py::eval_model --model-id mistralai/Ministral-3-8B-Instruct-2512-BF16
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

HOPPER_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
WHITEHALO_SPEC = "whitehalo==1.3.0"
VOLUME_NAME = "halo-privacy-proxy"
HF_SECRET_NAME = "huggingface-secret"
DEFAULT_GPU = "H100"
REMOTE_PKG_DIR = "/opt/privacy-proxy"
LOCAL_PKG_DIR = Path(__file__).resolve().parent

COMMON_ENV: dict[str, str] = {
    "HALO_IN_CONTAINER": "1",
    "PYTHONPATH": f"/workspace:{REMOTE_PKG_DIR}",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
}

MINISTRAL_8B_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MINISTRAL_3B_ID = "mistralai/Ministral-3-3B-Instruct-2512-BF16"


def build_stage_plan(stage: str, **kwargs: Any) -> dict[str, Any]:
    """Build a self-contained dry-runnable execution plan for any Modal stage (zero cloud calls)."""
    gpu = str(kwargs.get("gpu", DEFAULT_GPU))
    if stage == "doctor":
        return {
            "stage": "doctor",
            "image": HOPPER_IMAGE_TAG,
            "gpu": gpu,
            "volume": f"{VOLUME_NAME} (v2) -> /mnt/halo",
            "commands": [
                ["whitehalo", "doctor"],
                ["python3", "-c", "import torch, transformers; print(torch.__version__, torch.cuda.get_device_name(0), transformers.__version__)"],
            ],
        }
    if stage == "g1_compare":
        limit = int(kwargs.get("limit", 250))
        data_seed = int(kwargs.get("data_seed", 0))
        slices = str(kwargs.get("slices", "heldout-biz-es,adversarial-nonpii,fresh"))
        return {
            "stage": "g1_compare",
            "image": HOPPER_IMAGE_TAG,
            "gpu": gpu,
            "volume": f"{VOLUME_NAME} (v2) -> /mnt/halo",
            "models": [MINISTRAL_8B_ID, MINISTRAL_3B_ID],
            "commands": [
                [
                    "python3", f"{REMOTE_PKG_DIR}/eval/run.py",
                    "--model", m,
                    "--backend", "transformers",
                    "--slices", slices,
                    "--limit", str(limit),
                    "--data-seed", str(data_seed),
                    "--gen-seed", "0",
                    "--batch-size", str(int(kwargs.get("batch_size", 8))),
                    "--output-json", f"/mnt/halo/eval/g1_{tag}.json",
                    "--predictions-jsonl", f"/mnt/halo/eval/g1_{tag}_preds.jsonl",
                    *(["--dataset-dir", str(kwargs["dataset_dir"])] if kwargs.get("dataset_dir") else []),
                ]
                for m, tag in ((MINISTRAL_8B_ID, "ministral3_8b"), (MINISTRAL_3B_ID, "ministral3_3b"))
            ],
        }
    if stage == "sft":
        cfg_name = str(kwargs.get("config_name", "sft_ministral3_8b_lora.yaml"))
        cfg_path = LOCAL_PKG_DIR / "configs" / cfg_name
        out_name = str(kwargs.get("output_name", Path(cfg_name).stem))
        max_steps = int(kwargs.get("max_steps", 0))
        dataset = str(kwargs.get("dataset", ""))
        hub_model_id = str(kwargs.get("hub_model_id", ""))
        overrides = [f"output_dir=/mnt/halo/checkpoints/{out_name}", "report_to=none"]
        if max_steps > 0:
            overrides.append(f"max_steps={max_steps}")
        if hub_model_id:
            overrides.extend(["push_to_hub=true", f"hub_model_id={hub_model_id}"])
        return {
            "stage": "sft",
            "image": HOPPER_IMAGE_TAG,
            "gpu": gpu,
            "volume": f"{VOLUME_NAME} (v2) -> /mnt/halo",
            "config_local_exists": cfg_path.is_file(),
            "config_remote": f"{REMOTE_PKG_DIR}/configs/{cfg_name}",
            "dataset_override": dataset or "(from YAML)",
            "whitehalo_call": f"wh.sft(resolved_cfg, nproc=1, overrides={overrides})",
        }
    if stage == "merge_adapter":
        adapter_dir = str(
            kwargs.get("model_id") or "/mnt/halo/checkpoints/sft-ministral3-8b-v1-lora/checkpoint-2540"
        )
        out_name = str(kwargs.get("output_name") or "sft-ministral3-8b-v1-merged")
        output_dir = out_name if out_name.startswith("/") else f"/mnt/halo/checkpoints/{out_name}"
        return {
            "stage": "merge_adapter",
            "image": HOPPER_IMAGE_TAG,
            "gpu": gpu,
            "timeout_seconds": 30 * 60,
            "volume": f"{VOLUME_NAME} (v2) -> /mnt/halo",
            "adapter_dir": adapter_dir,
            "output_dir": output_dir,
            "command": [
                "python3", "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir", adapter_dir,
                "--output_dir", output_dir,
                "--dtype", "bfloat16",
            ],
        }
    if stage == "sample":
        model_id = str(kwargs.get("model_id", MINISTRAL_8B_ID))
        prompts_jsonl = str(kwargs.get("prompts_jsonl", "/mnt/halo/data/v1/grpo_prompts_v1.jsonl"))
        output_jsonl = str(kwargs.get("output_jsonl", "/mnt/halo/rollouts/sft_8b_rollouts.jsonl"))
        n_samples = int(kwargs.get("n_samples", 8))
        temperature = float(kwargs.get("temperature", 0.8))
        config_format = str(kwargs.get("config_format", "auto"))
        max_model_len = int(kwargs.get("max_model_len", 8192))
        looks_like_lora = "lora" in model_id.lower() and "merged" not in model_id.lower()
        return {
            "stage": "sample",
            "image": VLLM_IMAGE_TAG,
            "gpu": gpu,
            "timeout_seconds": 4 * 3600,
            "volume": f"{VOLUME_NAME} (v2) -> /mnt/halo",
            "model_id": model_id,
            "config_format": config_format,
            "max_model_len": max_model_len,
            "prompts_jsonl": prompts_jsonl,
            "output_jsonl": output_jsonl,
            "n_samples": n_samples,
            "temperature": temperature,
            "single_bos_tokens_prompt": True,
            "requires_merged_checkpoint_warning": looks_like_lora,
        }
    if stage == "grpo":
        cfg_name = str(kwargs.get("config_name", "offline_grpo_ministral3_8b.yaml"))
        cfg_path = LOCAL_PKG_DIR / "configs" / cfg_name
        model_id = str(kwargs.get("model_id", ""))
        dataset = str(kwargs.get("dataset", ""))
        out_name = str(kwargs.get("output_name", "offline-grpo-8b-r1"))
        max_steps = int(kwargs.get("max_steps", 0))
        hub_model_id = str(kwargs.get("hub_model_id", ""))
        overrides = [f"output_dir=/mnt/halo/checkpoints/{out_name}", "report_to=none"]
        if model_id:
            overrides.append(f"model_name_or_path={model_id}")
        if max_steps > 0:
            overrides.append(f"max_steps={max_steps}")
        if hub_model_id:
            overrides.extend(["push_to_hub=true", f"hub_model_id={hub_model_id}"])
        return {
            "stage": "grpo",
            "image": HOPPER_IMAGE_TAG,
            "gpu": gpu,
            "volume": f"{VOLUME_NAME} (v2) -> /mnt/halo",
            "config_local_exists": cfg_path.is_file(),
            "config_remote": f"{REMOTE_PKG_DIR}/configs/{cfg_name}",
            "dataset_override": dataset or "(from YAML)",
            "command": ["whitehalo", "launch", "grpo/offline", f"<resolved:{cfg_name}>", "-n", "1", "--", *[f"--{o}" for o in overrides]],
        }
    if stage == "eval":
        model_id = str(kwargs.get("model_id", MINISTRAL_8B_ID))
        base_model = str(kwargs.get("base_model", ""))
        slices = str(kwargs.get("slices", "heldout-biz-es,adversarial-nonpii,fresh"))
        gen_seeds = str(kwargs.get("gen_seeds", "0,1,2"))
        data_seed = int(kwargs.get("data_seed", 0))
        temperature = float(kwargs.get("temperature", 0.0))
        batch_size = int(kwargs.get("batch_size", 8))
        limit = int(kwargs.get("limit", 0))
        dataset_dir = str(kwargs.get("dataset_dir", ""))
        output_name = str(kwargs.get("output_name", "eval_report"))
        general_check = bool(kwargs.get("general_check", False))
        cmd = [
            "python3", f"{REMOTE_PKG_DIR}/eval/run.py",
            "--model", model_id,
            "--backend", "transformers",
            "--slices", slices,
            "--data-seed", str(data_seed),
            "--gen-seeds", gen_seeds,
            "--temperature", str(temperature),
            "--batch-size", str(batch_size),
            "--output-json", f"/mnt/halo/eval/{output_name}.json",
            "--predictions-jsonl", f"/mnt/halo/eval/{output_name}_preds.jsonl",
        ]
        if base_model:
            cmd.extend(["--base-model", base_model])
        if limit > 0:
            cmd.extend(["--limit", str(limit)])
        if dataset_dir:
            cmd.extend(["--dataset-dir", dataset_dir])
        if general_check:
            cmd.extend(["--general-check-json", f"/mnt/halo/eval/{output_name}_general.json"])
        return {
            "stage": "eval",
            "image": HOPPER_IMAGE_TAG,
            "gpu": gpu,
            "volume": f"{VOLUME_NAME} (v2) -> /mnt/halo",
            "command": cmd,
        }
    if stage == "eval_paired_ood":
        base_model = str(kwargs.get("base_model") or MINISTRAL_8B_ID)
        adapter_dir = str(
            kwargs.get("model_id") or "/mnt/halo/checkpoints/sft-ministral3-8b-v1-lora/checkpoint-2540"
        )
        slices = str(kwargs.get("slices", "ood-unstructured-es-en"))
        dataset_dir = str(kwargs.get("dataset_dir") or "/mnt/halo/data/v1")
        batch_size = int(kwargs.get("batch_size", 32))
        gen_seeds = str(kwargs.get("gen_seeds", "0"))
        limit = int(kwargs.get("limit", 0))
        base_out = str(kwargs.get("base_output_name", "ood_base_8b"))
        sft_out = str(kwargs.get("output_name") or "ood_sft_v1_ckpt2540")
        cmd = [
            "python3", f"{REMOTE_PKG_DIR}/eval/run.py",
            "--model", base_model,
            "--backend", "transformers",
            "--slices", slices,
            "--dataset-dir", dataset_dir,
            "--data-seed", "0",
            "--gen-seeds", gen_seeds,
            "--temperature", "0.0",
            "--batch-size", str(batch_size),
            "--output-json", f"/mnt/halo/eval/{base_out}.json",
            "--predictions-jsonl", f"/mnt/halo/eval/{base_out}_preds.jsonl",
            "--compare-adapter", adapter_dir,
            "--compare-output-json", f"/mnt/halo/eval/{sft_out}.json",
            "--compare-predictions-jsonl", f"/mnt/halo/eval/{sft_out}_preds.jsonl",
        ]
        if limit > 0:
            cmd.extend(["--limit", str(limit)])
        return {
            "stage": "eval_paired_ood",
            "image": HOPPER_IMAGE_TAG,
            "gpu": gpu,
            "timeout_seconds": 1080,
            "worst_case_modal_usd_at_4_37_hr": round(1080 / 3600 * 4.37, 4),
            "volume": f"{VOLUME_NAME} (v2) -> /mnt/halo",
            "command": cmd,
        }
    raise ValueError(f"Unknown stage {stage!r}; expected doctor|g1_compare|sft|sample|grpo|eval|eval_paired_ood.")


def _ensure_volume_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "data", "rollouts", "eval"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


def _materialize_yaml_config(
    base_yaml: Path,
    *,
    dataset: str = "",
    model_id: str = "",
    output_dir: str = "",
    max_steps: int = 0,
    hub_model_id: str = "",
) -> Path:
    """Write a resolved copy of a Halo YAML config to `/mnt/halo/tmp` (needed because `dataset` is YAML-only)."""
    import yaml

    cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    if dataset:
        cfg["dataset"] = [d.strip() for d in dataset.split(",") if d.strip()]
    if model_id:
        cfg["model_name_or_path"] = model_id
    if output_dir:
        cfg["output_dir"] = output_dir
    if max_steps > 0:
        cfg["max_steps"] = max_steps
    cfg["report_to"] = "none"
    if hub_model_id:
        cfg["push_to_hub"] = True
        cfg["hub_model_id"] = hub_model_id

    resolved = Path("/mnt/halo/tmp") / f"resolved_{base_yaml.stem}.yaml"
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return resolved


# ---------------------------------------------------------------------------
# Modal App definition (lazy-guarded so `--dry-run` works even without `modal`)
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore
except ImportError:
    modal = None


if modal is not None:
    app = modal.App("galerna-privacy-proxy")

    hopper_image = (
        modal.Image.from_registry(HOPPER_IMAGE_TAG)
        .entrypoint([])
        .run_commands(
            f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' '{WHITEHALO_SPEC}'"
        )
        .env(COMMON_ENV)
        .add_local_dir(
            str(LOCAL_PKG_DIR),
            remote_path=REMOTE_PKG_DIR,
            ignore=["**/__pycache__", "**/*.pyc", ".pytest_cache"],
        )
    )

    vllm_image = (
        modal.Image.from_registry(VLLM_IMAGE_TAG)
        .entrypoint([])
        # The vLLM image ships only `python3`; Modal needs a build step that exposes `python`
        # to detect the interpreter version, otherwise every `modal run` of this app fails.
        .run_commands("python3 --version && ln -sf \"$(command -v python3)\" /usr/local/bin/python")
        .env(COMMON_ENV)
        .add_local_dir(
            str(LOCAL_PKG_DIR),
            remote_path=REMOTE_PKG_DIR,
            ignore=["**/__pycache__", "**/*.pyc", ".pytest_cache"],
        )
    )

    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    hf_secret = modal.Secret.from_name(HF_SECRET_NAME)

    @app.function(
        image=hopper_image,
        gpu=DEFAULT_GPU,
        volumes={"/mnt/halo": volume},
        secrets=[hf_secret],
        timeout=30 * 60,
    )
    def doctor() -> int:
        _ensure_volume_dirs()
        os.chdir("/workspace")
        rc1 = subprocess.run(["whitehalo", "doctor"], check=False).returncode
        rc2 = subprocess.run(
            [
                "python3",
                "-c",
                "import torch, transformers; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'transformers:', transformers.__version__)",
            ],
            check=False,
        ).returncode
        volume.commit()
        return rc1 or rc2

    @app.function(
        image=hopper_image,
        gpu=DEFAULT_GPU,
        volumes={"/mnt/halo": volume},
        secrets=[hf_secret],
        timeout=3 * 3600,
    )
    def g1_compare(
        limit: int = 250,
        data_seed: int = 0,
        slices: str = "heldout-biz-es,adversarial-nonpii,fresh",
        dataset_dir: str = "",
        batch_size: int = 8,
    ) -> dict[str, Any]:
        _ensure_volume_dirs()
        os.chdir("/workspace")
        results: dict[str, Any] = {}
        for model_id, tag in ((MINISTRAL_8B_ID, "ministral3_8b"), (MINISTRAL_3B_ID, "ministral3_3b")):
            out_json = Path(f"/mnt/halo/eval/g1_{tag}.json")
            cmd = [
                "python3", f"{REMOTE_PKG_DIR}/eval/run.py",
                "--model", model_id,
                "--backend", "transformers",
                "--slices", slices,
                "--limit", str(limit),
                "--data-seed", str(data_seed),
                "--gen-seed", "0",
                "--batch-size", str(batch_size),
                "--output-json", str(out_json),
                "--predictions-jsonl", f"/mnt/halo/eval/g1_{tag}_preds.jsonl",
            ]
            if dataset_dir:
                cmd.extend(["--dataset-dir", dataset_dir])
            subprocess.run(cmd, check=True)
            volume.commit()
            results[tag] = json.loads(out_json.read_text(encoding="utf-8"))
        summary_path = Path("/mnt/halo/eval/g1_compare.json")
        summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        volume.commit()
        return results

    @app.function(
        image=hopper_image,
        gpu=DEFAULT_GPU,
        volumes={"/mnt/halo": volume},
        secrets=[hf_secret],
        timeout=8 * 3600,
    )
    def sft(
        config_name: str = "sft_ministral3_8b_lora.yaml",
        dataset: str = "",
        output_name: str = "sft-ministral3-8b-lora",
        max_steps: int = 0,
        hub_model_id: str = "",
    ) -> int:
        import whitehalo as wh  # type: ignore

        _ensure_volume_dirs()
        os.chdir("/workspace")
        base_cfg = Path(REMOTE_PKG_DIR) / "configs" / config_name
        resolved = _materialize_yaml_config(
            base_cfg,
            dataset=dataset,
            output_dir=f"/mnt/halo/checkpoints/{output_name}",
            max_steps=max_steps,
            hub_model_id=hub_model_id,
        )
        try:
            result = wh.sft(wh.config_file(resolved), nproc=1)
        finally:
            volume.commit()
        if result.returncode != 0:
            raise RuntimeError(f"wh.sft failed with returncode={result.returncode}")
        return result.returncode

    @app.function(
        image=hopper_image,
        gpu=DEFAULT_GPU,
        volumes={"/mnt/halo": volume},
        secrets=[hf_secret],
        timeout=30 * 60,
    )
    def merge_adapter(
        adapter_dir: str = "/mnt/halo/checkpoints/sft-ministral3-8b-v1-lora/checkpoint-2540",
        output_name: str = "sft-ministral3-8b-v1-merged",
    ) -> dict[str, Any]:
        _ensure_volume_dirs()
        os.chdir("/workspace")
        output_dir = output_name if output_name.startswith("/") else f"/mnt/halo/checkpoints/{output_name}"
        cmd = [
            "python3", "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir", adapter_dir,
            "--output_dir", output_dir,
            "--dtype", "bfloat16",
        ]
        try:
            subprocess.run(cmd, check=True)
        finally:
            volume.commit()
        return {"adapter_dir": adapter_dir, "output_dir": output_dir, "status": "merged"}

    @app.function(
        image=vllm_image,
        gpu=DEFAULT_GPU,
        volumes={"/mnt/halo": volume},
        secrets=[hf_secret],
        timeout=4 * 3600,
    )
    def sample(
        model_id: str = MINISTRAL_8B_ID,
        prompts_jsonl: str = "/mnt/halo/data/v1/grpo_prompts_v1.jsonl",
        output_jsonl: str = "/mnt/halo/rollouts/sft_8b_rollouts.jsonl",
        n_samples: int = 8,
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        max_model_len: int = 8192,
        seed: int = 0,
        config_format: str = "auto",
    ) -> dict[str, Any]:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams  # type: ignore
        try:
            from vllm.inputs import TokensPrompt  # type: ignore
        except ImportError:
            TokensPrompt = None  # type: ignore

        sys.path.insert(0, REMOTE_PKG_DIR)
        from proxy.prompts import PRIVACY_PROXY_SYSTEM_PROMPT, build_messages

        _ensure_volume_dirs()
        model_path = Path(model_id)
        if model_path.is_dir() and (model_path / "adapter_config.json").is_file() and not (model_path / "config.json").is_file():
            raise RuntimeError(
                f"{model_id!r} is a raw PEFT LoRA adapter directory (no config.json/base weights). "
                "Run `modal run competition/privacy-proxy/modal_app.py::merge_adapter` first to produce "
                "a standalone merged BF16 checkpoint for vLLM sampling and Offline GRPO."
            )

        resolved_cfg_fmt = config_format
        if resolved_cfg_fmt == "auto":
            if model_path.is_dir() and (model_path / "config.json").is_file() and not (model_path / "params.json").is_file():
                resolved_cfg_fmt = "hf"
            else:
                resolved_cfg_fmt = "mistral"

        rows = [
            json.loads(line)
            for line in Path(prompts_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        llm = LLM(
            model=model_id,
            config_format=resolved_cfg_fmt,
            max_model_len=max_model_len,
        )
        params = SamplingParams(
            n=n_samples,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
        )

        prompt_msgs_list = [
            build_messages(r["source_text"], system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT)
            for r in rows
        ]
        rendered = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            for msgs in prompt_msgs_list
        ]
        token_id_lists = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in rendered]
        if token_id_lists and getattr(tokenizer, "bos_token_id", None) is not None:
            bos_id = int(tokenizer.bos_token_id)
            bos_count = token_id_lists[0].count(bos_id)
            if bos_count != 1:
                raise RuntimeError(
                    f"Single-BOS invariant violated in vLLM sampling: bos_count={bos_count}, first_3_ids={token_id_lists[0][:3]}"
                )
        tok_inputs = [
            (
                TokensPrompt(prompt_token_ids=ids)
                if TokensPrompt is not None
                else {"prompt_token_ids": ids}
            )
            for ids in token_id_lists
        ]
        try:
            outputs = llm.generate(tok_inputs, params)
            out_path = Path(output_jsonl)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as fh:
                for row, prompt_msgs, out in zip(rows, prompt_msgs_list, outputs):
                    rec = {
                        "id": row["id"],
                        "prompt": prompt_msgs,
                        "completions": [[{"role": "assistant", "content": cand.text}] for cand in out.outputs],
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        finally:
            volume.commit()
        return {
            "model_id": model_id,
            "config_format": resolved_cfg_fmt,
            "max_model_len": max_model_len,
            "prompts": len(rows),
            "n_samples": n_samples,
            "output": str(out_path),
        }

    @app.function(
        image=hopper_image,
        gpu=DEFAULT_GPU,
        volumes={"/mnt/halo": volume},
        secrets=[hf_secret],
        timeout=8 * 3600,
    )
    def grpo(
        config_name: str = "offline_grpo_ministral3_8b.yaml",
        model_id: str = "",
        dataset: str = "",
        output_name: str = "offline-grpo-ministral3-8b-r1",
        max_steps: int = 0,
        hub_model_id: str = "",
    ) -> int:
        _ensure_volume_dirs()
        os.chdir("/workspace")
        base_cfg = Path(REMOTE_PKG_DIR) / "configs" / config_name
        resolved = _materialize_yaml_config(
            base_cfg,
            dataset=dataset,
            model_id=model_id,
            output_dir=f"/mnt/halo/checkpoints/{output_name}",
            max_steps=max_steps,
            hub_model_id=hub_model_id,
        )
        try:
            result = subprocess.run(
                ["whitehalo", "launch", "grpo/offline", str(resolved), "-n", "1"],
                check=False,
            )
        finally:
            volume.commit()
        if result.returncode != 0:
            raise RuntimeError(f"whitehalo grpo/offline failed with returncode={result.returncode}")
        return result.returncode

    @app.function(
        image=hopper_image,
        gpu=DEFAULT_GPU,
        volumes={"/mnt/halo": volume},
        secrets=[hf_secret],
        timeout=4 * 3600,
    )
    def eval_model(
        model_id: str = MINISTRAL_8B_ID,
        base_model: str = "",
        slices: str = "heldout-biz-es,adversarial-nonpii,fresh",
        data_seed: int = 0,
        gen_seeds: str = "0,1,2",
        temperature: float = 0.0,
        batch_size: int = 8,
        limit: int = 0,
        dataset_dir: str = "",
        output_name: str = "eval_report",
        general_check: bool = False,
    ) -> dict[str, Any]:
        _ensure_volume_dirs()
        os.chdir("/workspace")
        out_json = Path(f"/mnt/halo/eval/{output_name}.json")
        preds_jsonl = Path(f"/mnt/halo/eval/{output_name}_preds.jsonl")
        cmd = [
            "python3", f"{REMOTE_PKG_DIR}/eval/run.py",
            "--model", model_id,
            "--backend", "transformers",
            "--slices", slices,
            "--data-seed", str(data_seed),
            "--gen-seeds", gen_seeds,
            "--temperature", str(temperature),
            "--batch-size", str(batch_size),
            "--output-json", str(out_json),
            "--predictions-jsonl", str(preds_jsonl),
        ]
        if base_model:
            cmd.extend(["--base-model", base_model])
        if limit > 0:
            cmd.extend(["--limit", str(limit)])
        if dataset_dir:
            cmd.extend(["--dataset-dir", dataset_dir])
        if general_check:
            cmd.extend(["--general-check-json", f"/mnt/halo/eval/{output_name}_general.json"])
        try:
            subprocess.run(cmd, check=True)
        finally:
            volume.commit()
        return json.loads(out_json.read_text(encoding="utf-8"))

    @app.function(
        image=hopper_image,
        gpu=DEFAULT_GPU,
        volumes={"/mnt/halo": volume},
        secrets=[hf_secret],
        timeout=1080,  # Hard 18-minute cap (~$1.31 max @ $4.37/hr, strictly <= $1.35)
    )
    def eval_paired_ood(
        base_model: str = MINISTRAL_8B_ID,
        adapter_dir: str = "/mnt/halo/checkpoints/sft-ministral3-8b-v1-lora/checkpoint-2540",
        slices: str = "ood-unstructured-es-en",
        dataset_dir: str = "/mnt/halo/data/v1",
        batch_size: int = 32,
        gen_seeds: str = "0",
        limit: int = 0,
        base_output_name: str = "ood_base_8b",
        sft_output_name: str = "ood_sft_v1_ckpt2540",
    ) -> dict[str, Any]:
        _ensure_volume_dirs()
        os.chdir("/workspace")
        base_json = Path(f"/mnt/halo/eval/{base_output_name}.json")
        sft_json = Path(f"/mnt/halo/eval/{sft_output_name}.json")
        cmd = [
            "python3", f"{REMOTE_PKG_DIR}/eval/run.py",
            "--model", base_model,
            "--backend", "transformers",
            "--slices", slices,
            "--dataset-dir", dataset_dir,
            "--data-seed", "0",
            "--gen-seeds", gen_seeds,
            "--temperature", "0.0",
            "--batch-size", str(batch_size),
            "--output-json", str(base_json),
            "--predictions-jsonl", f"/mnt/halo/eval/{base_output_name}_preds.jsonl",
            "--compare-adapter", adapter_dir,
            "--compare-output-json", str(sft_json),
            "--compare-predictions-jsonl", f"/mnt/halo/eval/{sft_output_name}_preds.jsonl",
        ]
        if limit > 0:
            cmd.extend(["--limit", str(limit)])
        try:
            subprocess.run(cmd, check=True)
        finally:
            volume.commit()
        return {
            "base": json.loads(base_json.read_text(encoding="utf-8")),
            "sft": json.loads(sft_json.read_text(encoding="utf-8")),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dry-run planner for Halo 1.3.0 Modal jobs (zero GPU launches).")
    parser.add_argument("--stage", choices=("doctor", "g1_compare", "sft", "merge_adapter", "sample", "grpo", "eval", "eval_paired_ood"), required=True)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved Modal job plan without launching")
    parser.add_argument("--config-name", type=str, default=None)
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--base-model", type=str, default="")
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--output-name", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--dataset-dir", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gen-seeds", type=str, default="0,1,2")
    parser.add_argument("--general-check", action="store_true")
    args = parser.parse_args(argv)

    kwargs: dict[str, Any] = {
        "base_model": args.base_model,
        "dataset": args.dataset,
        "max_steps": args.max_steps,
        "limit": args.limit,
        "dataset_dir": args.dataset_dir,
        "batch_size": args.batch_size,
        "gen_seeds": args.gen_seeds,
        "general_check": args.general_check,
    }
    if args.config_name:
        kwargs["config_name"] = args.config_name
    if args.model_id:
        kwargs["model_id"] = args.model_id
    if args.output_name:
        kwargs["output_name"] = args.output_name

    plan = build_stage_plan(args.stage, **kwargs)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    print(
        "Use `modal run competition/privacy-proxy/modal_app.py::<stage>` to launch on Modal, "
        "or pass `--dry-run` to inspect the execution plan locally.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
