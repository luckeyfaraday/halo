"""Reproduce the selected SFT -> round 1 -> round 5 policy inside Halo 1.3.0."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import hf_jobs_stage2 as jobs
import yaml
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
CONFIG = ROOT / "configs"
INPUTS = {
    "sft/sft_train_v1.jsonl": ("ad2119cb0096b3c40e0879ce1a2d61f91892395af19c92bbfddf8067cff77220", 23129),
    "grpo/grpo_prompts_v1.jsonl": ("8dbe40699d278aee3fc06b3c7f606cae30d5e7b0b4ce8c267b99ea0b562b5a80", 2400),
    "grpo/grpo_prompts_v5.jsonl": ("8f458034c610a38a1838a13444c28b36ad126c186b81324334162bf749affceb", 2400),
}


def prepare(data: Path, work: Path) -> None:
    for name, (digest, count) in INPUTS.items():
        path = data / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected training input: {name}")
        with path.open() as stream:
            if sum(1 for line in stream if json.loads(line)) != count:
                raise ValueError(f"Wrong row count: {name}")
    for stage, template in [
        ("sft", "sft_ministral3_8b_lora.yaml"),
        ("r1", "round1_resolved.yaml"),
        ("r5", "round5_seed137.yaml"),
    ]:
        cfg = yaml.safe_load((CONFIG / template).read_text())
        folder = work / stage
        folder.mkdir(parents=True, exist_ok=False)
        cfg["output_dir"] = str(folder / "checkpoints")
        if stage == "sft":
            cfg["dataset"] = [str(data / "sft/sft_train_v1.jsonl")]
        else:
            number = int(stage[1])
            rows = [
                json.loads(line) for line in (data / f"grpo/grpo_prompts_v{number}.jsonl").read_text().splitlines()
            ]
            prompts = jobs.select_grpo_prompts(rows, 2400) if number == 1 else jobs.select_round2_prompts(rows, 2300)
            (folder / "prompts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prompts))
            cfg["model_name_or_path"] = str(work / ("sft" if number == 1 else "r1") / "merged")
            cfg["dataset"] = [str(folder / "scored.jsonl")]
        (folder / "train.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def score(folder: Path) -> None:
    fifth = folder.name == "r5"
    output = folder / "scored.jsonl"
    details = folder / "breakdowns.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "reward/score_rollouts.py"),
            "--gold",
            str(folder / "prompts.jsonl"),
            "--rollouts",
            str(folder / "rollouts.jsonl"),
            "--output",
            str(output),
            "--breakdowns-out",
            str(details),
            "--address-granularity",
            "compound",
            *(["--round4-policy", "--anchor-subperfect-ties"] if fifth else []),
        ],
        check=True,
    )
    records = [json.loads(line) for line in details.read_text().splitlines()]
    prompts = [json.loads(line) for line in (folder / "prompts.jsonl").read_text().splitlines()]
    if {r["id"] for r in records} != {r["id"] for r in prompts} or len(records) != len(prompts):
        raise ValueError("Incomplete rollout coverage")
    lines = output.read_text().splitlines(keepends=True)
    if len(lines) < 100:
        raise ValueError("Too few non-tied groups")
    if fifth and len(lines) > 1000:
        chosen = jobs.select_train_groups(records, {r["id"]: r["grpo_bucket"] for r in prompts}, 1000)
        output.write_text("".join(lines[i] for i in chosen))


def merge_final(adapters: list[Path], dest: Path) -> None:
    # Leave the GPU to the launcher subprocesses until the final merge.
    import torch  # noqa: PLC0415
    from eval.run import load_and_merge_peft_adapter  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    base = yaml.safe_load((CONFIG / "sft_ministral3_8b_lora.yaml").read_text())["model_name_or_path"]
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map="auto")
    for adapter in adapters:
        model, _, _ = load_and_merge_peft_adapter(model, str(adapter), torch)
    model.eval()
    model.save_pretrained(dest, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(dest)
    for adapter in reversed(adapters):
        if (adapter / "processor_config.json").exists():
            shutil.copy2(adapter / "processor_config.json", dest)
            break


def main() -> None:

    work = Path("/tmp/galerna-anon-retrain")
    work.mkdir(exist_ok=False)
    data = Path(snapshot_download("galerna/galerna-anon-training", repo_type="dataset", allow_patterns=list(INPUTS)))
    prepare(data, work)
    logger = jobs._TeeLogger(work / "run.log")
    adapters = []
    for stage in ("sft", "r1", "r5"):
        folder = work / stage
        cfg = folder / "train.yaml"
        if stage != "sft":
            jobs._sample_rollouts_vllm_isolated(
                logger=logger,
                model_dir=Path(yaml.safe_load(cfg.read_text())["model_name_or_path"]),
                prompts_jsonl=folder / "prompts.jsonl",
                output_jsonl=folder / "rollouts.jsonl",
                n_samples=8,
                temperature=0.8,
                top_p=0.95,
                max_tokens=2048,
                max_model_len=8192,
                seed=137 if stage == "r5" else 0,
                vllm_version="0.32.0",
            )
            score(folder)
        method = "sft" if stage == "sft" else "grpo/offline"
        logger.run_cmd(["halo", "launch", method, str(cfg), "--nproc", "1"], cwd=str(REPO), check=True)
        checkpoints = folder / "checkpoints"
        # Earlier rounds use the last step. Round 5 uses the selected intermediate checkpoint.
        adapter = (
            checkpoints / "checkpoint-150"
            if stage == "r5"
            else max(checkpoints.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        )
        if not (adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(adapter)
        adapters.append(adapter)
        if stage != "r5":
            logger.run_cmd(
                [
                    sys.executable,
                    str(REPO / "scripts/after_training/merge_peft_adapters.py"),
                    "--adapter_dir",
                    str(adapter),
                    "--output_dir",
                    str(folder / "merged"),
                    "--dtype",
                    "bfloat16",
                ],
                cwd=str(REPO),
                check=True,
            )
    merge_final(adapters, work / "merged-bf16")


if __name__ == "__main__":
    main()
