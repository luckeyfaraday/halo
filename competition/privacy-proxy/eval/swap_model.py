#!/usr/bin/env python3
"""Swap the staged model in `galerna/galerna-anon-1.0-8b` (kept private until cutoff).

Examples:
  # Swap to a single LoRA adapter from the private staging dataset repo:
  python3 competition/privacy-proxy/eval/swap_model.py \\
    --pick-name v3 \\
    --staging-repo galerna-admin/halo-privacy-proxy-stage2-work \\
    --adapter-paths runs/v3/adapter \\
    --dry-run

  # Swap to a multi-adapter chain (like R5-s2):
  python3 competition/privacy-proxy/eval/swap_model.py \\
    --pick-name R5-s2 \\
    --staging-repo galerna-admin/halo-privacy-proxy-stage2-work \\
    --adapter-paths adapter/checkpoint-2540 runs/stage2-r1/adapter runs/stage2-r5-s2/adapter
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Swap the staged model in galerna/galerna-anon-1.0-8b (private).")
    parser.add_argument("--pick-name", required=True, help="Human-readable pick name, e.g. R5-s2 or v3")
    parser.add_argument("--target-repo", default="galerna/galerna-anon-1.0-8b", help="Private HF model repo")
    parser.add_argument("--base-model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    parser.add_argument("--staging-repo", default="galerna-admin/halo-privacy-proxy-stage2-work")
    parser.add_argument("--adapter-paths", nargs="+", required=True, help="Ordered adapter paths inside --staging-repo")
    parser.add_argument(
        "--model-card",
        type=Path,
        default=Path("competition/privacy-proxy/cards/model_card.md"),
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan without downloading/uploading")
    args = parser.parse_args()

    chain = {
        "schema": 1,
        "pick_name": args.pick_name,
        "base_model": args.base_model,
        "adapters": [f"adapters/step-{i + 1}-{Path(p).name}" for i, p in enumerate(args.adapter_paths)],
        "source_staging_repo": args.staging_repo,
        "source_adapter_paths": args.adapter_paths,
    }
    if args.dry_run:
        print(json.dumps({"target_repo": args.target_repo, "adapter_chain": chain}, indent=2))
        return 0

    from huggingface_hub import HfApi, snapshot_download

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    stage = Path(tempfile.mkdtemp(prefix="galerna-swap-"))
    try:
        patterns = [f"{p.rstrip('/')}/*" for p in args.adapter_paths]
        dl = Path(
            snapshot_download(
                repo_id=args.staging_repo,
                repo_type="dataset",
                allow_patterns=patterns,
                ignore_patterns=["*.pt", "trainer_state.json"],
                token=token,
            )
        )
        out = stage / "repo"
        out.mkdir(parents=True)
        shutil.copy2(args.model_card, out / "README.md")
        for src_rel, dst_rel in zip(args.adapter_paths, chain["adapters"], strict=True):
            shutil.copytree(dl / src_rel, out / dst_rel)
        (out / "adapter_chain.json").write_text(json.dumps(chain, indent=2) + "\n", encoding="utf-8")

        api.upload_folder(
            folder_path=str(out),
            repo_id=args.target_repo,
            repo_type="model",
            delete_patterns=["adapters/*"],
            commit_message=f"Swap staged pick to {args.pick_name} (private)",
        )
        info = api.repo_info(repo_id=args.target_repo, repo_type="model")
        print(f"OK: swapped {args.target_repo} to {args.pick_name} (private={info.private})")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
