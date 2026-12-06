#!/usr/bin/env python3
"""Multi-seed reproducible evaluation runner for Galerna Anon 1.0 8B.

Runs inside the public Halo 1.3.0 image (`hopper-1.3.0` / `blackwell-1.3.0`) with
plain `transformers` + `peft` + `huggingface_hub` (zero extra installs, zero API keys).

Supports:
  - Standard Hugging Face full model repos (e.g., `mistralai/Ministral-3-8B-Instruct-2512-BF16`
    or a merged `galerna/galerna-anon-1.0-8b`).
  - Single Hub or local PEFT LoRA adapter repos (`adapter_config.json`).
  - Stacked LoRA adapter chains (`adapter_chain.json`, as staged for R5-s2).
  - CPU dry-run baselines (`--baseline regex` or `--baseline mock`).

Example (judges' 3-seed rerun on base vs fine-tuned model):
    python3 competition/privacy-proxy/eval/run_multiseed.py \\
      --model galerna/galerna-anon-1.0-8b \\
      --eval-repo galerna/galerna-anon-eval \\
      --gen-seeds 0,1,2 --temperature 0.2 \\
      --output-dir /tmp/galerna-anon-eval
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.round2_review import ROUND5_SLICES, load_gold, score_cases
from eval.run import (
    TransformersPredictor,
    evaluate,
    load_and_merge_peft_adapter,
    load_jsonl,
    predict_mock,
    predict_regex,
)

DEFAULT_EVAL_REPO = "galerna/galerna-anon-eval"
DEFAULT_SLICES = ",".join(ROUND5_SLICES)


def _resolve_model_local(model_id: str) -> Path | None:
    """Return local path if `model_id` exists on disk, else download adapter metadata/files if it is an adapter repo."""
    p = Path(model_id)
    if p.is_dir():
        return p
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    try:
        files = set(api.list_repo_files(model_id, repo_type="model"))
    except Exception:
        return None
    if "adapter_chain.json" in files or ("adapter_config.json" in files and "config.json" not in files):
        return Path(snapshot_download(repo_id=model_id, repo_type="model"))
    return None


def _build_chain_predictor(
    repo_dir: Path,
    *,
    base_model_override: str | None,
    max_new_tokens: int,
    temperature: float,
    gen_seed: int,
    push_merged_to: str | None = None,
) -> TransformersPredictor:
    """Load `base_model` and merge ordered LoRA adapters from `adapter_chain.json`."""
    chain = json.loads((repo_dir / "adapter_chain.json").read_text(encoding="utf-8"))
    base_id = base_model_override or chain["base_model"]
    adapters = [str(repo_dir / rel) for rel in chain["adapters"]]
    print(f"[multiseed] Loading base={base_id} + {len(adapters)} chained adapters from {repo_dir}", file=sys.stderr, flush=True)
    pred = TransformersPredictor(
        base_id,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        gen_seed=gen_seed,
    )
    for idx, adir in enumerate(adapters, start=1):
        pred.model, n_t, n_c = load_and_merge_peft_adapter(pred.model, adir, pred._torch)
        print(f"[multiseed]   step {idx}/{len(adapters)} merged {Path(adir).name} ({n_t} tensors, {n_c} copied)", file=sys.stderr, flush=True)
    pred.model.eval()

    if push_merged_to:
        print(f"[multiseed] Pushing merged BF16 model to {push_merged_to}...", file=sys.stderr, flush=True)
        pred.model.push_to_hub(push_merged_to, private=True)
        pred.tokenizer.push_to_hub(push_merged_to, private=True)
    return pred


def _build_predictor(args: argparse.Namespace, gen_seed: int) -> tuple[str, Any]:
    if args.baseline == "mock":
        return "mock", predict_mock
    if args.baseline == "regex":
        return "regex", predict_regex
    if not args.model:
        raise SystemExit("Pass --model <hub_id_or_path> or --baseline <mock|regex>.")

    local_dir = _resolve_model_local(args.model)
    if local_dir is not None and (local_dir / "adapter_chain.json").is_file():
        pred = _build_chain_predictor(
            local_dir,
            base_model_override=args.base_model,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            gen_seed=gen_seed,
            push_merged_to=args.push_merged_to,
        )
        return f"chain:{args.model}", pred

    target = str(local_dir) if local_dir is not None else args.model
    pred = TransformersPredictor(
        target,
        base_model_id=args.base_model,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        gen_seed=gen_seed,
    )
    if args.push_merged_to and pred.is_peft_adapter:
        pred.model.push_to_hub(args.push_merged_to, private=True)
        pred.tokenizer.push_to_hub(args.push_merged_to, private=True)
    return f"transformers:{args.model}", pred


def _resolve_eval_dir(dataset_dir: Path | None, eval_repo: str) -> Path:
    if dataset_dir is not None:
        return dataset_dir
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=eval_repo, repo_type="dataset", allow_patterns=["*.jsonl"]))


def _summarize_scored(cases: dict[tuple[str, str], dict[str, Any]], slices: list[str]) -> dict[str, Any]:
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
    by_slice = {s: _agg([v for (sl, _), v in cases.items() if sl == s]) for s in slices}
    return {"overall": _agg(all_items), "by_slice": by_slice}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-seed post-guard evaluation for Galerna Anon 1.0 8B.")
    parser.add_argument("--model", type=str, default=None, help="HF repo ID or local path (merged model, PEFT adapter, or adapter_chain.json repo)")
    parser.add_argument("--base-model", type=str, default=None, help="Optional base model override for PEFT adapters")
    parser.add_argument("--baseline", choices=("mock", "regex"), default=None, help="CPU-only dry-run baseline")
    parser.add_argument("--eval-repo", type=str, default=DEFAULT_EVAL_REPO, help=f"HF eval dataset repo (default: {DEFAULT_EVAL_REPO})")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Optional local dir with <slice>.jsonl files (overrides --eval-repo)")
    parser.add_argument("--slices", type=str, default=DEFAULT_SLICES, help="Comma-separated eval slices")
    parser.add_argument("--gen-seeds", type=str, default="0,1,2", help="Comma-separated generation seeds (default: 0,1,2)")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature for multi-seed stability (default: 0.2; 0.0 for greedy)")
    parser.add_argument("--batch-size", type=int, default=16, help="Generation batch size (default: 16)")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Max new tokens (default: 2048)")
    parser.add_argument("--limit", type=int, default=None, help="Optional max items per slice (for smoke tests)")
    parser.add_argument("--general-check", action="store_true", help="Also run 20-prompt general capability check")
    parser.add_argument("--push-merged-to", type=str, default=None, help="Optional private HF repo ID to upload merged BF16 weights")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/galerna-anon-eval"), help="Output directory outside the repo tree")
    args = parser.parse_args(argv)

    t0 = time.time()
    slice_list = [s.strip() for s in args.slices.split(",") if s.strip()]
    gen_seeds = [int(x.strip()) for x in args.gen_seeds.split(",") if x.strip()]
    eval_dir = _resolve_eval_dir(args.dataset_dir, args.eval_repo)

    slices_data: dict[str, list[dict[str, Any]]] = {}
    gold_paths: list[Path] = []
    for sl in slice_list:
        p = eval_dir / f"{sl}.jsonl"
        if not p.is_file():
            raise FileNotFoundError(f"Missing slice file {p}")
        rows = load_jsonl(p)
        if args.limit is not None:
            rows = rows[: args.limit]
        slices_data[sl] = rows
        gold_paths.append(p)
    gold = load_gold(gold_paths)

    system_label, predictor = _build_predictor(args, gen_seeds[0])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_seed: list[dict[str, Any]] = []
    for gs in gen_seeds:
        if hasattr(predictor, "set_seed") and callable(predictor.set_seed):
            predictor.set_seed(gs)
        _, recs = evaluate(
            predictor=predictor,
            slices_data=slices_data,
            batch_size=args.batch_size,
        )
        pred_path = args.output_dir / f"preds_seed{gs}.jsonl"
        with pred_path.open("w", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        scored = score_cases(recs, gold)
        summary = _summarize_scored(scored, slice_list)
        summary["gen_seed"] = gs
        per_seed.append(summary)

    def _mean_std(vals: list[float]) -> dict[str, float]:
        return {
            "mean": round(statistics.mean(vals), 2),
            "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
        }

    report: dict[str, Any] = {
        "system": system_label,
        "eval_source": str(args.dataset_dir or args.eval_repo),
        "slices": slice_list,
        "n_per_seed": per_seed[0]["overall"]["n"],
        "gen_seeds": gen_seeds,
        "temperature": args.temperature,
        "elapsed_s": round(time.time() - t0, 1),
        "aggregate": {
            "clean_proxy_rate_pct": _mean_std([s["overall"]["clean_proxy_rate"] for s in per_seed]),
            "roundtrip_clean_rate_pct": _mean_std([s["overall"]["roundtrip_clean_rate"] for s in per_seed]),
            "leaks_after_guard": _mean_std([float(s["overall"]["leaks_after_guard"]) for s in per_seed]),
            "leaks_before_guard": _mean_std([float(s["overall"]["leaks_before_guard"]) for s in per_seed]),
            "blocked": _mean_std([float(s["overall"]["blocked"]) for s in per_seed]),
            "mean_reward": {
                "mean": round(statistics.mean(s["overall"]["mean_reward"] for s in per_seed), 4),
                "std": round(statistics.stdev(s["overall"]["mean_reward"] for s in per_seed), 4) if len(per_seed) > 1 else 0.0,
            },
        },
        "by_slice_mean_clean_pct": {
            sl: _mean_std([s["by_slice"][sl]["clean_proxy_rate"] for s in per_seed])
            for sl in slice_list
        },
        "per_seed": per_seed,
    }

    if args.general_check and args.baseline is None:
        from eval.general_check import run_general_capability_check

        gen_report = run_general_capability_check(predictor, max_new_tokens=512, batch_size=max(args.batch_size, 20))
        (args.output_dir / "general_check.json").write_text(json.dumps(gen_report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["general_check"] = {
            "objective_passed": gen_report["objective_passed"],
            "objective_total": gen_report["objective_total"],
            "spurious_any_count": gen_report["spurious_any_count"],
        }

    summary_path = args.output_dir / "multiseed_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
