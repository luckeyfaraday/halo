"""5-shot base-model predictor and multi-seed runner for Ministral 3 8B.

Uses 5 verified worked examples drawn strictly from the training set
(`few_shot_examples.json`, zero overlap with any eval slice or messy-dev)
so the untouched base model is shown the exact `<anonymized>` + `<vault>`
format, `[TAX_ID_n]` convention, coreference linking, and `{}` PII-free rule.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.round2_review import ROUND5_SLICES, load_gold, score_cases
from eval.run import TransformersPredictor, evaluate, load_jsonl
from eval.run_multiseed import _resolve_eval_dir, _summarize_scored
from proxy.prompts import PRIVACY_PROXY_SYSTEM_PROMPT, model_input_text

DEFAULT_EXAMPLES_PATH = Path(__file__).parent / "few_shot_examples.json"
DEFAULT_EVAL_REPO = "galerna/galerna-anon-eval"
DEFAULT_BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def load_few_shot_examples(path: Path = DEFAULT_EXAMPLES_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_few_shot_messages(
    source_text: str,
    examples: list[dict[str, Any]],
    *,
    system_prompt: str = PRIVACY_PROXY_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build multi-turn chat messages: system + N (user, assistant) examples + target user."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for ex in examples:
        msgs.append({"role": "user", "content": model_input_text(ex["source_text"])})
        msgs.append({"role": "assistant", "content": ex["gold_output"]})
    msgs.append({"role": "user", "content": model_input_text(source_text)})
    return msgs


class FewShotTransformersPredictor(TransformersPredictor):
    """`TransformersPredictor` with 5-shot worked examples from training data."""

    def __init__(
        self,
        model_id: str,
        *,
        examples: list[dict[str, Any]] | None = None,
        examples_path: Path = DEFAULT_EXAMPLES_PATH,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id, **kwargs)
        self.examples = examples if examples is not None else load_few_shot_examples(examples_path)

    def predict_raw_batch(self, rows: list[dict[str, Any]]) -> list[str]:
        messages = [build_few_shot_messages(row["source_text"], self.examples) for row in rows]
        return self.predict_messages_batch(messages)


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 2),
        "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
    }


def _aggregate_seeds(per_seed: list[dict[str, Any]], slices: list[str]) -> dict[str, Any]:
    return {
        "clean_proxy_rate_pct": _mean_std([s["overall"]["clean_proxy_rate"] for s in per_seed]),
        "roundtrip_clean_rate_pct": _mean_std([s["overall"]["roundtrip_clean_rate"] for s in per_seed]),
        "leaks_after_guard": _mean_std([float(s["overall"]["leaks_after_guard"]) for s in per_seed]),
        "leaks_before_guard": _mean_std([float(s["overall"]["leaks_before_guard"]) for s in per_seed]),
        "blocked": _mean_std([float(s["overall"]["blocked"]) for s in per_seed]),
        "mean_reward": {
            "mean": round(statistics.mean(s["overall"]["mean_reward"] for s in per_seed), 4),
            "std": round(statistics.stdev(s["overall"]["mean_reward"] for s in per_seed), 4) if len(per_seed) > 1 else 0.0,
        },
        "by_slice_mean_clean_pct": {
            sl: _mean_std([s["by_slice"][sl]["clean_proxy_rate"] for s in per_seed])
            for sl in slices
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="5-shot multi-seed evaluation for base Ministral 3 8B.")
    parser.add_argument("--model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--eval-repo", type=str, default=DEFAULT_EVAL_REPO)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES_PATH)
    parser.add_argument("--include-messy-dev", action="store_true", default=True)
    parser.add_argument("--gen-seeds", type=str, default="0,1,2")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/fewshot-base-eval"))
    args = parser.parse_args(argv)

    t0 = time.time()
    examples = load_few_shot_examples(args.examples)
    eval_slices = list(ROUND5_SLICES)
    all_slices = list(eval_slices) + (["messy-dev"] if args.include_messy_dev else [])
    gen_seeds = [int(x.strip()) for x in args.gen_seeds.split(",") if x.strip()]
    eval_dir = _resolve_eval_dir(args.dataset_dir, args.eval_repo)

    slices_data: dict[str, list[dict[str, Any]]] = {}
    gold_paths: list[Path] = []
    for sl in all_slices:
        p = eval_dir / f"{sl}.jsonl"
        if not p.is_file():
            raise FileNotFoundError(f"Missing slice file {p}")
        rows = load_jsonl(p)
        if args.limit is not None:
            rows = rows[: args.limit]
        # Length-sort within each slice to minimize padding waste during batched generation;
        # `score_cases` keys strictly by `(slice, id)`, so order does not affect scores.
        rows = sorted(rows, key=lambda r: len(r["source_text"]))
        slices_data[sl] = rows
        gold_paths.append(p)
    gold = load_gold(gold_paths)

    # Guard against any accidental overlap between few-shot examples and eval items
    eval_texts = {row["source_text"] for rows in slices_data.values() for row in rows}
    overlap = [ex["id"] for ex in examples if ex["source_text"] in eval_texts]
    if overlap:
        raise RuntimeError(f"Few-shot examples overlap eval set: {overlap}")

    predictor = FewShotTransformersPredictor(
        args.model,
        examples=examples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        gen_seed=gen_seeds[0],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_seed_eval: list[dict[str, Any]] = []
    per_seed_messy: list[dict[str, Any]] = []

    for gs in gen_seeds:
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

        eval_recs = [r for r in recs if r["slice"] in eval_slices]
        scored_eval = score_cases(eval_recs, gold)
        sum_eval = _summarize_scored(scored_eval, eval_slices)
        sum_eval["gen_seed"] = gs
        per_seed_eval.append(sum_eval)

        if args.include_messy_dev:
            messy_recs = [r for r in recs if r["slice"] == "messy-dev"]
            scored_messy = score_cases(messy_recs, gold)
            sum_messy = _summarize_scored(scored_messy, ["messy-dev"])
            sum_messy["gen_seed"] = gs
            per_seed_messy.append(sum_messy)

    eval_agg = _aggregate_seeds(per_seed_eval, eval_slices)
    report: dict[str, Any] = {
        "system": f"fewshot-{len(examples)}:{args.model}",
        "few_shot_example_ids": [ex["id"] for ex in examples],
        "eval_source": str(args.dataset_dir or args.eval_repo),
        "slices": eval_slices,
        "n_per_seed": per_seed_eval[0]["overall"]["n"],
        "gen_seeds": gen_seeds,
        "temperature": args.temperature,
        "elapsed_s": round(time.time() - t0, 1),
        "aggregate": {k: v for k, v in eval_agg.items() if k != "by_slice_mean_clean_pct"},
        "by_slice_mean_clean_pct": eval_agg["by_slice_mean_clean_pct"],
        "per_seed": per_seed_eval,
    }
    if per_seed_messy:
        messy_agg = _aggregate_seeds(per_seed_messy, ["messy-dev"])
        report["messy_dev"] = {
            "n_per_seed": per_seed_messy[0]["overall"]["n"],
            "aggregate": {k: v for k, v in messy_agg.items() if k != "by_slice_mean_clean_pct"},
            "per_seed": per_seed_messy,
        }

    summary_path = args.output_dir / "fewshot_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
