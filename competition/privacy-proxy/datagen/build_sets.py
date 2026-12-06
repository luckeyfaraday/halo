#!/usr/bin/env python3
"""Deterministic dataset builder for Local Round-Trip Privacy Proxy splits.

Builds train, heldout-biz-es, adversarial-nonpii, and fresh JSONL splits and
verifies every generated row against `reward.scorer.score_proxy_output` (100%
clean_proxy on gold targets) plus 13-word shingle overlap contamination check.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datagen.templates import TRAIN_TEMPLATES, generate_split, tmpl_train_pii_free_control
from eval.contamination import _extract_row_entities
from eval.gen_fresh import generate_fresh
from proxy.parser import format_proxy_output
from reward.scorer import score_proxy_output


def generate_decontaminated_train(
    n: int,
    seed: int = 0,
    ocr_rate: float = 0.25,
    forbidden_hard_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate `n` deterministic train rows while avoiding random PRNG hard-ID collisions with eval splits."""
    import random

    if not forbidden_hard_ids:
        return generate_split("train", n=n, seed=seed, ocr_rate=ocr_rate)

    master_rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    attempt = 0
    while len(items) < n:
        item_seed = master_rng.randrange(1, 2**31 - 1)
        rng = random.Random(item_seed)
        fn = TRAIN_TEMPLATES[attempt % len(TRAIN_TEMPLATES)]
        ocr = rng.random() < ocr_rate
        item_id = f"train-{seed}-{len(items):05d}"
        row = fn(rng, item_id, item_seed, ocr)
        row["split"] = "train"
        attempt += 1
        if _extract_row_entities(row)["hard_ids"] & forbidden_hard_ids:
            continue
        items.append(row)
    return items


def generate_train_adversarial(n: int, seed: int = 500, ocr_rate: float = 0.5) -> list[dict[str, Any]]:
    """Generate train-only adversarial OCR & PII-free controls (disjoint from eval adversarial-nonpii)."""
    import random

    master_rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n):
        item_seed = master_rng.randrange(1, 2**31 - 1)
        rng = random.Random(item_seed)
        ocr = rng.random() < ocr_rate
        row = tmpl_train_pii_free_control(rng, f"train-adv-{seed}-{i:05d}", item_seed, ocr)
        row["split"] = "train-adversarial"
        rows.append(row)
    return rows


def _word_shingles(text: str, k: int = 13) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def check_shingle_overlap(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    k: int = 13,
) -> int:
    """Count eval rows sharing any k-word shingle with any train row."""
    train_shingles: set[tuple[str, ...]] = set()
    for row in train_rows:
        train_shingles.update(_word_shingles(row["source_text"], k=k))
    overlaps = 0
    for row in eval_rows:
        if _word_shingles(row["source_text"], k=k) & train_shingles:
            overlaps += 1
    return overlaps


def verify_rows_clean(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Verify every gold row achieves clean_proxy=True and total_reward=1.0."""
    failures: list[dict[str, Any]] = []
    for row in rows:
        gold_out = format_proxy_output(row["anonymized"], row["vault"])
        bd = score_proxy_output(row["source_text"], gold_out, row["mentions"])
        if not bd.clean_proxy or bd.total_reward < 0.9999:
            failures.append({
                "id": row["id"],
                "template": row.get("template"),
                "reward": bd.total_reward,
                "hard_gates": bd.hard_gate_reasons,
                "leaked_mentions": bd.leaked_mentions,
                "leaked_structured": bd.leaked_structured_ids,
                "coref": bd.coref_score,
                "preservation": bd.preservation_score,
                "vault": bd.vault_score,
            })
    return failures


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic JSONL splits for privacy-proxy.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSONL files")
    parser.add_argument("--seed", type=int, default=0, help="Master seed")
    parser.add_argument("--n-train", type=int, default=100, help="Train rows")
    parser.add_argument("--n-train-adversarial", type=int, default=0, help="Optional train-only adversarial/non-PII rows")
    parser.add_argument("--n-heldout", type=int, default=50, help="heldout-biz-es rows")
    parser.add_argument("--n-adversarial", type=int, default=30, help="adversarial-nonpii rows")
    parser.add_argument("--n-fresh", type=int, default=50, help="fresh rows")
    parser.add_argument("--ocr-rate", type=float, default=0.25, help="OCR noise fraction")
    args = parser.parse_args(argv)

    heldout_rows = generate_split("heldout-biz-es", n=args.n_heldout, seed=args.seed + 1000, ocr_rate=args.ocr_rate)
    adv_rows = generate_split("adversarial-nonpii", n=args.n_adversarial, seed=args.seed + 2000, ocr_rate=args.ocr_rate)
    fresh_rows = generate_fresh(n=args.n_fresh, seed=args.seed + 3000, ocr_rate=args.ocr_rate)

    eval_hard_ids: set[str] = set()
    for erow in (*heldout_rows, *adv_rows, *fresh_rows):
        eval_hard_ids.update(_extract_row_entities(erow)["hard_ids"])

    train_rows = generate_decontaminated_train(
        n=args.n_train,
        seed=args.seed,
        ocr_rate=args.ocr_rate,
        forbidden_hard_ids=eval_hard_ids,
    )
    train_adv_rows = (
        generate_train_adversarial(n=args.n_train_adversarial, seed=args.seed + 500, ocr_rate=max(args.ocr_rate, 0.5))
        if args.n_train_adversarial > 0
        else []
    )

    all_splits: dict[str, list[dict[str, Any]]] = {
        "train": train_rows,
        "heldout-biz-es": heldout_rows,
        "adversarial-nonpii": adv_rows,
        "fresh": fresh_rows,
    }
    if train_adv_rows:
        all_splits["train-adversarial"] = train_adv_rows

    combined_train = train_rows + train_adv_rows
    report: dict[str, Any] = {"splits": {}, "overlaps_13word": {}}
    failed = False
    for name, rows in all_splits.items():
        errs = verify_rows_clean(rows)
        if errs:
            failed = True
        write_jsonl(args.out_dir / f"{name}.jsonl", rows)
        report["splits"][name] = {"count": len(rows), "gold_failures": len(errs)}

    for eval_name in ("heldout-biz-es", "adversarial-nonpii", "fresh"):
        report["overlaps_13word"][eval_name] = check_shingle_overlap(combined_train, all_splits[eval_name], k=13)

    print(json.dumps(report, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
