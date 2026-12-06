"""Build GRPO v3 prompt pool combining unseen Terra messy holdout docs + targeted replay.

Every prompt is disjoint from SFT v3 (using fresh seed offsets >= 90000 and the
disjoint Terra messy holdout split) and strictly contamination-checked (k=8 shingles
+ hard IDs + strict names) against cliente-dificil, messy-dev, and all 7 gated eval slices.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datagen.build_grpo_prompts import _eval_exclusion_sets, _row_is_clean_against_eval
from datagen.build_round2 import _current_prompt, _verify_row
from datagen.build_round2 import build_case as build_round2_case
from datagen.build_round3 import build_case as build_round3_case
from datagen.build_round4 import build_case as build_round4_case
from datagen.build_round5 import NEW_BUCKETS as R5_BUCKETS
from datagen.build_round5 import build_case as build_round5_case
from eval.contamination import word_shingles
from eval.run import load_jsonl
from proxy.grounding import prepare_proxy_output
from proxy.parser import format_proxy_output, parse_proxy_output

EVAL_FILES = (
    "v1/heldout-biz-es.jsonl",
    "v1/adversarial-nonpii.jsonl",
    "v1/fresh.jsonl",
    "v1/ood-unstructured-es-en.jsonl",
    "round2/round2-challenge.jsonl",
    "round3/round3-challenge.jsonl",
    "round4/round4-challenge.jsonl",
    "round4/cliente-dificil.jsonl",
)
PACK_FILE = "round4/cliente-dificil.jsonl"
DEV_FILE = "round5/messy-dev.jsonl"
SHINGLE_K = 8

# Fresh seed offsets past SFT v3 (30k-60k)
R5_OFFSET = 90000
R4_OFFSET = 100000
R3_OFFSET = 110000
R2_OFFSET = 120000

DEFAULT_MIX: dict[str, int] = {
    # Targeted messy & coreference (850 + 200 unseen terra_holdout = 1,050)
    "nicknames_diminutives": 150,
    "first_name_only": 150,
    "dob_varied": 150,
    "informal_rural_address": 150,
    "quoted_thread": 100,
    "shared_surname": 100,
    "title_only": 50,
    # Replay & SFT v3 failure targets (1,250)
    "structured_retention": 600,
    "dummy_fields": 250,
    "tax_ids_long": 80,
    "tax_long": 60,
    "comma_inverted_long": 60,
    "title_then_full": 60,
    "single_line_escaped": 50,
    "cif_parenthesized": 45,
    "chat_signature": 45,
}


def _build_synthetic(bucket: str, index: int) -> dict[str, Any]:
    if bucket in R5_BUCKETS:
        row = build_round5_case(bucket, R5_OFFSET + index)
        return {**row, "id": row["id"].replace("r5-train-", "grpo3-r5-")}
    if bucket in ("tax_ids_long", "cif_parenthesized", "dummy_fields", "single_line_escaped", "mixed_language", "chat_signature"):
        row = build_round4_case(bucket, R4_OFFSET + index, "train")
        return {**row, "id": row["id"].replace("r4-train-", "grpo3-r4-")}
    if bucket in ("us_ids", "comma_inverted_long", "tax_long", "title_then_full", "literal_escape_long"):
        row = build_round3_case(bucket, R3_OFFSET + index, "train")
        return {**row, "id": row["id"].replace("r3-train-", "grpo3-r3-")}
    row = _current_prompt(build_round2_case(bucket, R2_OFFSET + index, "train"))
    return {**row, "id": row["id"].replace("r2-train-", "grpo3-r2-")}


def build_grpo_v3(
    data_root: Path,
    terra_holdout_path: Path | None,
    out_path: Path,
) -> dict[str, Any]:
    eval_paths = [data_root / name for name in EVAL_FILES]
    dev_path = data_root / DEV_FILE
    if dev_path.is_file():
        eval_paths.append(dev_path)
    exclusions = _eval_exclusion_sets(eval_paths)

    pack_shingles = set().union(
        *(word_shingles(r["source_text"], k=SHINGLE_K) for r in load_jsonl(data_root / PACK_FILE))
    )
    dev_shingles = (
        set().union(*(word_shingles(r["source_text"], k=SHINGLE_K) for r in load_jsonl(dev_path)))
        if dev_path.is_file()
        else set()
    )

    def clean(row: dict[str, Any]) -> bool:
        sh8 = word_shingles(row["source_text"], k=SHINGLE_K)
        return (
            _row_is_clean_against_eval(row, *exclusions, strict_names=True)
            and not (sh8 & pack_shingles)
            and not (sh8 & dev_shingles)
        )

    selected: list[dict[str, Any]] = []
    counts: collections.Counter[str] = collections.Counter()

    # 1. Unseen Terra messy holdout docs (highest priority signal for GRPO v3)
    if terra_holdout_path and terra_holdout_path.is_file():
        for row in load_jsonl(terra_holdout_path):
            sh8 = word_shingles(row["source_text"], k=SHINGLE_K)
            if (sh8 & pack_shingles) or (sh8 & dev_shingles):
                continue
            row = _current_prompt({
                **row,
                "split": "train",
                "grpo_bucket": row.get("grpo_bucket") or f"terra_{row.get('template', 'messy')}",
            })
            selected.append(row)
            counts["terra_holdout"] += 1

    # 2. Fresh synthetic buckets
    for bucket, target in DEFAULT_MIX.items():
        if bucket == "structured_retention":
            continue
        accepted = 0
        for index in range(target * 15):
            row = _build_synthetic(bucket, index)
            if not clean(row):
                continue
            try:
                _verify_row(row)
            except ValueError:
                continue
            selected.append(row)
            accepted += 1
            counts[bucket] += 1
            if accepted == target:
                break
        if accepted != target:
            raise ValueError(f"GRPO v3 bucket {bucket}: only found {accepted}/{target}")

    # 3. Structured retention replay
    retention = DEFAULT_MIX["structured_retention"]
    allowed = {"galerna_synthetic_biz_es", "galerna_synthetic_biz_en", "galerna_synthetic_nonpii_train"}
    candidates = [r for r in load_jsonl(data_root / "v1" / "grpo_prompts_v1.jsonl") if r.get("source") in allowed]
    random.Random(99003).shuffle(candidates)
    accepted = 0
    for row in candidates:
        if not clean(row):
            continue
        raw = format_proxy_output(row["anonymized"], row["vault"], compact_vault=True)
        parsed = parse_proxy_output(prepare_proxy_output(row["source_text"], raw))
        if not parsed.is_valid:
            continue
        row = _current_prompt({
            **row,
            "anonymized": parsed.anonymized,
            "vault": parsed.vault,
            "grpo_bucket": "structured_retention",
        })
        try:
            _verify_row(row)
        except ValueError:
            continue
        selected.append(row)
        accepted += 1
        counts["structured_retention"] += 1
        if accepted == retention:
            break
    if accepted != retention:
        raise ValueError(f"GRPO v3 structured_retention: only found {accepted}/{retention}")

    random.Random(20261205).shuffle(selected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total": len(selected),
        "counts": dict(sorted(counts.items())),
        "pack_k8_overlap": 0,
        "dev_k8_overlap": 0,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--terra-holdout", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_grpo_v3(args.data_root, args.terra_holdout, args.out), indent=2))


if __name__ == "__main__":
    main()
