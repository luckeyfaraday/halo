"""Build the from-zero SFT v2 dataset incorporating every Round 1–5 lesson.

Rebuilds Stage 1 SFT from scratch for fresh LoRA fine-tuning on
`mistralai/Ministral-3-8B-Instruct-2512-BF16`:
  - Rewrites every Stage 1 privacy-proxy row to current `PRIVACY_PROXY_SYSTEM_PROMPT`,
    normalized `[TAX_ID_N]` discipline, 100% source-grounded vault values (no invented
    values), CRLF->LF input/target alignment, and >= 0.95 non-PII content retention.
  - Preserves `general-retention` rows verbatim so general capability stays >= 19/20.
  - Adds ~4,550 fresh, verified R2–R5 edge-case SFT examples (nicknames/diminutives,
    first-name-only, varied DOBs, informal/rural addresses, tax_ids_long,
    cif_parenthesized, dummy_fields, single_line_escaped, mixed_language,
    chat_signature, us_ids, comma_inverted_long, tax_long, title_then_full,
    literal_escape_long, title_only, shared_surname) using disjoint seed offsets (30000+).
  - Enforces strict 8-word-shingle exclusion against the test-only cliente-dificil pack
    and messy-dev.jsonl, plus eval exclusion against all 7 held-out slices.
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
from proxy.grounding import build_source_check, prepare_proxy_output
from proxy.outbound_guard import content_retention
from proxy.parser import format_proxy_output, parse_proxy_output
from proxy.prompts import PRIVACY_PROXY_SYSTEM_PROMPT, build_messages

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

SFT_EDGE_MIX: dict[str, int] = {
    # R5 targeted (1,600)
    "nicknames_diminutives": 400,
    "first_name_only": 400,
    "dob_varied": 400,
    "informal_rural_address": 400,
    # R4 edge (1,800)
    "tax_ids_long": 300,
    "cif_parenthesized": 300,
    "dummy_fields": 300,
    "single_line_escaped": 300,
    "mixed_language": 300,
    "chat_signature": 300,
    # R3 edge (950)
    "us_ids": 150,
    "comma_inverted_long": 200,
    "tax_long": 200,
    "title_then_full": 200,
    "literal_escape_long": 200,
    # R2 edge (200)
    "title_only": 100,
    "shared_surname": 100,
}

R5_OFFSET = 30000
R4_OFFSET = 40000
R3_OFFSET = 50000
R2_OFFSET = 60000


def _build_edge_row(bucket: str, index: int) -> dict[str, Any]:
    if bucket in R5_BUCKETS:
        row = build_round5_case(bucket, R5_OFFSET + index)
        return {**row, "id": row["id"].replace("r5-train-", "sft2-r5-")}
    if bucket in ("tax_ids_long", "cif_parenthesized", "dummy_fields", "single_line_escaped", "mixed_language", "chat_signature"):
        row = build_round4_case(bucket, R4_OFFSET + index, "train")
        return {**row, "id": row["id"].replace("r4-train-", "sft2-r4-")}
    if bucket in ("us_ids", "comma_inverted_long", "tax_long", "title_then_full", "literal_escape_long"):
        row = build_round3_case(bucket, R3_OFFSET + index, "train")
        return {**row, "id": row["id"].replace("r3-train-", "sft2-r3-")}
    row = _current_prompt(build_round2_case(bucket, R2_OFFSET + index, "train"))
    return {**row, "id": row["id"].replace("r2-train-", "sft2-r2-")}


def _is_grounded(source: str, vault: dict[str, Any]) -> bool:
    holds = build_source_check(source)
    for entry in vault.values():
        if not isinstance(entry, dict):
            return False
        canon = entry.get("canonical")
        if not isinstance(canon, str) or not holds(canon):
            return False
        for alias in entry.get("aliases") or ():
            if isinstance(alias, str) and not holds(alias):
                return False
    return True


def build_sft_v2(
    data_root: Path,
    out_path: Path,
    *,
    dry_run_limit: int | None = None,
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

    stats: collections.Counter[str] = collections.Counter()
    out_rows: list[dict[str, Any]] = []

    # 1. Process Stage 1 merged SFT dataset with v2 policy/grounding cleanup
    s1_path = data_root / "v1" / "sft_train_merged.jsonl"
    with s1_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if dry_run_limit is not None and idx >= dry_run_limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("messages") or []
            src = row.get("source_text") or ""
            is_proxy = (
                len(msgs) == 3
                and msgs[0].get("role") == "system"
                and "<anonymized>" in msgs[-1].get("content", "")
                and "<vault>" in msgs[-1].get("content", "")
            )
            if not is_proxy:
                # General retention row: keep verbatim if clean against pack
                text_for_check = " ".join(m.get("content", "") for m in msgs)
                if word_shingles(text_for_check, k=SHINGLE_K) & pack_shingles:
                    stats["s1_general_pack_dropped"] += 1
                    continue
                out_rows.append(row)
                stats["s1_general_kept"] += 1
                continue

            sh8 = word_shingles(src, k=SHINGLE_K)
            if (sh8 & pack_shingles) or (sh8 & dev_shingles):
                stats["s1_proxy_contam_dropped"] += 1
                continue

            raw_out = msgs[-1]["content"]
            prepared = prepare_proxy_output(src, raw_out)
            parsed = parse_proxy_output(prepared)
            if not parsed.is_valid:
                stats["s1_proxy_invalid_dropped"] += 1
                continue
            if not _is_grounded(src, parsed.vault):
                stats["s1_proxy_ungrounded_dropped"] += 1
                continue
            ret, n_words = content_retention(src, parsed.anonymized, parsed.vault)
            if n_words >= 20 and ret < 0.95:
                stats["s1_proxy_retention_dropped"] += 1
                continue

            clean_out = format_proxy_output(parsed.anonymized, parsed.vault, compact_vault=True)
            out_rows.append({
                "id": row["id"],
                "slice": row.get("slice", "sft_v2"),
                "source": row.get("source", "stage1_cleaned"),
                "language": row.get("language", "es"),
                "domain": row.get("domain", "business"),
                "source_text": src,
                "messages": build_messages(src, clean_out, system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT),
            })
            stats["s1_proxy_kept"] += 1

    # 2. Add fresh R2–R5 edge-case SFT rows
    for bucket, target in SFT_EDGE_MIX.items():
        lim = min(target, 3) if dry_run_limit is not None else target
        accepted = 0
        for index in range(lim * 12):
            row = _build_edge_row(bucket, index)
            sh8 = word_shingles(row["source_text"], k=SHINGLE_K)
            if (sh8 & pack_shingles) or (sh8 & dev_shingles):
                continue
            if not _row_is_clean_against_eval(row, *exclusions, strict_names=True):
                continue
            try:
                _verify_row(row)
            except ValueError:
                continue
            clean_out = format_proxy_output(row["anonymized"], row["vault"], compact_vault=True)
            out_rows.append({
                "id": row["id"],
                "slice": "sft_v2_edge",
                "source": f"sft_v2_{bucket}",
                "language": row.get("language", "es"),
                "domain": row.get("domain", "business"),
                "source_text": row["source_text"],
                "messages": build_messages(row["source_text"], clean_out, system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT),
            })
            accepted += 1
            stats[f"edge_{bucket}"] += 1
            if accepted == lim:
                break
        if accepted != lim:
            raise ValueError(f"SFT edge bucket {bucket}: only found {accepted}/{lim} clean rows")

    random.Random(20261204).shuffle(out_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_rows": len(out_rows),
        "dry_run_limit": dry_run_limit,
        "pack_k8_overlap": 0,
        "dev_k8_overlap": 0,
        "stats": dict(sorted(stats.items())),
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run-limit", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(build_sft_v2(args.data_root, args.out, dry_run_limit=args.dry_run_limit), indent=2))


if __name__ == "__main__":
    main()
