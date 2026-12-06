#!/usr/bin/env python3
"""Train-vs-eval contamination checker for Local Round-Trip Privacy Proxy.

Checks every eval slice against the training corpus across:
  1. 13-word shingle overlap (`--shingle-k`, default 13) on normalized `source_text`.
  2. Exact and whitespace/case/accent-normalized document overlap (SHA-256).
  3. Normalized sensitive entity overlap:
     - Structured & direct IDs (NIF, NIE, CIF, NSS, SSN, IBAN, BANKACCOUNT, CARD,
       PASSPORT, EMAIL, PHONE) compacted / lowercased.
     - Full PERSON and COMPANY canonical names (enforced as hard contamination on
       disjoint-bank slices such as `fresh`, and optionally on all slices via
       `--strict-name-pools`).
  4. Optional gold-row integrity check (`--check-gold`) confirming 0 bad gold rows.

Exits 0 on clean splits and 1 if any contamination or gold failure is detected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from proxy.parser import format_proxy_output
from proxy.prompts import canonical_proxy_type
from proxy.validators import compact
from reward.scorer import score_proxy_output

# Sensitive identifier types whose exact values must NEVER cross train/eval.
HARD_ID_TYPES: frozenset[str] = frozenset({
    "TAX_ID", "NSS", "SSN", "IBAN", "BANKACCOUNT", "CARD", "PASSPORT", "EMAIL", "PHONE",
})


def _fold(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _norm_doc_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", _fold(text)).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _exact_doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_shingles(text: str, k: int = 13) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", _fold(text))
    if len(words) < k:
        return set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _extract_row_entities(row: dict[str, Any]) -> dict[str, set[str]]:
    """Extract normalized sensitive IDs, person canonicals, company canonicals, and cities."""
    out: dict[str, set[str]] = {
        "hard_ids": set(),
        "persons": set(),
        "companies": set(),
        "cities": set(),
    }
    vault = row.get("vault") or {}
    for entry in vault.values():
        etype = canonical_proxy_type(str(entry.get("type", "")))
        canon = str(entry.get("canonical", "")).strip()
        if not canon:
            continue
        if etype in HARD_ID_TYPES:
            if etype == "EMAIL":
                val = _fold(canon)
            elif etype == "PHONE":
                val = re.sub(r"\D", "", canon)[-9:]
            else:
                val = compact(canon)
            if val:
                out["hard_ids"].add(f"{etype}:{val}")
        elif etype == "PERSON":
            val = re.sub(r"\s+", " ", _fold(canon)).strip()
            if val:
                out["persons"].add(val)
        elif etype == "COMPANY":
            val = re.sub(r"\s+", " ", _fold(canon)).strip()
            if val:
                out["companies"].add(val)
        elif etype == "CITY":
            val = re.sub(r"\s+", " ", _fold(canon)).strip()
            if val:
                out["cities"].add(val)
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def check_gold_rows(rows: list[dict[str, Any]]) -> int:
    failures = 0
    for row in rows:
        if "anonymized" not in row or "vault" not in row or "mentions" not in row:
            continue
        gold_out = format_proxy_output(row["anonymized"], row["vault"])
        bd = score_proxy_output(row["source_text"], gold_out, row["mentions"])
        if not bd.clean_proxy or bd.total_reward < 0.9999:
            failures += 1
    return failures


def check_contamination(
    train_rows: list[dict[str, Any]],
    eval_splits: dict[str, list[dict[str, Any]]],
    *,
    shingle_k: int = 13,
    strict_name_pools: bool = False,
    verify_gold: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Compare `train_rows` against each split in `eval_splits`.

    Returns `(report, is_clean)`.
    """
    train_shingles: set[tuple[str, ...]] = set()
    train_exact_hashes: set[str] = set()
    train_norm_hashes: set[str] = set()
    train_hard_ids: set[str] = set()
    train_persons: set[str] = set()
    train_companies: set[str] = set()
    train_cities: set[str] = set()

    for row in train_rows:
        src = row["source_text"]
        train_shingles.update(word_shingles(src, k=shingle_k))
        train_exact_hashes.add(_exact_doc_hash(src))
        train_norm_hashes.add(_norm_doc_hash(src))
        ents = _extract_row_entities(row)
        train_hard_ids.update(ents["hard_ids"])
        train_persons.update(ents["persons"])
        train_companies.update(ents["companies"])
        train_cities.update(ents["cities"])

    report: dict[str, Any] = {
        "shingle_k": shingle_k,
        "train_count": len(train_rows),
        "train_gold_failures": check_gold_rows(train_rows) if verify_gold else None,
        "splits": {},
        "contaminated": False,
    }
    contaminated = bool(report["train_gold_failures"])

    for sname, rows in eval_splits.items():
        shingle_hits = 0
        exact_doc_hits = 0
        norm_doc_hits = 0
        hard_id_overlaps: set[str] = set()
        person_overlaps: set[str] = set()
        company_overlaps: set[str] = set()
        city_overlaps: set[str] = set()

        for row in rows:
            src = row["source_text"]
            if word_shingles(src, k=shingle_k) & train_shingles:
                shingle_hits += 1
            if _exact_doc_hash(src) in train_exact_hashes:
                exact_doc_hits += 1
            if _norm_doc_hash(src) in train_norm_hashes:
                norm_doc_hits += 1
            ents = _extract_row_entities(row)
            hard_id_overlaps.update(ents["hard_ids"] & train_hard_ids)
            person_overlaps.update(ents["persons"] & train_persons)
            company_overlaps.update(ents["companies"] & train_companies)
            city_overlaps.update(ents["cities"] & train_cities)

        gold_fail = check_gold_rows(rows) if verify_gold else None
        is_disjoint_bank_slice = sname == "fresh" or strict_name_pools
        slice_contaminated = (
            shingle_hits > 0
            or exact_doc_hits > 0
            or norm_doc_hits > 0
            or len(hard_id_overlaps) > 0
            or bool(gold_fail)
            or (is_disjoint_bank_slice and (len(person_overlaps) > 0 or len(company_overlaps) > 0))
        )
        if slice_contaminated:
            contaminated = True

        report["splits"][sname] = {
            "count": len(rows),
            "gold_failures": gold_fail,
            "shingle_overlaps": shingle_hits,
            "exact_doc_overlaps": exact_doc_hits,
            "normalized_doc_overlaps": norm_doc_hits,
            "hard_id_overlaps": len(hard_id_overlaps),
            "hard_id_samples": sorted(hard_id_overlaps)[:5],
            "person_canonical_overlaps": len(person_overlaps),
            "company_canonical_overlaps": len(company_overlaps),
            "shared_cities_info_only": len(city_overlaps),
            "name_pool_enforced": is_disjoint_bank_slice,
            "contaminated": slice_contaminated,
        }

    report["contaminated"] = contaminated
    return report, (not contaminated)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check train vs eval splits for 13-word shingle, document, and entity contamination."
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing train*.jsonl and eval *.jsonl")
    parser.add_argument("--train", type=Path, nargs="*", default=None, help="Explicit train JSONL path(s)")
    parser.add_argument("--eval", dest="eval_paths", type=Path, nargs="*", default=None, help="Explicit eval JSONL path(s)")
    parser.add_argument("--shingle-k", type=int, default=13, help="Word shingle length (default: 13)")
    parser.add_argument("--strict-name-pools", action="store_true", help="Fail on PERSON/COMPANY canonical overlap across ALL eval slices")
    parser.add_argument("--check-gold", action="store_true", help="Also score every gold row and fail on any non-clean gold row")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    train_paths: list[Path] = list(args.train or [])
    eval_paths: list[Path] = list(args.eval_paths or [])

    if args.data_dir is not None:
        for p in sorted(args.data_dir.glob("*.jsonl")):
            if p.stem.startswith("pilot_"):
                continue
            if p.stem == "train" or p.stem.startswith("train_") or p.stem.startswith("train-"):
                train_paths.append(p)
            else:
                eval_paths.append(p)

    if not train_paths or not eval_paths:
        print("ERROR: provide --data-dir or both --train and --eval JSONL paths.", file=sys.stderr)
        return 2

    train_rows: list[dict[str, Any]] = []
    for p in train_paths:
        train_rows.extend(load_jsonl(p))

    eval_splits: dict[str, list[dict[str, Any]]] = {p.stem: load_jsonl(p) for p in eval_paths}
    report, is_clean = check_contamination(
        train_rows,
        eval_splits,
        shingle_k=args.shingle_k,
        strict_name_pools=args.strict_name_pools,
        verify_gold=args.check_gold,
    )
    report["train_files"] = [str(p) for p in train_paths]
    report["eval_files"] = [str(p) for p in eval_paths]

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if is_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
