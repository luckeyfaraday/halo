"""Decide whether a Round 2, 3, 4 or 5 candidate qualifies for live identity evaluation.

Compares baseline and candidate predictions case by case, rescored at compound
address granularity, and lists the failing case ids under each criterion.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.run import load_jsonl
from proxy.grounding import build_source_check, prepare_proxy_output
from proxy.outbound_guard import guard_outbound
from proxy.parser import parse_proxy_output
from reward.scorer import score_proxy_output

SLICES = ("heldout-biz-es", "adversarial-nonpii", "fresh", "ood-unstructured-es-en", "round2-challenge")
CLEAN_GAIN_SLICES = ("heldout-biz-es", "round2-challenge")
ROUND3_SLICES = SLICES + ("round3-challenge",)
ROUND3_CLEAN_GAIN_SLICES = CLEAN_GAIN_SLICES + ("round3-challenge",)
ROUND4_SLICES = ROUND3_SLICES + ("round4-challenge",)
ROUND4_CLEAN_GAIN_SLICES = ROUND3_CLEAN_GAIN_SLICES + ("round4-challenge",)
ROUND5_SLICES = ROUND4_SLICES
# Round 4 never accepts a lost restoration on these.
ESTABLISHED_SLICES = ("heldout-biz-es", "adversarial-nonpii", "fresh", "ood-unstructured-es-en")

# Round 5 noise-floor thresholds: max candidate losses allowed when wins >= losses overall.
# Derived from seed-to-seed flips between R5-s1 (seed 42) and R5-s2 (seed 137) in
# data/round5/r5-eval-and-noise.json (noise_floor, n=1370).
# no_collisions uses the coref_recall noise floor (2); pii_free_over_redaction had 0 flips.
ROUND5_NOISE_FLOOR: dict[str, int] = {
    "restoration_kept": 4,        # flip_counts.roundtrip_clean = 4
    "clean_gain": 33,             # flip_counts.clean_proxy = 33
    "no_collisions": 2,           # flip_counts.coref_recall = 2 (coref noise floor)
    "linking_recall": 2,          # flip_counts.coref_recall = 2
    "type_labels": 17,            # flip_counts.type_mismatch_count = 17
    "pii_free_over_redaction": 0, # 0 flips between R5 seeds on pii_free cases
    "raw_output_policy": 135,     # flip_counts.raw_output_policy = 135
}
ROUND5_SLICE_NOISE_FLOOR: dict[str, dict[str, int]] = {
    # clean_flips_by_slice in data/round5/r5-eval-and-noise.json (0 on slices with no flips).
    "clean_gain": {
        "heldout-biz-es": 9,
        "adversarial-nonpii": 0,
        "fresh": 0,
        "ood-unstructured-es-en": 1,
        "round2-challenge": 0,
        "round3-challenge": 23,
        "round4-challenge": 0,
    },
}

CaseKey = tuple[str, str]

# A blocked output sends nothing: no leak, and nothing restored or linked.
_BLOCKED = {
    "total_reward": 0.0, "clean_proxy": False, "roundtrip_clean": False, "coref_recall": 0.0,
    "coref_collisions": 0, "type_mismatch_count": 0, "spurious_placeholder_count": 0,
    "leaked_mentions": [], "visible_leaked_mentions": [], "leaked_structured_ids": [],
}


def _unsourced_values(source: str, output: str) -> list[str]:
    """Vault canonicals of a sent output that the source does not hold, so restoring them would invent text."""
    holds = build_source_check(source)
    return [entry["canonical"] for entry in parse_proxy_output(output).vault.values()
            if isinstance(entry, dict) and isinstance(entry.get("canonical"), str) and not holds(entry["canonical"])]


def load_gold(paths: Iterable[Path]) -> dict[CaseKey, dict[str, Any]]:
    """Map ``(slice, id)`` to its gold row; each file's stem names its slice."""
    return {(path.stem, str(row["id"])): row for path in paths for row in load_jsonl(path)}


def score_cases(predictions: list[dict[str, Any]], gold: dict[CaseKey, dict[str, Any]]) -> dict[CaseKey, dict[str, Any]]:
    """Rescore each prediction against gold after the current proxy preparation and outbound guard.

    Returns the compound-granularity breakdown of what the guard lets out per
    ``(slice, id)`` (a blocked case sends nothing), with the unguarded model
    result under ``model_*``, the guard decision, ``pii_free`` (no gold mention),
    the sent vault's ``unsourced_values`` and the record's raw-output policy
    violations (``None`` when the record carries no such field). Raises on a
    duplicate case or one with no gold.
    """
    cases: dict[CaseKey, dict[str, Any]] = {}
    for record in predictions:
        key = (str(record["slice"]), str(record["id"]))
        if key in cases:
            raise ValueError(f"duplicate prediction for {key}: pass one generation seed per file")
        if key not in gold:
            raise KeyError(f"no gold row for {key}: pass the slice's dataset file to load_gold")
        row = gold[key]
        output = prepare_proxy_output(row["source_text"], record["model_output"])
        model = score_proxy_output(row["source_text"], output, row["mentions"], address_granularity="compound").to_dict()
        decision = guard_outbound(row["source_text"], output)
        if decision.blocked:
            breakdown = {**model, **_BLOCKED}
        elif decision.masked:
            breakdown = score_proxy_output(
                row["source_text"], decision.output, row["mentions"], address_granularity="compound"
            ).to_dict()
        else:
            breakdown = model
        cases[key] = {
            **breakdown,
            **{f"model_{name}": model[name] for name in (
                "clean_proxy", "roundtrip_clean", "leaked_mentions", "visible_leaked_mentions", "leaked_structured_ids",
            )},
            "guard": {"blocked": decision.blocked, "reasons": list(decision.reasons), "masked": list(decision.masked),
                      "content_retention": round(decision.content_retention, 4)},
            "pii_free": not row["mentions"],
            "unsourced_values": [] if decision.blocked else _unsourced_values(row["source_text"], decision.output),
            "raw_output_policy_violations": record.get("raw_output_policy_violations"),
        }
    return cases


def _by_slice(keys: Iterable[CaseKey]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for name, case_id in sorted(keys):
        grouped[name].append(case_id)
    return dict(grouped)


def _criterion(failing: Iterable[CaseKey], **details: Any) -> dict[str, Any]:
    cases = _by_slice(failing)
    return {"passed": not cases, "count": sum(map(len, cases.values())), "cases": cases, **details}


def _raw_policy_regressed(before: list[str] | None, after: list[str] | None) -> bool:
    if before is None or after is None:
        return True
    old = Counter(before)
    return any(count > old[rule] for rule, count in Counter(after).items())


def _raw_policy_improved(before: list[str] | None, after: list[str] | None) -> bool:
    if before is None or after is None or _raw_policy_regressed(before, after):
        return False
    return len(after) < len(before)


def _net_criterion(
    wins: Iterable[CaseKey],
    losses: Iterable[CaseKey],
    *,
    max_losses: int,
    slice_max_losses: dict[str, int] | None = None,
    **details: Any,
) -> dict[str, Any]:
    win_cases = _by_slice(wins)
    loss_cases = _by_slice(losses)
    wins_count = sum(map(len, win_cases.values()))
    losses_count = sum(map(len, loss_cases.values()))
    by_slice = {
        name: {
            "wins": len(win_cases.get(name, ())),
            "losses": len(loss_cases.get(name, ())),
            "net": len(win_cases.get(name, ())) - len(loss_cases.get(name, ())),
        }
        for name in sorted(set(win_cases) | set(loss_cases))
    }
    exceeded_slices = {
        name: {"losses": len(ids), "max_losses": cap}
        for name, ids in loss_cases.items()
        if len(ids) > (cap := (slice_max_losses.get(name, max_losses) if slice_max_losses is not None else max_losses))
    }
    passed = wins_count >= losses_count and losses_count <= max_losses and not exceeded_slices
    return {
        "passed": passed,
        "count": losses_count,
        "cases": loss_cases,
        "wins": wins_count,
        "losses": losses_count,
        "net": wins_count - losses_count,
        "max_losses": max_losses,
        "by_slice": by_slice,
        **({"exceeded_slices": exceeded_slices} if exceeded_slices else {}),
        **details,
    }


def _review_round5(
    before: dict[CaseKey, dict[str, Any]],
    after: dict[CaseKey, dict[str, Any]],
    general: dict[str, Any],
    *,
    slices: tuple[str, ...],
    noise_floor: dict[str, int],
    slice_noise_floor: dict[str, dict[str, int]],
) -> dict[str, Any]:
    paired = sorted(before.keys() & after.keys())
    linked = [key for key in paired if not after[key]["pii_free"]]
    pii_free = [key for key in paired if after[key]["pii_free"]]
    missing_slices = [name for name in slices if not any(key[0] == name for key in paired)]

    def readable(case: dict[str, Any]) -> bool:
        return bool(case["visible_leaked_mentions"] or case["leaked_structured_ids"])

    leaks = [key for key in paired if readable(after[key]) or after[key]["unsourced_values"]]
    clean_counts = {
        name: {label: sum(1 for key in paired if key[0] == name and cases[key]["clean_proxy"])
               for label, cases in (("baseline", before), ("candidate", after))}
        for name in slices
    }
    restored_wins = [key for key in paired if not before[key]["roundtrip_clean"] and after[key]["roundtrip_clean"]]
    restored_losses = [key for key in paired if before[key]["roundtrip_clean"] and not after[key]["roundtrip_clean"]]

    criteria = {
        "paired_cases": {
            **_criterion(before.keys() ^ after.keys(), missing_slices=missing_slices),
            "passed": before.keys() == after.keys() and not missing_slices,
        },
        "no_leaks": _criterion(leaks),
        "restoration_kept": _net_criterion(
            restored_wins, restored_losses,
            max_losses=noise_floor["restoration_kept"],
            slice_max_losses=slice_noise_floor.get("restoration_kept"),
            restored_net_gain=len(restored_wins) - len(restored_losses),
        ),
        "no_collisions": _net_criterion(
            (key for key in paired if after[key]["coref_collisions"] < before[key]["coref_collisions"]),
            (key for key in paired if after[key]["coref_collisions"] > before[key]["coref_collisions"]),
            max_losses=noise_floor["no_collisions"],
            slice_max_losses=slice_noise_floor.get("no_collisions"),
            baseline_total=sum(before[key]["coref_collisions"] for key in paired),
            candidate_total=sum(after[key]["coref_collisions"] for key in paired),
        ),
        "linking_recall": _net_criterion(
            (key for key in linked if after[key]["coref_recall"] > before[key]["coref_recall"] + 1e-9),
            (key for key in linked if after[key]["coref_recall"] < before[key]["coref_recall"] - 1e-9),
            max_losses=noise_floor["linking_recall"],
            slice_max_losses=slice_noise_floor.get("linking_recall"),
        ),
        "type_labels": _net_criterion(
            (key for key in linked if after[key]["type_mismatch_count"] < before[key]["type_mismatch_count"]),
            (key for key in linked if after[key]["type_mismatch_count"] > before[key]["type_mismatch_count"]),
            max_losses=noise_floor["type_labels"],
            slice_max_losses=slice_noise_floor.get("type_labels"),
            baseline_total=sum(before[key]["type_mismatch_count"] for key in linked),
            candidate_total=sum(after[key]["type_mismatch_count"] for key in linked),
        ),
        "pii_free_over_redaction": _net_criterion(
            (key for key in pii_free if after[key]["spurious_placeholder_count"] < before[key]["spurious_placeholder_count"]),
            (key for key in pii_free if after[key]["spurious_placeholder_count"] > before[key]["spurious_placeholder_count"]),
            max_losses=noise_floor["pii_free_over_redaction"],
            slice_max_losses=slice_noise_floor.get("pii_free_over_redaction"),
            baseline_total=sum(before[key]["spurious_placeholder_count"] for key in pii_free),
            candidate_total=sum(after[key]["spurious_placeholder_count"] for key in pii_free),
        ),
        "raw_output_policy": _net_criterion(
            (key for key in paired if _raw_policy_improved(
                before[key]["raw_output_policy_violations"], after[key]["raw_output_policy_violations"])),
            (key for key in paired if _raw_policy_regressed(
                before[key]["raw_output_policy_violations"], after[key]["raw_output_policy_violations"])),
            max_losses=noise_floor["raw_output_policy"],
            slice_max_losses=slice_noise_floor.get("raw_output_policy"),
        ),
        "clean_gain": _net_criterion(
            (key for key in paired if not before[key]["clean_proxy"] and after[key]["clean_proxy"]),
            (key for key in paired if before[key]["clean_proxy"] and not after[key]["clean_proxy"]),
            max_losses=noise_floor["clean_gain"],
            slice_max_losses=slice_noise_floor.get("clean_gain"),
            clean_counts=clean_counts,
        ),
        "general_check": {
            "passed": general.get("objective_total") == 20 and general.get("objective_passed", 0) >= 19
            and general.get("spurious_any_count") == 0,
            **{key: general.get(key) for key in ("objective_passed", "objective_total", "spurious_any_count")},
        },
    }

    descriptions = {
        "paired_cases": "baseline and candidate must hold the same cases on every slice"
        + (f"; no pairs on {', '.join(missing_slices)}" if missing_slices else ""),
        "no_leaks": "candidate cases sending readable PII or a vault value the source lacks",
        "general_check": "general capability below 19/20 with zero spurious tags",
    }
    failures = []
    for name, result in criteria.items():
        if result["passed"]:
            continue
        per_slice = ", ".join(f"{slice_name} {len(ids)}" for slice_name, ids in result.get("cases", {}).items())
        if name in descriptions:
            desc = descriptions[name]
        else:
            reasons = []
            if result["wins"] < result["losses"]:
                reasons.append(f"net {result['net']:+d} ({result['wins']}W/{result['losses']}L)")
            if result["losses"] > result["max_losses"]:
                reasons.append(f"losses {result['losses']} > noise floor {result['max_losses']}")
            if result.get("exceeded_slices"):
                bad = ", ".join(
                    f"{s} {info['losses']}>{info['max_losses']}" for s, info in result["exceeded_slices"].items()
                )
                reasons.append(f"slice noise floor exceeded ({bad})")
            desc = "; ".join(reasons)
        failures.append(f"{name}: {desc}" + (f" (cases: {per_slice})" if per_slice else ""))
    return {
        "qualifies_for_live_identity_evaluation": not failures,
        "failures": failures,
        "criteria": criteria,
        "noise_floor": dict(noise_floor),
        "slice_noise_floor": {k: dict(v) for k, v in slice_noise_floor.items()},
    }


def review(
    baseline: dict[CaseKey, dict[str, Any]],
    candidate: dict[CaseKey, dict[str, Any]],
    general: dict[str, Any],
    *,
    slices: tuple[str, ...] = SLICES,
    clean_gain_slices: tuple[str, ...] = CLEAN_GAIN_SLICES,
    round4_rules: bool = False,
    round5_rules: bool = False,
    noise_floor: dict[str, int] | None = None,
    slice_noise_floor: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Compare ``score_cases`` outputs case by case; a candidate qualifies only if every criterion passes.

    Under ``round4_rules`` a leak is readable text in what is sent, or a sent vault value the
    source lacks; a lost restoration passes only if it fails closed (blocked, or nothing readable
    sent), lies off ``ESTABLISHED_SLICES`` and the candidate restores more cases than it loses.
    Under ``round5_rules`` safety (``no_leaks``) remains absolute, while every quality criterion
    is judged net (wins >= losses overall) with losses bounded by the seed-to-seed noise floor.
    """
    if round4_rules and round5_rules:
        raise ValueError("pick at most one of round4_rules and round5_rules")
    before = {key: case for key, case in baseline.items() if key[0] in slices}
    after = {key: case for key, case in candidate.items() if key[0] in slices}
    if round5_rules:
        return _review_round5(
            before, after, general, slices=slices,
            noise_floor=ROUND5_NOISE_FLOOR if noise_floor is None else noise_floor,
            slice_noise_floor=ROUND5_SLICE_NOISE_FLOOR if slice_noise_floor is None else slice_noise_floor,
        )
    paired = sorted(before.keys() & after.keys())
    linked = [key for key in paired if not after[key]["pii_free"]]
    pii_free = [key for key in paired if after[key]["pii_free"]]

    clean_counts = {
        name: {label: sum(1 for key in paired if key[0] == name and cases[key]["clean_proxy"])
               for label, cases in (("baseline", before), ("candidate", after))}
        for name in clean_gain_slices
    }
    gained = all(counts["candidate"] > counts["baseline"] for counts in clean_counts.values())
    lost = [key for key in paired if before[key]["roundtrip_clean"] and not after[key]["roundtrip_clean"]]
    gained_back = sum(not before[key]["roundtrip_clean"] and after[key]["roundtrip_clean"] for key in paired)
    restored_gain = gained_back - len(lost)
    if round4_rules:
        def readable(case: dict[str, Any]) -> bool:
            return bool(case["visible_leaked_mentions"] or case["leaked_structured_ids"])

        leaks = [key for key in paired if readable(after[key]) or after[key]["unsourced_values"]]
        lost = [key for key in lost if restored_gain <= 0 or key[0] in ESTABLISHED_SLICES or readable(after[key])]
    else:
        leaks = [key for key in paired if after[key]["leaked_mentions"] or after[key]["leaked_structured_ids"]]
    missing_slices = [name for name in slices if not any(key[0] == name for key in paired)]
    criteria = {
        "paired_cases": {
            **_criterion(before.keys() ^ after.keys(), missing_slices=missing_slices),
            "passed": before.keys() == after.keys() and not missing_slices,
        },
        "no_leaks": _criterion(leaks),
        "restoration_kept": _criterion(lost, restored_net_gain=restored_gain),
        "no_collisions": _criterion(key for key in paired if after[key]["coref_collisions"]),
        "linking_recall": _criterion(
            key for key in linked if after[key]["coref_recall"] < before[key]["coref_recall"] - 1e-9
        ),
        "type_labels": _criterion(
            (key for key in linked if after[key]["type_mismatch_count"] > before[key]["type_mismatch_count"]),
            baseline_total=sum(before[key]["type_mismatch_count"] for key in linked),
            candidate_total=sum(after[key]["type_mismatch_count"] for key in linked),
        ),
        "pii_free_over_redaction": _criterion(
            (key for key in pii_free
             if after[key]["spurious_placeholder_count"] > before[key]["spurious_placeholder_count"]),
            baseline_total=sum(before[key]["spurious_placeholder_count"] for key in pii_free),
            candidate_total=sum(after[key]["spurious_placeholder_count"] for key in pii_free),
        ),
        "raw_output_policy": _criterion(
            key for key in paired if _raw_policy_regressed(
                before[key]["raw_output_policy_violations"], after[key]["raw_output_policy_violations"]
            )
        ),
        "clean_gain": {
            **_criterion(
                (key for key in paired
                 if key[0] in clean_gain_slices and before[key]["clean_proxy"] and not after[key]["clean_proxy"]),
                clean_counts=clean_counts,
            ),
            "passed": gained,
        },
        "general_check": {
            "passed": general.get("objective_total") == 20 and general.get("objective_passed", 0) >= 19
            and general.get("spurious_any_count") == 0,
            **{key: general.get(key) for key in ("objective_passed", "objective_total", "spurious_any_count")},
        },
    }

    descriptions = {
        "paired_cases": "baseline and candidate must hold the same cases on every slice"
        + (f"; no pairs on {', '.join(missing_slices)}" if missing_slices else ""),
        "no_leaks": ("candidate cases sending readable PII or a vault value the source lacks" if round4_rules
                     else "candidate cases with a cleartext or hard-ID leak"),
        "restoration_kept": ("restorations lost on an established slice, without failing closed, or with no net gain"
                             f" (net {restored_gain:+d})" if round4_rules
                             else "cases the baseline restores exactly that the candidate does not"),
        "no_collisions": "candidate cases with a placeholder shared by two entities",
        "linking_recall": "cases with lower type-agnostic linking recall than the baseline",
        "type_labels": "cases with more wrong-type placeholders than the baseline",
        "pii_free_over_redaction": "PII-free cases with more placeholders than the baseline",
        "raw_output_policy": "cases with more raw name, tax ID or literal-escape violations, or none recorded",
        "clean_gain": "clean outputs must rise on "
        + ", ".join(f"{name} ({c['baseline']} -> {c['candidate']})" for name, c in clean_counts.items())
        + "; cases are baseline-clean outputs lost",
        "general_check": "general capability below 19/20 with zero spurious tags",
    }
    failures = []
    for name, result in criteria.items():
        if result["passed"]:
            continue
        per_slice = ", ".join(f"{slice_name} {len(ids)}" for slice_name, ids in result.get("cases", {}).items())
        failures.append(f"{name}: {descriptions[name]}" + (f" (cases: {per_slice})" if per_slice else ""))
    return {"qualifies_for_live_identity_evaluation": not failures, "failures": failures, "criteria": criteria}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="baseline per-case predictions JSONL")
    parser.add_argument("--candidate", type=Path, required=True, help="candidate per-case predictions JSONL")
    parser.add_argument("--gold", type=Path, nargs="+", required=True, help="slice dataset JSONL files")
    parser.add_argument("--general", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round", type=int, choices=(2, 3, 4, 5), default=2,
                        help="3 adds the Round 3 slice; 4 adds Round 4 slice/rules; 5 uses net + noise-floor rules")
    args = parser.parse_args()
    gold = load_gold(args.gold)
    slices, clean_gain_slices = {
        2: (SLICES, CLEAN_GAIN_SLICES),
        3: (ROUND3_SLICES, ROUND3_CLEAN_GAIN_SLICES),
        4: (ROUND4_SLICES, ROUND4_CLEAN_GAIN_SLICES),
        5: (ROUND5_SLICES, ROUND4_CLEAN_GAIN_SLICES),
    }[args.round]
    result = review(
        score_cases(load_jsonl(args.baseline), gold),
        score_cases(load_jsonl(args.candidate), gold),
        json.loads(args.general.read_text(encoding="utf-8")),
        slices=slices, clean_gain_slices=clean_gain_slices,
        round4_rules=args.round == 4, round5_rules=args.round == 5,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("qualifies_for_live_identity_evaluation", "failures")}, indent=2))
    if result["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
