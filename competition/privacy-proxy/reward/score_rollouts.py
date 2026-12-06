#!/usr/bin/env python3
"""Offline GRPO rollout scorer emitting Halo 1.3.0's exact conversational schema.

Reads a gold dataset JSONL (containing `id`, `source_text`, `mentions`) and a
sampled rollouts JSONL whose `completions` may be either plain strings (`list[str]`)
or Halo 1.3.0 chat-message lists (`list[list[{"role", "content"}]]`).

Scores every completion deterministically via `reward.scorer.score_proxy_output`,
asserts every prompt carries the fixed date-free `PRIVACY_PROXY_SYSTEM_PROMPT`,
drops all-tie groups (zero GRPO advantage) unless `--keep-ties` is set, writes
exact Halo 1.3.0 offline-GRPO training rows (`{"prompt", "completions", "rewards"}`)
to `--output`, and writes per-item diagnostic breakdowns to a sidecar JSONL file.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from proxy.prompts import LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT, PRIVACY_PROXY_SYSTEM_PROMPT, build_messages
from proxy.grounding import _source_form, build_source_check, prepare_proxy_output
from proxy.outbound_guard import content_retention
from proxy.parser import parse_proxy_output
from proxy.prompts import TAX_ID_TYPES
from reward.scorer import score_proxy_output


def extract_completion_text(completion: Any) -> str:
    """Extract assistant completion text from either a plain string or Halo chat-message list."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        if not completion:
            raise ValueError("Empty completion message list in offline GRPO rollout.")
        last = completion[-1]
        if not isinstance(last, dict) or not isinstance(last.get("content"), str):
            raise ValueError(
                f"Halo chat-message completion must end with a dict carrying string 'content', got {last!r}"
            )
        return last["content"]
    if isinstance(completion, dict) and isinstance(completion.get("content"), str):
        return completion["content"]
    raise ValueError(
        f"Unsupported completion shape {type(completion).__name__!r}; expected str or list[dict]."
    )


def validate_and_resolve_prompt(row: dict[str, Any], gold: dict[str, Any]) -> list[dict[str, str]]:
    """Resolve the conversational prompt and assert it carries the fixed date-free system prompt."""
    if "prompt" in row and row["prompt"] is not None:
        raw_prompt = row["prompt"]
    elif "messages" in row and row["messages"] is not None:
        raw_prompt = list(row["messages"])
        while raw_prompt and isinstance(raw_prompt[-1], dict) and raw_prompt[-1].get("role") == "assistant":
            raw_prompt.pop()
    else:
        return build_messages(gold["source_text"], system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT)

    if not isinstance(raw_prompt, list) or not raw_prompt:
        raise ValueError(
            f"Rollout row {row.get('id', '?')!r}: 'prompt' must be a non-empty list of chat message dicts."
        )

    normalized: list[dict[str, str]] = []
    for msg in raw_prompt:
        if not isinstance(msg, dict) or not isinstance(msg.get("role"), str) or not isinstance(msg.get("content"), str):
            raise ValueError(
                f"Rollout row {row.get('id', '?')!r}: every prompt message must have string 'role' and 'content'."
            )
        normalized.append({"role": msg["role"], "content": msg["content"]})

    has_fixed_system = any(
        m["role"] == "system" and m["content"] in (PRIVACY_PROXY_SYSTEM_PROMPT, LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT)
        for m in normalized
    )
    if not has_fixed_system:
        raise ValueError(
            f"Rollout row {row.get('id', '?')!r}: prompt is missing the fixed PRIVACY_PROXY_SYSTEM_PROMPT "
            "(required for Ministral 3 so chat templates never inject calendar dates)."
        )
    if not any(m["role"] == "user" for m in normalized):
        raise ValueError(f"Rollout row {row.get('id', '?')!r}: prompt is missing a 'user' message.")
    return normalized


def round2_output_violations(source: str, output: str) -> list[str]:
    """Check the raw model output before deterministic vault repair."""
    parsed = parse_proxy_output(output)
    violations: set[str] = set()
    if parsed.valid_xml:
        for literal in (r"\n", r"\t"):
            if parsed.anonymized.count(literal) != source.count(literal):
                violations.add("literal_escape_changed")
    for entry in parsed.vault.values():
        if not isinstance(entry, dict):
            continue
        entity_type = str(entry.get("type", "")).strip().upper()
        if entity_type in TAX_ID_TYPES and entity_type != "TAX_ID":
            violations.add("legacy_tax_id_type")
        if entity_type == "PERSON":
            aliases = entry.get("aliases", [])
            forms = [entry.get("canonical"), *(aliases if isinstance(aliases, list) else [])]
            if any(not isinstance(form, str) or not form.strip() or _source_form(form.strip(), source) is None
                   for form in forms):
                violations.add("unsupported_person_form")
    return sorted(violations)


# Round 3 charges a raw-output violation instead of zeroing it. The proxy repairs the first two
# deterministically; a changed literal escape alters the restored text, so it also loses clean status.
ROUND3_PENALTIES = {"legacy_tax_id_type": 0.05, "unsupported_person_form": 0.10, "literal_escape_changed": 0.20}
# Keeps every penalized output above a hard-gated one (missing vault key, leak, unrestorable placeholder).
ROUND3_REWARD_FLOOR = 0.01


# Round 4 ranks every clean output above every other: a clean output scores in
# (ROUND4_CLEAN_BASE, 1] and any other output in [0, ROUND4_CLEAN_BASE], penalties applied inside the band.
ROUND4_CLEAN_BASE = 0.5
# Share of the source's non-PII words an output must keep; a translation keeps the length but not the words.
ROUND4_MIN_CONTENT_RETENTION = 0.9


def unsourced_vault_values(source: str, output: str) -> list[str]:
    """Return the raw vault values (canonicals and aliases of any type) the source does not hold."""
    holds = build_source_check(source)
    values = []
    for entry in parse_proxy_output(output).vault.values():
        if not isinstance(entry, dict):
            continue
        aliases = entry.get("aliases")
        for value in (entry.get("canonical"), *(aliases if isinstance(aliases, list) else ())):
            if isinstance(value, str) and not holds(value):
                values.append(value)
    return values


def _round4_reward(breakdown: dict[str, Any], violations: list[str], source: str, completion: str, prepared: str) -> float:
    """Zero a rewrite of the non-PII text or any vault value the source lacks; otherwise band by clean status."""
    parsed = parse_proxy_output(prepared)
    retention = content_retention(source, parsed.anonymized, parsed.vault)[0] if parsed.valid_json else 0.0
    unsourced = unsourced_vault_values(source, completion)
    failures = (["vault_value_not_in_source"] if unsourced else []) + (
        ["non_pii_content_changed"] if retention < ROUND4_MIN_CONTENT_RETENTION else [])
    breakdown.update(content_retention=round(retention, 6), unsourced_vault_values=unsourced)
    if failures:
        breakdown.update(clean_proxy=False, hard_gate_triggered=True)
        breakdown["hard_gate_reasons"].extend(failures)
        return 0.0
    score = max(0.0, breakdown["total_reward"] - sum(ROUND3_PENALTIES[name] for name in violations))
    if breakdown["clean_proxy"]:
        return ROUND4_CLEAN_BASE + (1 - ROUND4_CLEAN_BASE) * max(ROUND3_REWARD_FLOOR, score)
    return ROUND4_CLEAN_BASE * score


def score_rollout_completion(
    gold: dict[str, Any], completion: str, *, address_granularity: str, round2_policy: bool,
    round3_policy: bool = False, round4_policy: bool = False,
) -> dict[str, Any]:
    """Score one completion under at most one rollout policy.

    Rounds 3 and 4 score the proxy-prepared output (deterministic label, line-ending and
    grounding repairs; never the outbound guard), so a leak in the model output still counts.
    """
    if round2_policy + round3_policy + round4_policy > 1:
        raise ValueError("Choose one rollout policy")
    prepared = round3_policy or round4_policy
    scored_output = prepare_proxy_output(gold["source_text"], completion) if prepared else completion
    breakdown = score_proxy_output(
        gold["source_text"], scored_output, gold["mentions"],
        address_granularity=address_granularity,  # type: ignore[arg-type]
    ).to_dict()
    checked = round2_policy or prepared
    violations = round2_output_violations(gold["source_text"], completion) if checked else []
    if "literal_escape_changed" in violations and prepared:
        breakdown["clean_proxy"] = False
    penalty = 0.0
    if round4_policy:
        penalty = sum(ROUND3_PENALTIES[name] for name in violations)
        breakdown["total_reward"] = round(
            _round4_reward(breakdown, violations, gold["source_text"], completion, scored_output), 6)
    elif round3_policy:
        if violations and breakdown["total_reward"] > 0:
            penalty = sum(ROUND3_PENALTIES[name] for name in violations)
            breakdown["total_reward"] = round(max(ROUND3_REWARD_FLOOR, breakdown["total_reward"] - penalty), 6)
    elif violations:
        breakdown.update(total_reward=0.0, clean_proxy=False, hard_gate_triggered=True)
        breakdown["hard_gate_reasons"].extend(violations)
    breakdown["round2_policy_violations"] = violations
    breakdown["policy_penalty"] = round(penalty, 6)
    return breakdown


def score_rollout_rows(
    gold_by_id: dict[str, dict[str, Any]],
    rollout_rows: list[dict[str, Any]],
    *,
    drop_ties: bool = True,
    tie_eps: float = 1e-6,
    address_granularity: str = "strict",
    breakdowns_out: list[dict[str, Any]] | None = None,
    round2_policy: bool = False,
    anchor_subperfect_ties: bool = False,
    round3_policy: bool = False,
    round4_policy: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score rollouts and return Halo 1.3.0 offline-GRPO rows (`prompt`, `completions`, `rewards`).

    Under ``round3_policy`` or ``round4_policy`` a tied group is anchored only when no sampled
    completion is clean after proxy preparation, so an output the proxy already repairs is never
    pushed down.
    """
    policy = {"round2_policy": round2_policy, "round3_policy": round3_policy, "round4_policy": round4_policy}
    prepared = round3_policy or round4_policy
    if anchor_subperfect_ties and not any(policy.values()):
        raise ValueError("Gold anchors require the Round 2, 3 or 4 output policy")
    scored: list[dict[str, Any]] = []
    dropped_ties = 0
    missing_ids = 0
    total_completions = 0
    clean_completions = 0
    reward_sum = 0.0
    policy_violations = 0
    anchored_groups = 0

    for row in rollout_rows:
        item_id = str(row["id"])
        gold = gold_by_id.get(item_id)
        if gold is None:
            missing_ids += 1
            continue

        prompt_msgs = validate_and_resolve_prompt(row, gold)

        raw_completions = row.get("completions", [])
        if not isinstance(raw_completions, list):
            raise ValueError(f"Rollout row {item_id!r}: 'completions' must be a list.")

        completion_texts: list[str] = []
        rewards: list[float] = []
        breakdowns: list[dict[str, Any]] = []
        for comp in raw_completions:
            comp_text = extract_completion_text(comp)
            breakdown = score_rollout_completion(gold, comp_text, address_granularity=address_granularity, **policy)
            policy_violations += bool(breakdown["round2_policy_violations"])

            r = float(breakdown["total_reward"])
            if not math.isfinite(r):
                raise ValueError(f"Non-finite reward {r!r} for rollout row {item_id!r}.")
            completion_texts.append(comp_text)
            rewards.append(r)
            breakdowns.append(breakdown)
            total_completions += 1
            reward_sum += r
            if breakdown["clean_proxy"]:
                clean_completions += 1

        gold_anchor_added = False
        sampled_tie = bool(rewards) and max(rewards) - min(rewards) <= tie_eps
        genuine_failure = not (prepared and any(b["clean_proxy"] for b in breakdowns))
        if (anchor_subperfect_ties and sampled_tie and genuine_failure and len(rewards) > 1
                and max(rewards) < 1 - tie_eps):
            if gold.get("split") not in {"train", "grpo_prompts_v1"}:
                raise ValueError(f"{item_id}: gold anchors require a training split")
            messages = gold.get("messages", [])
            if (not messages or messages[-1].get("role") != "assistant"
                    or messages[:-1] != prompt_msgs):
                raise ValueError(f"{item_id}: gold completion does not match the sampled prompt")
            target = extract_completion_text(messages[-1])
            target_score = score_rollout_completion(gold, target, address_granularity=address_granularity, **policy)
            if target_score["clean_proxy"] and target_score["total_reward"] > max(rewards) + tie_eps:
                # Keep group size fixed and preserve genuine sampled negatives.
                completion_texts[-1] = target
                rewards[-1] = target_score["total_reward"]
                breakdowns[-1] = target_score
                anchored_groups += 1
                gold_anchor_added = True

        is_tie = bool(rewards) and (max(rewards) - min(rewards) <= tie_eps)
        if breakdowns_out is not None:
            breakdowns_out.append({
                "id": item_id,
                "rewards": rewards,
                "dropped_tie": bool(drop_ties and is_tie),
                "gold_anchor_added": gold_anchor_added,
                "breakdowns": breakdowns,
            })

        if drop_ties and is_tie:
            dropped_ties += 1
            continue

        # Exact Halo 1.3.0 offline GRPO row schema (scripts/training/grpo/offline.py).
        scored.append({
            "prompt": prompt_msgs,
            "completions": [[{"role": "assistant", "content": txt}] for txt in completion_texts],
            "rewards": rewards,
        })

    stats = {
        "input_groups": len(rollout_rows),
        "kept_groups": len(scored),
        "dropped_tie_groups": dropped_ties,
        "missing_gold_ids": missing_ids,
        "total_completions": total_completions,
        "mean_reward": round(reward_sum / max(total_completions, 1), 4),
        "clean_proxy_rate": round(clean_completions / max(total_completions, 1), 4),
    }
    if any(policy.values()):
        stats["round2_policy_violations"] = policy_violations
        stats["gold_anchored_groups"] = anchored_groups
        stats["sampled_mean_reward_excluding_gold"] = stats["mean_reward"]
    return scored, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score Offline GRPO rollouts deterministically into Halo 1.3.0 JSONL schema."
    )
    parser.add_argument("--gold", type=Path, required=True, help="Gold dataset JSONL with id/source_text/mentions")
    parser.add_argument("--rollouts", type=Path, required=True, help="Sampled completions JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Halo 1.3.0 offline-GRPO JSONL output path")
    parser.add_argument(
        "--breakdowns-out",
        type=Path,
        default=None,
        help="Sidecar JSONL for per-completion diagnostic breakdowns (default: <output>.breakdowns.jsonl)",
    )
    parser.add_argument("--no-breakdowns-sidecar", action="store_true", help="Skip writing sidecar breakdowns JSONL")
    parser.add_argument("--keep-ties", action="store_true", help="Keep all-tie groups (default: drop ties)")
    parser.add_argument(
        "--address-granularity",
        choices=("strict", "compound"),
        default="strict",
        help="Address span-granularity rule ('strict' default; 'compound' collapses adjacent ADDRESS+{ZIPCODE,CITY,STATE})",
    )
    parser.add_argument("--round2-policy", action="store_true", help="Require source-grounded names and TAX_ID outputs.")
    parser.add_argument("--round3-policy", action="store_true",
                        help="Score the proxy-prepared output and penalize raw violations instead of zeroing them.")
    parser.add_argument("--round4-policy", action="store_true",
                        help="Rank clean outputs above all others; zero rewritten non-PII text and unsourced vault values.")
    parser.add_argument("--anchor-subperfect-ties", action="store_true",
                        help="Replace one sampled completion with verified training gold in failing tied groups")
    args = parser.parse_args(argv)

    gold_by_id: dict[str, dict[str, Any]] = {}
    with args.gold.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                gold_by_id[str(obj["id"])] = obj

    rollout_rows: list[dict[str, Any]] = []
    with args.rollouts.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rollout_rows.append(json.loads(line))

    sidecar_rows: list[dict[str, Any]] = []
    scored, stats = score_rollout_rows(
        gold_by_id,
        rollout_rows,
        drop_ties=not args.keep_ties,
        address_granularity=args.address_granularity,
        breakdowns_out=sidecar_rows,
        round2_policy=args.round2_policy,
        anchor_subperfect_ties=args.anchor_subperfect_ties,
        round3_policy=args.round3_policy,
        round4_policy=args.round4_policy,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in scored:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if not args.no_breakdowns_sidecar:
        sidecar_path = args.breakdowns_out or args.output.with_name(args.output.stem + ".breakdowns.jsonl")
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        with sidecar_path.open("w", encoding="utf-8") as fh:
            for srow in sidecar_rows:
                fh.write(json.dumps(srow, ensure_ascii=False) + "\n")
        stats["breakdowns_sidecar"] = str(sidecar_path)

    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
