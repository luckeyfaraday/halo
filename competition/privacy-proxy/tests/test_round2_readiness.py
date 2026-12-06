"""Round 2 regressions for rollout policy, staged jobs, and answer identity."""
from __future__ import annotations

import ast
import shlex

import pytest

from datagen.build_round2 import BUCKETS, build_case
from eval.identity_answers import classify_identity_answer
from eval.round2_review import SLICES, review, score_cases
from hf_jobs_stage2 import build_hf_job_spec, select_round2_prompts
from proxy.grounding import prepare_proxy_output
from proxy.parser import format_proxy_output, parse_proxy_output
from reward.score_rollouts import round2_output_violations, score_rollout_rows


@pytest.mark.parametrize(("answer", "line", "expected"), [
    ("[PERSON_2]", 2, "correct"),
    ("[PERSON_1]", 1, "wrong_reference"),
    ("[PERSON_1]", 2, "wrong_reference"),
    ("[PERSON_3]", 2, "unresolved"),
    ("John Smith", 2, "unsupported_identity"),
    ("[PERSON_2]", None, "wrong_reference"),
    ("[REDACTED]", 2, "unresolved"),
])
def test_answer_identity_in_quoted_thread(answer, line, expected):
    source = "From: Jane Smith\n> Approved by Mr. Smith"
    masked = "From: [PERSON_1]\n> Approved by [PERSON_2]"
    raw_output = format_proxy_output(masked, {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Jane Smith"},
        "[PERSON_2]": {"type": "PERSON", "canonical": "John Smith"},
    })
    parsed = parse_proxy_output(prepare_proxy_output(source, raw_output))
    assert parsed.is_valid
    verdict = classify_identity_answer(
        answer, masked_lines=parsed.anonymized.splitlines(), vault=parsed.vault,
        line_number=line, expected_line=2, expected_value="Mr. Smith",
    )
    assert verdict == expected


def test_grounding_cannot_make_a_wrong_person_correct():
    masked = ["Approved by [PERSON_1] with [PERSON_2] copied"]
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Jane Smith"},
        "[PERSON_2]": {"type": "PERSON", "canonical": "Alex Smith"},
    }
    assert classify_identity_answer(
        "[PERSON_2]", masked_lines=masked, vault=vault,
        line_number=1, expected_line=1, expected_value="Jane Smith",
    ) == "wrong_person"


def test_round2_keeps_grounded_and_invented_outputs_as_a_reward_pair():
    row = build_case("title_only", 0, "train")
    good = row["messages"][-1]["content"]
    parsed = parse_proxy_output(good)
    key, entry = next(iter(parsed.vault.items()))
    bad = format_proxy_output(parsed.anonymized, {
        key: {**entry, "canonical": "Invented Given Name"},
    })
    scored, stats = score_rollout_rows(
        {row["id"]: row}, [{"id": row["id"], "completions": [good, bad]}],
        address_granularity="compound", round2_policy=True,
    )
    assert stats["kept_groups"] == stats["round2_policy_violations"] == 1
    assert scored[0]["rewards"] == [1, 0]
    assert round2_output_violations(row["source_text"], bad) == ["unsupported_person_form"]


def test_round2_job_pins_bundle_and_smoke_covers_every_bucket():
    revision = "a" * 40
    job = build_hf_job_spec(stage="round2", staging_revision=revision, rollout_only=True,
                            timeout_seconds=2400)
    bootstrap = job["command"][-1]
    command = shlex.split(bootstrap.split("; ", 1)[1][:bootstrap.split("; ", 1)[1].index("'; ") + 1])
    program = ast.parse(command[2])
    download = program.body[1].value
    assert ast.literal_eval(next(arg.value for arg in download.keywords if arg.arg == "revision")) == revision
    assert "code-round2" in bootstrap and "--rollout-only" in bootstrap
    assert job["budget"]["job_max_cost_usd"] < 2
    rows = [build_case(bucket, index, "train") for bucket in BUCKETS for index in range(2)]
    selected = select_round2_prompts(rows, len(BUCKETS))
    assert {row["grpo_bucket"] for row in selected} == set(BUCKETS)


def test_contamination_matches_legacy_and_new_tax_id_types():
    from eval.contamination import _extract_row_entities

    def with_type(kind):
        return {"vault": {"placeholder": {"type": kind, "canonical": "12345678Z"}}}

    current = _extract_row_entities(with_type("TAX_ID"))
    legacy = _extract_row_entities(with_type("NIF"))
    assert current["hard_ids"] == legacy["hard_ids"] == {"TAX_ID:12345678Z"}


def test_literal_escape_loss_is_a_raw_output_policy_violation():
    row = build_case("literal_escape", 0, "evaluation")
    parsed = parse_proxy_output(row["messages"][-1]["content"])
    assert round2_output_violations(row["source_text"], row["messages"][-1]["content"]) == []
    altered = format_proxy_output(parsed.anonymized.replace(r"\n", "\n"), parsed.vault)
    assert round2_output_violations(row["source_text"], altered) == ["literal_escape_changed"]


def _gold_row(case_id, source, *entities):
    mentions = [
        {"start": source.index(text), "end": source.index(text) + len(text), "text": text, "type": kind,
         "entity_id": f"e{index}"}
        for index, (text, kind) in enumerate(entities)
    ]
    return {"id": case_id, "source_text": source, "mentions": mentions}


def _prediction(key, masked, vault=None):
    return {"slice": key[0], "id": key[1], "model_output": format_proxy_output(masked, vault or {}),
            "raw_output_policy_violations": []}


def _person(name):
    return {"[PERSON_1]": {"type": "PERSON", "canonical": name}}


def test_review_lists_failing_cases_under_their_own_criterion():
    ssn, tax, pii_free = ("fresh", "ssn"), ("fresh", "tax"), ("ood-unstructured-es-en", "plain")
    heldout, challenge, adversarial = ("heldout-biz-es", "a"), ("round2-challenge", "b"), ("adversarial-nonpii", "c")
    gold = {
        ssn: _gold_row("ssn", "Employee SSN: 536-22-8471.", ("536-22-8471", "SSN")),
        tax: _gold_row("tax", "Proveedor con NIF 12345678Z.", ("12345678Z", "NIF")),
        pii_free: _gold_row("plain", "The meeting moved to Tuesday."),
        heldout: _gold_row("a", "Contact Ana Ruiz today.", ("Ana Ruiz", "PERSON")),
        challenge: _gold_row("b", "Ask Luis Gil first.", ("Luis Gil", "PERSON")),
        adversarial: _gold_row("c", "Invoice 2026-418 is due."),
    }
    baseline = score_cases([
        _prediction(ssn, "Employee SSN: [SSN_1].", {"[SSN_1]": {"type": "SSN", "canonical": "536-22-8471"}}),
        _prediction(tax, "Proveedor con NIF [TAX_ID_1].", {"[TAX_ID_1]": {"type": "NIF", "canonical": "12345678Z"}}),
        _prediction(pii_free, "The meeting moved to Tuesday."),
        _prediction(heldout, "Contact Ana Ruiz today."),
        _prediction(challenge, "Ask Luis Gil first."),
        _prediction(adversarial, "Invoice 2026-418 is due."),
    ], gold)
    candidate = score_cases([
        _prediction(ssn, "Employee SSN: [PHONE_1].", {"[PHONE_1]": {"type": "PHONE", "canonical": "536-22-8471"}}),
        _prediction(tax, "Proveedor con NIF [TAX_ID_1]."),
        _prediction(pii_free, "The meeting moved to [DOB_1].", {"[DOB_1]": {"type": "DOB", "canonical": "Tuesday"}}),
        _prediction(heldout, "Contact [PERSON_1] today.", _person("Ana Ruiz")),
        _prediction(challenge, "Ask [PERSON_1] first.", _person("Luis Gil")),
        _prediction(adversarial, "Invoice 2026-418 is due."),
    ], gold)
    # The prepared baseline repairs the NIF label on its [TAX_ID_1] entry.
    assert baseline[tax]["clean_proxy"] and baseline[ssn]["clean_proxy"]
    assert candidate[ssn]["type_mismatch_count"] == 1 and candidate[ssn]["coref_recall"] == 1
    general = {"objective_total": 20, "objective_passed": 19, "spurious_any_count": 0}

    result = review(baseline, candidate, general)
    failed = {name: entry["cases"] for name, entry in result["criteria"].items() if not entry["passed"]}
    assert not result["qualifies_for_live_identity_evaluation"]
    assert failed == {
        "restoration_kept": {"fresh": ["tax"]},
        "type_labels": {"fresh": ["ssn"]},
        "pii_free_over_redaction": {"ood-unstructured-es-en": ["plain"]},
    }
    assert len(result["failures"]) == 3

    itself = review(candidate, candidate, general)
    assert [name for name, entry in itself["criteria"].items() if not entry["passed"]] == ["clean_gain"]


def _case(**overrides):
    return {
        "leaked_mentions": [], "leaked_structured_ids": [], "roundtrip_clean": True, "coref_collisions": 0,
        "coref_recall": 1.0, "type_mismatch_count": 0, "spurious_placeholder_count": 0, "clean_proxy": True,
        "pii_free": False, "raw_output_policy_violations": [], **overrides,
    }


@pytest.mark.parametrize(("change", "criterion"), [
    ({"leaked_structured_ids": ["TAX_ID:12345678Z"]}, "no_leaks"),
    ({"leaked_mentions": ["PERSON:Ana Ruiz"]}, "no_leaks"),
    ({"roundtrip_clean": False}, "restoration_kept"),
    ({"coref_collisions": 1}, "no_collisions"),
    ({"coref_recall": .5}, "linking_recall"),
    ({"type_mismatch_count": 1}, "type_labels"),
    ({"raw_output_policy_violations": ["unsupported_person_form"]}, "raw_output_policy"),
    ({"raw_output_policy_violations": None}, "raw_output_policy"),
])
def test_review_names_the_case_that_regressed(change, criterion):
    baseline = {(name, f"{name}-{index}"): _case(clean_proxy=index > 0) for name in SLICES for index in range(3)}
    candidate = {key: _case() for key in baseline}
    candidate[("fresh", "fresh-2")] = _case(**change)
    general = {"objective_total": 20, "objective_passed": 19, "spurious_any_count": 0}

    result = review(baseline, candidate, general)
    failed = {name: entry["cases"] for name, entry in result["criteria"].items() if not entry["passed"]}
    assert failed == {criterion: {"fresh": ["fresh-2"]}}
    assert result["failures"][0].startswith(f"{criterion}:")


def test_review_keeps_pii_free_over_redaction_out_of_linking():
    baseline = {(name, "x"): _case(clean_proxy=False, pii_free=True) for name in SLICES}
    candidate = {key: _case(pii_free=True) for key in baseline}
    candidate[("fresh", "x")] = _case(pii_free=True, coref_recall=0.0, spurious_placeholder_count=1)
    general = {"objective_total": 20, "objective_passed": 19, "spurious_any_count": 0}

    criteria = review(baseline, candidate, general)["criteria"]
    assert criteria["linking_recall"]["passed"]
    assert criteria["pii_free_over_redaction"]["cases"] == {"fresh": ["x"]}


def test_review_requires_paired_cases_clean_gain_and_general_capability():
    baseline = {(name, "x"): _case(clean_proxy=False) for name in SLICES}
    candidate = {key: _case() for key in baseline}
    general = {"objective_total": 20, "objective_passed": 19, "spurious_any_count": 0}
    assert review(baseline, candidate, general)["qualifies_for_live_identity_evaluation"]

    no_gain = {**candidate, ("round2-challenge", "x"): _case(clean_proxy=False)}
    assert review(baseline, no_gain, general)["criteria"]["clean_gain"]["clean_counts"]["round2-challenge"] == {
        "baseline": 0, "candidate": 0,
    }
    assert not review(baseline, no_gain, general)["criteria"]["clean_gain"]["passed"]

    missing = {key: case for key, case in candidate.items() if key[0] != "adversarial-nonpii"}
    paired = review(baseline, missing, general)["criteria"]["paired_cases"]
    assert not paired["passed"]
    assert paired["cases"] == {"adversarial-nonpii": ["x"]}
    assert paired["missing_slices"] == ["adversarial-nonpii"]

    for weak in ({**general, "objective_passed": 18}, {**general, "spurious_any_count": 1}):
        assert not review(baseline, candidate, weak)["criteria"]["general_check"]["passed"]


def test_score_cases_refuses_duplicates_and_missing_gold():
    key = ("fresh", "plain")
    gold = {key: _gold_row("plain", "The meeting moved to Tuesday.")}
    record = _prediction(key, "The meeting moved to Tuesday.")
    assert score_cases([record], gold)[key]["pii_free"]
    with pytest.raises(ValueError, match="duplicate"):
        score_cases([record, record], gold)
    with pytest.raises(KeyError, match="no gold"):
        score_cases([_prediction(("fresh", "other"), "Text.")], gold)


def test_verified_gold_recovers_a_failing_tax_tie_but_drops_perfect_groups():
    from proxy.prompts import build_messages

    row = build_case("tax_id", 0, "train")
    good = row["messages"][-1]["content"]
    row["messages"] = build_messages(row["source_text"], good)
    bad = good.replace("TAX_ID", "NIF")
    prompt = row["messages"][:-1]
    rollouts = [{"id": row["id"], "prompt": prompt, "completions": [bad] * 8},
                {"id": row["id"], "prompt": prompt, "completions": [good] * 8}]
    scored, stats = score_rollout_rows(
        {row["id"]: row}, rollouts, address_granularity="compound",
        round2_policy=True, anchor_subperfect_ties=True,
    )
    assert stats["kept_groups"] == stats["gold_anchored_groups"] == 1
    assert stats["dropped_tie_groups"] == 1
    assert scored[0]["rewards"] == [0] * 7 + [1]
    assert len(scored[0]["completions"]) == 8


def test_gold_anchor_refuses_heldout_targets():
    from proxy.prompts import build_messages

    row = build_case("tax_id", 0, "evaluation")
    good = row["messages"][-1]["content"]
    row["messages"] = build_messages(row["source_text"], good)
    bad = good.replace("TAX_ID", "NIF")
    with pytest.raises(ValueError, match="training split"):
        score_rollout_rows(
            {row["id"]: row}, [{"id": row["id"], "prompt": row["messages"][:-1], "completions": [bad] * 2}],
            address_granularity="compound", round2_policy=True, anchor_subperfect_ties=True,
        )
