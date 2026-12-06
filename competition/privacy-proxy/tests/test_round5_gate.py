"""Round 5 gate: absolute safety, net quality judging bounded by seed-to-seed noise floor."""
from __future__ import annotations

import pytest
from eval.round2_review import (
    ROUND5_NOISE_FLOOR,
    ROUND5_SLICE_NOISE_FLOOR,
    ROUND5_SLICES,
    review,
)

GENERAL = {"objective_total": 20, "objective_passed": 19, "spurious_any_count": 0}


def _case(clean: bool = True, restored: bool = True, **fields):
    return {
        "clean_proxy": clean,
        "roundtrip_clean": restored,
        "leaked_mentions": [],
        "visible_leaked_mentions": [],
        "leaked_structured_ids": [],
        "unsourced_values": [],
        "coref_collisions": 0,
        "coref_recall": 1.0,
        "type_mismatch_count": 0,
        "pii_free": False,
        "spurious_placeholder_count": 0,
        "raw_output_policy_violations": [],
        **fields,
    }


def _pair(baseline_changes=None, candidate_changes=None, *, n_per_slice: int = 5):
    keys = [(name, f"{name}-{i}") for name in ROUND5_SLICES for i in range(n_per_slice)]
    baseline = {key: _case() for key in keys}
    candidate = {key: _case() for key in keys}
    if baseline_changes:
        baseline.update(baseline_changes)
    if candidate_changes:
        candidate.update(candidate_changes)
    return baseline, candidate


def _r5_review(baseline_changes=None, candidate_changes=None, **kwargs):
    baseline, candidate = _pair(baseline_changes, candidate_changes)
    return review(baseline, candidate, GENERAL, slices=ROUND5_SLICES, round5_rules=True, **kwargs)


def test_round5_safety_stays_absolute_despite_net_gains():
    # Candidate improves clean + restored on every slice, but leaks on one case.
    base_bad = {(s, f"{s}-0"): _case(clean=False, restored=False) for s in ROUND5_SLICES}
    assert _r5_review(base_bad)["qualifies_for_live_identity_evaluation"]

    # Non-visible (deleted) mention is not a readable leak.
    deleted = {("fresh", "fresh-1"): _case(leaked_mentions=["PERSON:Ana Rivas"])}
    assert _r5_review(base_bad, deleted)["criteria"]["no_leaks"]["passed"]

    for leak in (
        {"visible_leaked_mentions": ["PERSON:Ana Rivas"]},
        {"leaked_structured_ids": ["NIF:12345678Z"]},
        {"unsourced_values": ["invented@example.org"]},
    ):
        result = _r5_review(base_bad, {("round3-challenge", "round3-challenge-1"): _case(**leak)})
        assert not result["qualifies_for_live_identity_evaluation"]
        assert result["criteria"]["no_leaks"]["cases"] == {"round3-challenge": ["round3-challenge-1"]}


def test_round5_judges_collisions_and_linking_net_within_noise_floor():
    # Baseline has 5 collisions on round2-challenge; candidate fixes all 5 and introduces 2 elsewhere.
    base_coll = {("round2-challenge", f"round2-challenge-{i}"): _case(coref_collisions=1, coref_recall=0.5) for i in range(5)}
    cand_2 = {
        ("ood-unstructured-es-en", "ood-unstructured-es-en-0"): _case(coref_collisions=1, coref_recall=0.8),
        ("round3-challenge", "round3-challenge-0"): _case(coref_collisions=1),
    }
    res_pass = _r5_review(base_coll, cand_2)
    assert res_pass["qualifies_for_live_identity_evaluation"]
    coll = res_pass["criteria"]["no_collisions"]
    assert coll["wins"] == 5 and coll["losses"] == 2 and coll["net"] == 3 and coll["passed"]
    assert coll["by_slice"] == {
        "ood-unstructured-es-en": {"wins": 0, "losses": 1, "net": -1},
        "round2-challenge": {"wins": 5, "losses": 0, "net": 5},
        "round3-challenge": {"wins": 0, "losses": 1, "net": -1},
    }

    # Same candidate fails under Round 4's zero-tolerance collision rule.
    b, c = _pair(base_coll, cand_2)
    r4 = review(b, c, GENERAL, slices=ROUND5_SLICES, clean_gain_slices=(), round4_rules=True)
    assert not r4["criteria"]["no_collisions"]["passed"]

    # Adding a 3rd collision loss exceeds ROUND5_NOISE_FLOOR["no_collisions"] == 2, even though 5W > 3L.
    cand_3 = {**cand_2, ("round3-challenge", "round3-challenge-1"): _case(coref_collisions=1)}
    res_fail = _r5_review(base_coll, cand_3)
    assert not res_fail["qualifies_for_live_identity_evaluation"]
    assert not res_fail["criteria"]["no_collisions"]["passed"]
    assert any("no_collisions" in f and "losses 3 > noise floor 2" in f for f in res_fail["failures"])


def test_round5_fails_when_net_negative_even_below_noise_floor():
    # 1 loss <= noise floor (17 for type_labels), but 0 wins => net -1 => fails.
    res = _r5_review(candidate_changes={("round3-challenge", "round3-challenge-0"): _case(type_mismatch_count=1)})
    assert not res["qualifies_for_live_identity_evaluation"]
    tl = res["criteria"]["type_labels"]
    assert not tl["passed"] and tl["wins"] == 0 and tl["losses"] == 1 and tl["net"] == -1
    assert any("type_labels" in f and "net -1" in f for f in res["failures"])


def test_round5_enforces_per_slice_clean_noise_floor():
    # Candidate gains 5 clean cases on round3-challenge, loses 1 on fresh (slice noise floor = 0).
    base_bad = {("round3-challenge", f"round3-challenge-{i}"): _case(clean=False) for i in range(5)}
    cand_loss_fresh = {("fresh", "fresh-0"): _case(clean=False)}
    res = _r5_review(base_bad, cand_loss_fresh)
    assert not res["qualifies_for_live_identity_evaluation"]
    cg = res["criteria"]["clean_gain"]
    assert not cg["passed"] and cg["wins"] == 5 and cg["losses"] == 1
    assert cg["exceeded_slices"] == {"fresh": {"losses": 1, "max_losses": 0}}

    # Losing 1 on ood-unstructured-es-en is within its slice noise floor (1), so it passes.
    cand_loss_ood = {("ood-unstructured-es-en", "ood-unstructured-es-en-0"): _case(clean=False)}
    assert _r5_review(base_bad, cand_loss_ood)["qualifies_for_live_identity_evaluation"]

    # Losing 2 on ood-unstructured-es-en exceeds its slice noise floor (1).
    cand_loss_ood2 = {
        ("ood-unstructured-es-en", "ood-unstructured-es-en-0"): _case(clean=False),
        ("ood-unstructured-es-en", "ood-unstructured-es-en-1"): _case(clean=False),
    }
    res_ood2 = _r5_review(base_bad, cand_loss_ood2)
    assert not res_ood2["qualifies_for_live_identity_evaluation"]
    assert res_ood2["criteria"]["clean_gain"]["exceeded_slices"] == {
        "ood-unstructured-es-en": {"losses": 2, "max_losses": 1}
    }


def test_round5_raw_output_policy_wins_losses_and_missing_fields():
    base = {
        ("fresh", "fresh-0"): _case(raw_output_policy_violations=["legacy_tax_id_type", "unsupported_person_form"]),
        ("fresh", "fresh-1"): _case(raw_output_policy_violations=["legacy_tax_id_type"]),
    }
    cand = {
        ("fresh", "fresh-0"): _case(raw_output_policy_violations=[]),  # win
        ("fresh", "fresh-1"): _case(raw_output_policy_violations=["literal_escape_changed"]),  # new rule => loss, not win
    }
    res = _r5_review(base, cand)
    rp = res["criteria"]["raw_output_policy"]
    assert rp["passed"] and rp["wins"] == 1 and rp["losses"] == 1 and rp["net"] == 0

    # Missing raw_output_policy_violations (None) counts as a loss.
    res_none = _r5_review(candidate_changes={("fresh", "fresh-0"): _case(raw_output_policy_violations=None)})
    assert not res_none["criteria"]["raw_output_policy"]["passed"]


def test_round5_rejects_conflicting_rule_flags_and_exposes_noise_floor():
    b, c = _pair()
    with pytest.raises(ValueError, match="at most one"):
        review(b, c, GENERAL, slices=ROUND5_SLICES, round4_rules=True, round5_rules=True)
    res = review(b, c, GENERAL, slices=ROUND5_SLICES, round5_rules=True)
    assert res["noise_floor"] == ROUND5_NOISE_FLOOR
    assert res["slice_noise_floor"] == ROUND5_SLICE_NOISE_FLOOR
