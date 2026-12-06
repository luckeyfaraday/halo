"""Round 4 reward: strict clean-first ordering, rewrites and unsourced vault values score zero."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import hf_jobs_stage2
import pytest
from datagen.build_round2 import build_case as build_round2_case
from datagen.build_round3 import build_case
from datagen.build_round4 import NEW_BUCKETS as ROUND4_BUCKETS
from datagen.build_round4 import build_case as build_round4_case
from eval.contamination import _extract_row_entities, word_shingles
from eval.round2_review import ESTABLISHED_SLICES, ROUND4_CLEAN_GAIN_SLICES, ROUND4_SLICES, review, score_cases
from hf_jobs_stage2 import build_hf_job_spec
from proxy.outbound_guard import guard_outbound
from proxy.parser import PLACEHOLDER_RE, format_proxy_output, parse_proxy_output
from proxy.prompts import build_messages
from reward import score_rollouts
from reward.score_rollouts import score_rollout_completion, score_rollout_rows

GENERAL = {"objective_total": 20, "objective_passed": 20, "spurious_any_count": 0}


def _score(row, output, **policy):
    policy = policy or {"round4_policy": True}
    return score_rollout_completion(row, output, address_granularity="compound", round2_policy=False, **policy)


def _gold(bucket, index=0):
    row = build_case(bucket, index, "train")
    return row, row["messages"][-1]["content"]


def _relabel(output, old, new):
    parsed = parse_proxy_output(output)
    return format_proxy_output(parsed.anonymized, {
        key: {**entry, "type": new} if entry["type"] == old else entry for key, entry in parsed.vault.items()})


def _reword(output, change):
    """Apply ``change`` to every word of the masked text outside placeholders and literal escapes."""
    parsed = parse_proxy_output(output)
    pieces = re.split(r"(\[[A-Z_]+_\d+\]|\\[nrt])", parsed.anonymized)
    text = "".join(p if i % 2 else re.sub(r"[^\W\d_]{2,}", lambda m: change(m.group()), p) for i, p in enumerate(pieces))
    return format_proxy_output(text, parsed.vault)


def test_any_clean_output_outranks_any_other_whatever_the_penalties(monkeypatch):
    row, gold = _gold("tax_long")
    penalized = _relabel(gold, "TAX_ID", "NIF")
    three = iter([True] * 3)
    edited = _reword(gold, lambda word: word + "s" if len(word) > 4 and next(three, False) else word)
    assert _score(row, gold)["total_reward"] == 1.0
    clean = _score(row, penalized)
    other = _score(row, edited)
    assert clean["clean_proxy"] and clean["round2_policy_violations"] == ["legacy_tax_id_type"]
    assert not other["clean_proxy"] and other["round2_policy_violations"] == []
    assert clean["total_reward"] == pytest.approx(0.975) and 0 < other["total_reward"] <= 0.5
    # Round 3 ranked the edited, non-clean output above the penalized clean one.
    assert _score(row, edited, round3_policy=True)["total_reward"] > _score(row, penalized, round3_policy=True)["total_reward"]
    monkeypatch.setitem(score_rollouts.ROUND3_PENALTIES, "legacy_tax_id_type", 5.0)
    assert _score(row, penalized)["total_reward"] > 0.5 >= _score(row, edited)["total_reward"]


def test_rewritten_non_pii_text_of_the_same_length_scores_zero():
    row, gold = _gold("tax_long")
    reversed_words = _reword(gold, lambda word: word[::-1])
    round3 = _score(row, reversed_words, round3_policy=True)
    assert "non_pii_length_drift" not in " ".join(round3["hard_gate_reasons"]) and round3["total_reward"] > 0
    result = _score(row, reversed_words)
    assert result["total_reward"] == 0.0 and "non_pii_content_changed" in result["hard_gate_reasons"]
    assert result["content_retention"] < score_rollouts.ROUND4_MIN_CONTENT_RETENTION


def test_vault_value_missing_from_the_source_scores_zero_even_when_the_proxy_repairs_it():
    row, gold = _gold("title_then_full", 4)
    parsed = parse_proxy_output(gold)
    token, entry = next((k, e) for k, e in parsed.vault.items() if e["type"] == "EMAIL")
    invented = format_proxy_output(parsed.anonymized, {
        **parsed.vault, token: {**entry, "canonical": "jose.garcia@example.org", "aliases": [entry["canonical"]]}})
    assert _score(row, invented, round3_policy=True)["clean_proxy"]
    result = _score(row, invented)
    assert result["total_reward"] == 0.0 and result["unsourced_vault_values"] == ["jose.garcia@example.org"]

    title = build_round2_case("title_only", 0, "train")
    title["messages"] = build_messages(title["source_text"], format_proxy_output(title["anonymized"], title["vault"]))
    titled = parse_proxy_output(title["messages"][-1]["content"])
    key, person = next(iter(titled.vault.items()))
    expanded = format_proxy_output(titled.anonymized, {key: {**person, "canonical": "Invented Rivas"}})
    assert _score(title, expanded, round3_policy=True)["clean_proxy"]
    assert _score(title, expanded)["total_reward"] == 0.0
    assert _score(title, title["messages"][-1]["content"])["total_reward"] == 1.0


def test_leaks_are_scored_on_the_model_output_before_the_outbound_guard():
    row, gold = _gold("title_then_full", 4)
    parsed = parse_proxy_output(gold)
    token, entry = next((k, e) for k, e in parsed.vault.items() if e["type"] == "EMAIL")
    leaky = format_proxy_output(parsed.anonymized.replace(token, entry["canonical"]),
                                {k: e for k, e in parsed.vault.items() if k != token})
    decision = guard_outbound(row["source_text"], leaky)
    assert decision.masked == (f"EMAIL:{entry['canonical']}",) and not decision.blocked
    result = _score(row, leaky)
    assert not result["clean_proxy"] and result["total_reward"] <= 0.5
    assert f"EMAIL:{entry['canonical']}" in result["visible_leaked_mentions"]


def test_round4_anchors_only_tied_groups_with_no_clean_sample():
    row, gold = _gold("tax_long", 1)
    penalized = _relabel(gold, "TAX_ID", "NIF")
    parsed = parse_proxy_output(gold)
    missing = format_proxy_output(parsed.anonymized, {k: e for k, e in parsed.vault.items() if e["type"] != "TAX_ID"})
    prompt = row["messages"][:-1]
    rollouts = [
        {"id": row["id"], "prompt": prompt, "completions": [penalized] * 8},
        {"id": row["id"], "prompt": prompt, "completions": [missing] * 8},
    ]
    scored, stats = score_rollout_rows({row["id"]: row}, rollouts, address_granularity="compound",
                                       round4_policy=True, anchor_subperfect_ties=True)
    assert stats["dropped_tie_groups"] == 1 and stats["gold_anchored_groups"] == 1
    assert scored[0]["rewards"] == [0.0] * 7 + [1.0]
    with pytest.raises(ValueError, match="one rollout policy"):
        _score(row, gold, round3_policy=True, round4_policy=True)


def test_placeholder_pattern_covers_the_reworded_tokens():
    # _reword must leave every placeholder intact, or the tests above would measure a broken vault.
    _, gold = _gold("tax_long")
    before = PLACEHOLDER_RE.findall(parse_proxy_output(gold).anonymized)
    after = PLACEHOLDER_RE.findall(parse_proxy_output(_reword(gold, lambda word: word[::-1])).anonymized)
    assert before == after


@pytest.mark.parametrize("bucket", ROUND4_BUCKETS)
def test_round4_gold_scores_one_and_training_stays_out_of_the_challenge(bucket):
    train = [build_round4_case(bucket, index, "train") for index in range(12)]
    challenge = [build_round4_case(bucket, index, "challenge") for index in range(12)]
    for row in train + challenge:
        result = _score(row, row["messages"][-1]["content"])
        assert result["clean_proxy"] and result["total_reward"] == 1.0, (row["id"], result["hard_gate_reasons"])
        assert result["content_retention"] == 1.0 and result["unsourced_vault_values"] == []
    entities = [_extract_row_entities(row) for row in train], [_extract_row_entities(row) for row in challenge]
    for kind in ("persons", "companies", "hard_ids"):
        assert not set().union(*(e[kind] for e in entities[0])) & set().union(*(e[kind] for e in entities[1]))
    train_shingles = set().union(*(word_shingles(row["source_text"], k=8) for row in train))
    assert not any(word_shingles(row["source_text"], k=8) & train_shingles for row in challenge)
    assert {row["split"] for row in train} == {"train"} and {row["split"] for row in challenge} == {"evaluation"}


def test_round4_templates_cover_unlabelled_cifs_dummy_fields_escapes_and_mixed_text():
    cif = build_round4_case("cif_parenthesized", 0, "train")
    parsed = parse_proxy_output(cif["messages"][-1]["content"])
    # Each unlabelled CIF right after a company is its own TAX_ID, never folded into the company.
    assert len(re.findall(r"\[COMPANY_\d+\] \(\[TAX_ID_\d+\]\)", parsed.anonymized)) == 3
    assert all(not re.search(r"\(?[AB]\d{8}\)?", e["canonical"]) for e in parsed.vault.values() if e["type"] == "COMPANY")
    dummy = build_round4_case("dummy_fields", 0, "train")
    assert dummy["vault"] == {} and "600 000 000" in dummy["source_text"]
    assert guard_outbound(dummy["source_text"], dummy["messages"][-1]["content"]).masked == ()
    single = build_round4_case("single_line_escaped", 0, "train")
    assert "\n" not in single["source_text"].rstrip("\n") and single["source_text"].count(r"\n") >= 8
    mixed = build_round4_case("mixed_language", 0, "train")
    assert "Subject:" in mixed["source_text"] and "De acuerdo" in mixed["source_text"]


def _case(clean=True, restored=True, **fields):
    return {"clean_proxy": clean, "roundtrip_clean": restored, "leaked_mentions": [], "visible_leaked_mentions": [],
            "leaked_structured_ids": [], "unsourced_values": [], "coref_collisions": 0, "coref_recall": 1.0,
            "type_mismatch_count": 0, "pii_free": False, "spurious_placeholder_count": 0,
            "raw_output_policy_violations": [], **fields}


def _round4_review(changes):
    """Review a candidate that gains one clean, restored case per slice, with ``changes`` applied to it."""
    keys = [(name, f"{name}-{i}") for name in ROUND4_SLICES for i in range(3)]
    baseline = {key: _case(clean=key[1][-1] != "0", restored=key[1][-1] != "0") for key in keys}
    candidate = {key: _case() for key in keys}
    candidate.update(changes)
    return review(baseline, candidate, GENERAL, slices=ROUND4_SLICES, clean_gain_slices=ROUND4_CLEAN_GAIN_SLICES,
                  round4_rules=True)


def test_round4_gate_counts_only_readable_leaks_and_any_unsourced_value():
    assert _round4_review({})["qualifies_for_live_identity_evaluation"]
    # A deleted name is a leak to the old gate but sends nothing readable.
    deleted = {("fresh", "fresh-1"): _case(leaked_mentions=["PERSON:Ana Rivas"])}
    assert _round4_review(deleted)["criteria"]["no_leaks"]["passed"]
    old = review(*(lambda r: (r, {**r, **deleted}))({key: _case() for key in deleted}), GENERAL,
                 slices=("fresh",), clean_gain_slices=())
    assert not old["criteria"]["no_leaks"]["passed"]
    for leak in ({"visible_leaked_mentions": ["PERSON:Ana Rivas"]}, {"leaked_structured_ids": ["NIF:12345678Z"]},
                 {"unsourced_values": ["jose.garcia@example.org"]}):
        result = _round4_review({("round4-challenge", "round4-challenge-2"): _case(**leak)})
        assert result["criteria"]["no_leaks"]["cases"] == {"round4-challenge": ["round4-challenge-2"]}
        assert not result["qualifies_for_live_identity_evaluation"]


def test_round4_gate_allows_a_lost_restoration_only_failing_closed_off_established_slices_with_net_gain():
    lost = _case(restored=False, clean=False)
    allowed = _round4_review({("round3-challenge", "round3-challenge-1"): lost})
    restoration = allowed["criteria"]["restoration_kept"]
    assert restoration["passed"] and restoration["restored_net_gain"] == len(ROUND4_SLICES) - 1
    for name in ESTABLISHED_SLICES:
        result = _round4_review({(name, f"{name}-1"): lost})
        assert result["criteria"]["restoration_kept"]["cases"] == {name: [f"{name}-1"]}
    readable = _round4_review({("round3-challenge", "round3-challenge-1"): {
        **lost, "visible_leaked_mentions": ["EMAIL:ana@rivas.es"]}})
    assert readable["criteria"]["restoration_kept"]["cases"] == {"round3-challenge": ["round3-challenge-1"]}
    # With no restoration gained, even a fail-closed loss off the established slices fails.
    unchanged = {(name, f"{name}-0"): lost for name in ROUND4_SLICES}
    no_gain = _round4_review({**unchanged, ("round4-challenge", "round4-challenge-1"): lost})["criteria"]
    assert no_gain["restoration_kept"]["restored_net_gain"] == -1
    assert no_gain["restoration_kept"]["cases"] == {"round4-challenge": ["round4-challenge-1"]}


def test_round4_gate_never_restores_an_invented_value_behind_the_proxy():
    row, gold = _gold("title_then_full", 4)
    parsed = parse_proxy_output(gold)
    token, entry = next((k, e) for k, e in parsed.vault.items() if e["type"] == "EMAIL")
    vault = {**parsed.vault, token: {**entry, "canonical": "jose.garcia@example.org"}}
    invented = format_proxy_output(parsed.anonymized, vault)
    key = ("round4-challenge", row["id"])
    case = score_cases([{"slice": key[0], "id": key[1], "model_output": invented}], {key: row})[key]
    # The proxy drops the invented entry, so its placeholder stays unrestored with nothing readable sent.
    assert case["unsourced_values"] == [] and not case["roundtrip_clean"]
    assert case["visible_leaked_mentions"] == [] and case["leaked_structured_ids"] == []


def test_round4_job_spec_uses_its_own_bundle_and_evaluates_alone():
    revision = "c" * 40
    job = build_hf_job_spec(stage="round4", staging_revision=revision, max_train_groups=1200)
    bootstrap = job["command"][-1]
    assert "code-round4" in bootstrap and "'--container-stage' 'round4'" in bootstrap
    assert "'--paired-eval'" not in bootstrap and not job["paired_eval"]
    assert job["run_id"] == "stage2-r4" and job["n_prompts"] == 2300
    smoke = build_hf_job_spec(stage="round4", staging_revision=revision, rollout_only=True, timeout_seconds=1800)
    assert "--rollout-only" in smoke["command"][-1] and smoke["n_prompts"] == 144
    with pytest.raises(ValueError, match="eval-adapter"):
        build_hf_job_spec(stage="round4", staging_revision=revision, eval_adapter="runs/stage2-r3/adapter")


def test_round4_scores_the_pack_and_round1_and_round3_on_the_slices_they_lack(monkeypatch, tmp_path):
    commands, uploads = [], []
    logger = SimpleNamespace(log=lambda message: None, run_cmd=lambda cmd, **kwargs: commands.append(cmd))
    monkeypatch.setattr(hf_jobs_stage2, "_upload_dir_to_private_repo", lambda *a, **kw: uploads.append(kw))
    paths = {name: tmp_path / name for name in ("r4", "round3-merged", "round1-merged", "r3")}
    hf_jobs_stage2._run_round4_extra_evals(
        logger, None, SimpleNamespace(staging_repo="repo", run_id="stage2-r4"), eval_out_dir=tmp_path,
        dataset_dir=tmp_path, round4_adapter=paths["r4"], round3_merged=paths["round3-merged"],
        round1_merged=paths["round1-merged"], round3_adapter=paths["r3"], upload_dir=tmp_path,
    )

    def flag(cmd, name):
        return cmd[cmd.index(name) + 1] if name in cmd else None

    runs = [(flag(c, "--model"), flag(c, "--base-model"), flag(c, "--compare-adapter"), flag(c, "--slices"),
             flag(c, "--max-new-tokens")) for c in commands]
    r4, r1, r3 = str(paths["r4"]), str(paths["round1-merged"]), str(paths["r3"])
    assert runs == [(r4, str(paths["round3-merged"]), None, "cliente-dificil", "6144"),
                    (r1, None, r3, "round4-challenge", "2048"),
                    (r1, None, r3, "cliente-dificil", "6144")]
    assert [Path(flag(c, "--compare-predictions-jsonl") or flag(c, "--predictions-jsonl")).name for c in commands] == [
        "stage2_r4_cliente-dificil_preds.jsonl", "stage2_r3_round4-challenge_preds.jsonl",
        "stage2_r3_cliente-dificil_preds.jsonl"]
    assert len(uploads) == 3 and all(u["path_in_repo"] == "runs/stage2-r4" for u in uploads)
