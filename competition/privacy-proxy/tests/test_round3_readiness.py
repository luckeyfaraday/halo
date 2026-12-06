"""Round 3 reward ordering, data disjointness, job wiring and review gate."""
from __future__ import annotations

import json

import pytest

from datagen.build_round2 import build_case as build_round2_case
from datagen.build_round3 import NEW_BUCKETS, build_case
from eval.contamination import _extract_row_entities, word_shingles
from eval.round2_review import ROUND3_CLEAN_GAIN_SLICES, ROUND3_SLICES, review, score_cases
from hf_jobs_stage2 import build_hf_job_spec, select_train_groups
from proxy.grounding import prepare_proxy_output
from proxy.parser import format_proxy_output, parse_proxy_output
from proxy.prompts import build_messages
from reward.score_rollouts import round2_output_violations, score_rollout_completion, score_rollout_rows


def _score(row, output):
    return score_rollout_completion(row, output, address_granularity="compound", round2_policy=False,
                                    round3_policy=True)


def _legacy_labels(output):
    parsed = parse_proxy_output(output)
    vault = {key: {**entry, "type": "NIF"} if entry["type"] == "TAX_ID" else entry
             for key, entry in parsed.vault.items()}
    return format_proxy_output(parsed.anonymized, vault)


def _without_tax_entries(output):
    parsed = parse_proxy_output(output)
    return format_proxy_output(parsed.anonymized,
                               {key: entry for key, entry in parsed.vault.items() if entry["type"] != "TAX_ID"})


def test_repaired_tax_label_ranks_between_canonical_and_missing_vault_entries():
    row = build_case("tax_long", 0, "train")
    gold = row["messages"][-1]["content"]
    canonical, legacy, missing = _score(row, gold), _score(row, _legacy_labels(gold)), _score(row, _without_tax_entries(gold))
    assert canonical["total_reward"] == 1.0 and canonical["clean_proxy"]
    assert legacy["round2_policy_violations"] == ["legacy_tax_id_type"]
    assert legacy["clean_proxy"] and legacy["total_reward"] == pytest.approx(0.95)
    assert missing["total_reward"] == 0.0 and not missing["roundtrip_clean"]


def test_round2_policy_still_zeroes_the_repaired_tax_label():
    row = build_case("tax_long", 0, "train")
    legacy = _legacy_labels(row["messages"][-1]["content"])
    assert score_rollout_completion(row, legacy, address_granularity="compound", round2_policy=True)["total_reward"] == 0


def test_changed_literal_escape_is_penalized_but_ranks_above_a_broken_vault():
    row = build_case("literal_escape_long", 0, "train")
    gold = row["messages"][-1]["content"]
    parsed = parse_proxy_output(gold)
    altered = _score(row, format_proxy_output(parsed.anonymized.replace(r"\n", "\n"), parsed.vault))
    assert altered["round2_policy_violations"] == ["literal_escape_changed"]
    assert not altered["clean_proxy"]
    assert 0 < altered["total_reward"] < _score(row, gold)["total_reward"]
    assert altered["total_reward"] > _score(row, _without_tax_entries(gold))["total_reward"]


def test_invented_name_for_a_title_is_repaired_and_penalized():
    row = build_round2_case("title_only", 0, "train")
    row["messages"] = build_messages(row["source_text"], format_proxy_output(row["anonymized"], row["vault"]))
    gold = row["messages"][-1]["content"]
    parsed = parse_proxy_output(gold)
    key, entry = next(iter(parsed.vault.items()))
    invented = _score(row, format_proxy_output(parsed.anonymized, {key: {**entry, "canonical": "Invented Rivas"}}))
    assert invented["round2_policy_violations"] == ["unsupported_person_form"]
    assert invented["clean_proxy"] and invented["total_reward"] == pytest.approx(0.9)
    unrelated = _score(row, format_proxy_output(parsed.anonymized, {
        key: {**entry, "canonical": "Somebody Else", "aliases": ["Somebody Else"]},
    }))
    assert unrelated["total_reward"] == 0.0 and not unrelated["roundtrip_clean"]


def test_full_name_after_a_literal_escape_is_grounded():
    source = r"Para: la Sra. Quiroga.\n\nUn saludo,\nMarta Quiroga Lago\nTel. 600 000 000"
    output = format_proxy_output(r"Para: [PERSON_1].\n\nUn saludo,\n[PERSON_1]\nTel. 600 000 000", {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Marta Quiroga Lago",
                       "aliases": ["la Sra. Quiroga", "Marta Quiroga Lago"]},
    })
    assert prepare_proxy_output(source, output) == output
    assert round2_output_violations(source, output) == []


def test_round3_anchors_only_ties_without_a_clean_sample():
    row = build_case("tax_long", 1, "train")
    gold = row["messages"][-1]["content"]
    prompt = row["messages"][:-1]
    rollouts = [
        {"id": row["id"], "prompt": prompt, "completions": [_legacy_labels(gold)] * 8},
        {"id": row["id"], "prompt": prompt, "completions": [_without_tax_entries(gold)] * 8},
        {"id": row["id"], "prompt": prompt, "completions": [gold, _legacy_labels(gold), _without_tax_entries(gold)]},
    ]
    scored, stats = score_rollout_rows({row["id"]: row}, rollouts, address_granularity="compound",
                                       round3_policy=True, anchor_subperfect_ties=True)
    assert stats["dropped_tie_groups"] == 1 and stats["gold_anchored_groups"] == 1
    assert scored[0]["rewards"] == [0.0] * 7 + [1.0]
    assert scored[1]["rewards"] == pytest.approx([1.0, 0.95, 0.0])


@pytest.mark.parametrize("bucket", NEW_BUCKETS)
def test_round3_gold_is_clean_and_training_names_stay_out_of_the_challenge(bucket):
    train = [build_case(bucket, index, "train") for index in range(12)]
    challenge = [build_case(bucket, index, "challenge") for index in range(12)]
    for row in train + challenge:
        result = _score(row, row["messages"][-1]["content"])
        assert result["clean_proxy"] and result["total_reward"] == 1.0, row["id"]
        target = format_proxy_output(row["anonymized"], row["vault"], compact_vault=True)
        assert row["messages"][-1]["content"] == target.replace("\r\n", "\n")
    entities = [_extract_row_entities(row) for row in train], [_extract_row_entities(row) for row in challenge]
    for kind in ("persons", "companies", "hard_ids"):
        assert not set().union(*(e[kind] for e in entities[0])) & set().union(*(e[kind] for e in entities[1]))
    train_shingles = set().union(*(word_shingles(row["source_text"], k=8) for row in train))
    assert not any(word_shingles(row["source_text"], k=8) & train_shingles for row in challenge)
    assert {row["split"] for row in train} == {"train"} and {row["split"] for row in challenge} == {"evaluation"}


def test_round3_templates_cover_crlf_literal_escapes_dummy_text_and_us_ids():
    crlf = build_case("tax_long", 4, "train")
    assert "\r\n" in crlf["source_text"] and crlf["line_endings"] == "crlf"
    single_line = build_case("title_then_full", 2, "train")
    assert single_line["line_endings"] == "literal" and "\n" not in single_line["source_text"].rstrip("\n")
    assert r"\n" in single_line["source_text"]
    escaped = build_case("literal_escape_long", 0, "train")
    assert r"\n" in escaped["source_text"] and r"\n" in escaped["anonymized"]
    dummy = build_case("dummy_template", 0, "train")
    assert dummy["vault"] == {} and dummy["anonymized"] == dummy["source_text"]
    assert build_case("dummy_template", 3, "train")["vault"]
    us = build_case("us_ids", 0, "train")
    assert {entry["type"] for entry in us["vault"].values()} >= {"SSN", "TAX_ID"}


def test_round3_job_spec_uses_its_own_bundle_and_caps_training():
    revision = "b" * 40
    job = build_hf_job_spec(stage="round3", staging_revision=revision, max_train_groups=1300)
    bootstrap = job["command"][-1]
    assert "code-round3" in bootstrap and "'--container-stage' 'round3'" in bootstrap
    assert "'--max-train-groups' '1300'" in bootstrap and "'--paired-eval'" in bootstrap
    assert job["run_id"] == "stage2-r3" and job["paired_eval"]
    smoke = build_hf_job_spec(stage="round3", staging_revision=revision, rollout_only=True, timeout_seconds=1800)
    assert "--rollout-only" in smoke["command"][-1] and smoke["n_prompts"] == 144


def test_eval_only_job_evaluates_a_staged_adapter_against_round1():
    revision = "b" * 40
    job = build_hf_job_spec(stage="round3", staging_revision=revision, eval_adapter="runs/stage2-r3/adapter",
                            timeout_seconds=3900)
    bootstrap = job["command"][-1]
    assert "'--eval-adapter' 'runs/stage2-r3/adapter'" in bootstrap and "'--paired-eval'" in bootstrap
    assert job["run_id"] == "stage2-r3-eval" and job["eval_adapter"] == "runs/stage2-r3/adapter"
    with pytest.raises(ValueError, match="eval-adapter"):
        build_hf_job_spec(stage="round3", staging_revision=revision, eval_adapter="x", rollout_only=True)
    with pytest.raises(ValueError, match="eval-adapter"):
        build_hf_job_spec(stage="round1", eval_adapter="x")


def test_training_cap_keeps_bucket_shares():
    sidecar = [{"id": f"a{i}", "dropped_tie": False} for i in range(60)]
    sidecar += [{"id": f"b{i}", "dropped_tie": i % 2 == 0} for i in range(40)]
    buckets = {record["id"]: record["id"][0] for record in sidecar}
    chosen = select_train_groups(sidecar, buckets, 40)
    kept = [record["id"] for record in sidecar if not record["dropped_tie"]]
    assert len(chosen) == 40 and len(set(chosen)) == 40
    shares = {bucket: sum(kept[i][0] == bucket for i in chosen) for bucket in "ab"}
    assert shares == {"a": 30, "b": 10}
    assert select_train_groups(sidecar, buckets, 500) == list(range(len(kept)))


def test_round3_review_requires_the_new_challenge_slice_and_its_gain():
    def case(clean):
        return {"clean_proxy": clean, "roundtrip_clean": True, "leaked_mentions": [], "leaked_structured_ids": [],
                "coref_collisions": 0, "coref_recall": 1.0, "type_mismatch_count": 0, "pii_free": False,
                "spurious_placeholder_count": 0, "raw_output_policy_violations": []}
    general = {"objective_total": 20, "objective_passed": 20, "spurious_any_count": 0}
    keys = [(name, f"{name}-{i}") for name in ROUND3_SLICES for i in range(2)]
    baseline = {key: case(i == 0) for key in keys for i in (int(key[1][-1]),)}
    candidate = {key: case(True) for key in keys}
    passed = review(baseline, candidate, general, slices=ROUND3_SLICES, clean_gain_slices=ROUND3_CLEAN_GAIN_SLICES)
    assert passed["qualifies_for_live_identity_evaluation"], passed["failures"]
    flat = {key: value for key, value in candidate.items() if key[0] != "round3-challenge"}
    flat.update({key: baseline[key] for key in keys if key[0] == "round3-challenge"})
    failed = review(baseline, flat, general, slices=ROUND3_SLICES, clean_gain_slices=ROUND3_CLEAN_GAIN_SLICES)
    assert not failed["criteria"]["clean_gain"]["passed"]
    missing = {key: value for key, value in candidate.items() if key[0] != "round3-challenge"}
    partial = review(baseline, missing, general, slices=ROUND3_SLICES, clean_gain_slices=ROUND3_CLEAN_GAIN_SLICES)
    assert not partial["criteria"]["paired_cases"]["passed"]
    assert json.dumps(partial)


def test_review_scores_what_the_outbound_guard_lets_out_and_keeps_the_model_result():
    row = build_case("title_then_full", 4, "challenge")
    gold = parse_proxy_output(row["messages"][-1]["content"])
    email = next(entry["canonical"] for entry in gold.vault.values() if entry["type"] == "EMAIL")
    token = next(key for key, entry in gold.vault.items() if entry["type"] == "EMAIL")
    lines = gold.anonymized.replace(token, email).splitlines(keepends=True)
    skipped = format_proxy_output(lines[0] + "".join(lines[-3:]), gold.vault)
    leaky = format_proxy_output(gold.anonymized.replace(token, email), gold.vault)
    keys = [("round3-challenge", "skipped"), ("round3-challenge", "leaky")]
    cases = score_cases([{"slice": "round3-challenge", "id": "skipped", "model_output": skipped},
                         {"slice": "round3-challenge", "id": "leaky", "model_output": leaky}],
                        dict.fromkeys(keys, row))
    blocked, masked = cases[keys[0]], cases[keys[1]]
    assert f"EMAIL:{email}" in blocked["model_visible_leaked_mentions"]
    assert blocked["guard"]["blocked"] and blocked["guard"]["reasons"] == ["content_lost"]
    assert not blocked["clean_proxy"] and not blocked["roundtrip_clean"] and blocked["visible_leaked_mentions"] == []
    assert masked["guard"]["masked"] == [f"EMAIL:{email}"] and not masked["guard"]["blocked"]
    assert not masked["model_clean_proxy"] and masked["clean_proxy"] and masked["visible_leaked_mentions"] == []
