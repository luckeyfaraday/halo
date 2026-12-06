"""Tests for datagen (templates, build_sets, generate_unstructured), gen_fresh, and eval/run.py."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import openai
from datagen import values as V
from datagen.build_sets import check_shingle_overlap, verify_rows_clean
from datagen.generate_unstructured import main as unstructured_main
from datagen.templates import generate_split
from eval import run_roundtrip as rr
from eval.gen_fresh import (
    _FRESH_ES_MALE,
    _FRESH_ES_SURNAMES,
    generate_fresh,
    main as fresh_main,
)
from eval.run import main as eval_main
from proxy import validators as PV
from proxy.deanonymizer import deanonymize
from proxy.parser import format_proxy_output, parse_proxy_output


def test_datagen_determinism_and_disjoint_fresh_banks():
    a1 = generate_split("train", 15, seed=7, ocr_rate=0.5)
    a2 = generate_split("train", 15, seed=7, ocr_rate=0.5)
    b1 = generate_split("train", 15, seed=8, ocr_rate=0.5)
    assert a1 == a2
    assert a1[0]["source_text"] != b1[0]["source_text"]

    f1 = generate_fresh(20, seed=11, ocr_rate=0.5)
    f2 = generate_fresh(20, seed=11, ocr_rate=0.5)
    f3 = generate_fresh(20, seed=12, ocr_rate=0.5)
    assert f1 == f2
    assert f1[0]["source_text"] != f3[0]["source_text"]

    # Disjointness between datagen/values.py and eval/gen_fresh.py Spanish banks
    assert set(_FRESH_ES_SURNAMES).isdisjoint(set(V.COMMON_SURNAMES))
    assert set(_FRESH_ES_MALE).isdisjoint(set(V.COMMON_MALE))


def test_all_splits_have_zero_leaks_valid_vaults_and_check_digits():
    train = generate_split("train", 30, seed=1, ocr_rate=0.35)
    heldout = generate_split("heldout-biz-es", 24, seed=2, ocr_rate=0.35)
    adv = generate_split("adversarial-nonpii", 18, seed=3, ocr_rate=0.35)
    fresh = generate_fresh(30, seed=4, ocr_rate=0.35)

    for name, rows in [
        ("train", train),
        ("heldout-biz-es", heldout),
        ("adversarial-nonpii", adv),
        ("fresh", fresh),
    ]:
        failures = verify_rows_clean(rows)
        assert failures == [], f"{name} had gold failures: {failures[:2]}"

        for row in rows:
            # Verify offsets match source_text exactly
            for m in row["mentions"]:
                assert row["source_text"][m["start"] : m["end"]] == m["text"]

            # Verify valid XML+JSON bijection & clean de-anonymizer roundtrip
            parsed = parse_proxy_output(format_proxy_output(row["anonymized"], row["vault"]))
            assert parsed.is_valid
            rt = deanonymize(row["anonymized"], row["vault"])
            assert rt.clean

            # Verify check-digit validity of every generated structured ID in vault
            for entry in row["vault"].values():
                t = entry["type"]
                c = entry["canonical"]
                if t == "NIF":
                    assert PV.is_valid_dni(c), f"bad NIF {c}"
                elif t == "NIE":
                    assert PV.is_valid_nie(c), f"bad NIE {c}"
                elif t == "CIF":
                    assert PV.is_valid_cif(c), f"bad CIF {c}"
                elif t == "NSS":
                    assert PV.is_valid_nss(c), f"bad NSS {c}"
                elif t == "IBAN":
                    assert PV.is_valid_iban(c), f"bad IBAN {c}"
                elif t == "SSN":
                    assert PV.is_valid_us_ssn(c), f"bad SSN {c}"

    # Verify zero 13-word shingle contamination between train and every eval slice
    assert check_shingle_overlap(train, heldout, k=13) == 0
    assert check_shingle_overlap(train, adv, k=13) == 0
    assert check_shingle_overlap(train, fresh, k=13) == 0


def test_generate_unstructured_dry_run_and_fresh_cli(tmp_path: Path, capsys):
    out_unstruct = tmp_path / "unstructured_dry.jsonl"
    rc = unstructured_main([
        "--provider", "nebius",
        "--n", "6",
        "--seed", "99",
        "--dry-run",
        "--output", str(out_unstruct),
    ])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["mode"] == "dry-run"
    assert summary["accepted"] == 6 and summary["rejected"] == 0
    lines = out_unstruct.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6

    rc_keys = unstructured_main(["--check-keys"])
    assert rc_keys == 0
    key_info = json.loads(capsys.readouterr().out)
    assert set(key_info) == {"nebius", "mistral", "openrouter", "openai", "firecrawl"}

    out_fresh = tmp_path / "fresh.jsonl"
    rc_fresh = fresh_main(["--seed", "5", "--n", "15", "--output", str(out_fresh)])
    assert rc_fresh == 0
    fresh_sum = json.loads(capsys.readouterr().out)
    assert fresh_sum["count"] == 15
    assert len(out_fresh.read_text(encoding="utf-8").strip().splitlines()) == 15


def test_eval_run_mock_and_regex_baselines(tmp_path: Path, capsys):
    # 1. Mock oracle + mock frontier round-trip -> 1.0000 across the board
    mock_json = tmp_path / "mock_eval.json"
    rc_mock = eval_main([
        "--baseline", "mock",
        "--slices", "heldout-biz-es,fresh",
        "--limit", "10",
        "--seed", "0",
        "--frontier", "mock",
        "--output-json", str(mock_json),
    ])
    assert rc_mock == 0
    mock_report = json.loads(capsys.readouterr().out)
    assert mock_json.is_file()
    assert mock_report["overall"]["n"] == 20
    assert mock_report["overall"]["mean_reward"] == 1.0
    assert mock_report["overall"]["clean_proxy_rate"] == 1.0
    assert mock_report["overall"]["frontier_roundtrip"]["outbound_zero_leak_rate"] == 1.0
    assert mock_report["overall"]["frontier_roundtrip"]["restored_clean_rate"] == 1.0

    # 2. Regex baseline + mock frontier + predictions JSONL
    regex_json = tmp_path / "regex_eval.json"
    regex_preds = tmp_path / "regex_preds.jsonl"
    rc_regex = eval_main([
        "--baseline", "regex",
        "--slices", "heldout-biz-es,fresh",
        "--limit", "10",
        "--seed", "0",
        "--frontier", "mock",
        "--output-json", str(regex_json),
        "--predictions-jsonl", str(regex_preds),
    ])
    assert rc_regex == 0
    regex_report = json.loads(capsys.readouterr().out)
    assert regex_report["overall"]["n"] == 20
    assert regex_report["overall"]["vault_valid_rate"] == 1.0
    assert regex_report["overall"]["hard_id_leak_rate"] == 0.0
    assert 0.0 <= regex_report["overall"]["mean_reward"] < 1.0
    assert len(regex_preds.read_text(encoding="utf-8").strip().splitlines()) == 20


def test_build_sets_cli(tmp_path: Path, capsys):
    from datagen.build_sets import main as build_main

    out_dir = tmp_path / "splits"
    rc = build_main([
        "--out-dir", str(out_dir),
        "--seed", "42",
        "--n-train", "20",
        "--n-heldout", "12",
        "--n-adversarial", "9",
        "--n-fresh", "15",
    ])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    for split_name, expected in [
        ("train", 20),
        ("heldout-biz-es", 12),
        ("adversarial-nonpii", 9),
        ("fresh", 15),
    ]:
        assert rep["splits"][split_name] == {"count": expected, "gold_failures": 0}
        assert (out_dir / f"{split_name}.jsonl").is_file()
    assert rep["overlaps_13word"] == {"heldout-biz-es": 0, "adversarial-nonpii": 0, "fresh": 0}


def test_peft_adapter_detection_loading_and_general_check(tmp_path: Path, capsys):
    from contextlib import nullcontext
    from eval.general_check import GENERAL_CHECK_PROMPTS, check_general_response, run_general_capability_check
    from eval.run import is_peft_adapter_dir, load_and_merge_peft_adapter
    from modal_app import build_stage_plan
    from proxy.prompts import PRIVACY_PROXY_SYSTEM_PROMPT

    # 1. PEFT adapter directory detection
    adapter_dir = tmp_path / "lora_ckpt"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512-BF16"}),
        encoding="utf-8",
    )
    assert is_peft_adapter_dir(str(adapter_dir)) is True

    full_dir = tmp_path / "full_ckpt"
    full_dir.mkdir()
    (full_dir / "config.json").write_text("{}", encoding="utf-8")
    assert is_peft_adapter_dir(str(full_dir)) is False

    # 2. load_and_merge_peft_adapter verifies exact match, copies missed tensors, and rejects unmatched keys
    class _FakeTensor:
        def __init__(self, vals):
            self.vals = list(vals)
            self.shape = (len(vals),)
            self.device = "cpu"
            self.dtype = "bf16"

        def to(self, device=None, dtype=None):
            return _FakeTensor(self.vals)

        def copy_(self, other):
            self.vals = list(other.vals)

    class _FakeTorch:
        @staticmethod
        def no_grad():
            return nullcontext()

        @staticmethod
        def equal(a, b):
            return a.vals == b.vals

    class _FakePeft:
        def __init__(self, params):
            self._params = params
            self.merged = False

        def named_parameters(self, remove_duplicate=False):
            return self._params.items()

        def merge_and_unload(self):
            self.merged = True
            return self

    saved_tensors = {"k_a": _FakeTensor([1.0, 2.0]), "k_b": _FakeTensor([3.0, 4.0])}
    live_tensors = {"k_a": _FakeTensor([1.0, 2.0]), "k_b": _FakeTensor([0.0, 0.0])}  # k_b missed by rename!

    class _FakePeftCls:
        @staticmethod
        def from_pretrained(base, path):
            return _FakePeft(live_tensors)

    merged, n_tensors, n_copied = load_and_merge_peft_adapter(
        object(),
        str(adapter_dir),
        _FakeTorch,
        peft_model_cls=_FakePeftCls,
        get_peft_state_dict_fn=lambda m, state_dict, save_embedding_layers=True: state_dict,
        load_saved_fn=lambda _p: saved_tensors,
    )
    assert merged.merged is True
    assert n_tensors == 2
    assert n_copied == 1
    assert live_tensors["k_b"].vals == [3.0, 4.0]

    # 3. General-capability sanity check: 20 prompts, zero proxy system prompt, spurious tag detection
    assert len(GENERAL_CHECK_PROMPTS) == 20
    for item in GENERAL_CHECK_PROMPTS:
        for msg in item["messages"]:
            assert PRIVACY_PROXY_SYSTEM_PROMPT not in msg["content"]
            assert "<anonymized>" not in msg["content"]

    bad_chk = check_general_response(
        GENERAL_CHECK_PROMPTS[0],
        "<anonymized>\nYou receive [PERSON_1] $13.\n</anonymized>\n<vault>{}</vault>",
    )
    assert bad_chk["has_anonymized_tag"] is True
    assert bad_chk["has_vault_tag"] is True
    assert bad_chk["spurious_placeholders"] == ["[PERSON_1]"]
    assert bad_chk["spurious_proxy_tag"] is True
    assert bad_chk["spurious_proxy_any"] is True

    good_chk = check_general_response(GENERAL_CHECK_PROMPTS[0], "6 * 4.50 = 27; 8 * 1.25 = 10; 50 - 37 = $13.00.")
    assert good_chk["spurious_proxy_any"] is False
    assert good_chk["expected_pass"] is True

    class _FakeGenPredictor:
        def predict_messages_batch(self, messages_list, max_new_tokens=512):
            return ["Clean normal answer with 13 and Canberra and Marta." for _ in messages_list]

    gen_rep = run_general_capability_check(_FakeGenPredictor(), batch_size=32)
    assert gen_rep["n"] == 20
    assert gen_rep["spurious_tag_count"] == 0
    assert gen_rep["spurious_any_count"] == 0
    assert gen_rep["non_empty_count"] == 20

    # 4. modal_app eval dry-run plan carries batch_size, limit, dataset_dir, gen_seeds, general_check
    plan = build_stage_plan(
        "eval",
        model_id="/mnt/halo/checkpoints/sft-ministral3-8b-v1-lora/checkpoint-2540",
        dataset_dir="/mnt/halo/data/v1",
        limit=250,
        batch_size=32,
        gen_seeds="0",
        output_name="sft_v1_ckpt2540",
        general_check=True,
    )
    cmd = plan["command"]
    assert "--batch-size" in cmd and "32" in cmd
    assert "--dataset-dir" in cmd and "/mnt/halo/data/v1" in cmd
    assert "--limit" in cmd and "250" in cmd
    assert "--general-check-json" in cmd and "/mnt/halo/eval/sft_v1_ckpt2540_general.json" in cmd
    _ = capsys.readouterr()


def test_paired_3arm_roundtrip_privacy_vault_budget_and_dryrun(tmp_path: Path, capsys):
    import pytest
    from eval.run_roundtrip import (
        BudgetExceededError,
        BudgetGuard,
        VaultIsolationError,
        assert_vault_isolated,
        check_outbound_cleartext_leaks,
        evaluate_paired_3arm,
        main as roundtrip_main,
        make_plain_redacted,
        score_answer_slot,
    )
    from eval.gen_fresh import generate_fresh
    from proxy.parser import format_proxy_output

    # 1. Vault-isolation programmatic assertion blocks <vault> tags and serialized vault JSON
    with pytest.raises(VaultIsolationError):
        assert_vault_isolated(
            payload_messages=[{"role": "user", "content": "doc <vault>{}</vault>"}],
        )
    sample_vault = {"[PERSON_1]": {"canonical": "Valeria Hinojosa Salazar", "aliases": ["Valeria Hinojosa Salazar"], "type": "PERSON"}}
    with pytest.raises(VaultIsolationError):
        assert_vault_isolated(
            payload_messages=[{"role": "user", "content": json.dumps(sample_vault)}],
            vault_dict=sample_vault,
        )

    # 2. Pre-submission cleartext leak gate flags leaked names/IDs and skips cases before API calls
    fresh_rows = [r for r in generate_fresh(n=15, seed=3000, ocr_rate=0.0) if r["mentions"]]
    row0 = fresh_rows[0]
    good_pred = format_proxy_output(row0["anonymized"], row0["vault"])
    leaked_pred = format_proxy_output(row0["source_text"], row0["vault"])  # raw PII leaked!
    assert check_outbound_cleartext_leaks(
        source_text=row0["source_text"],
        masked_text=row0["anonymized"],
        gold_mentions=row0["mentions"],
        gold_vault=row0["vault"],
        extra_vault=row0["vault"],
    ) == []
    assert check_outbound_cleartext_leaks(
        source_text=row0["source_text"],
        masked_text=make_plain_redacted(row0),
        gold_mentions=row0["mentions"],
        gold_vault=row0["vault"],
    ) == []
    assert len(check_outbound_cleartext_leaks(
        source_text=row0["source_text"],
        masked_text=row0["source_text"],
        gold_mentions=row0["mentions"],
        gold_vault=row0["vault"],
    )) > 0

    preds_map = {r["id"]: format_proxy_output(r["anonymized"], r["vault"]) for r in fresh_rows}
    preds_map[row0["id"]] = leaked_pred
    quotas = {t: 5 for t in {r["template"] for r in fresh_rows}}
    summary, details = evaluate_paired_3arm(
        rows=fresh_rows,
        predictions_by_id=preds_map,
        frontier="mock",
        quotas=quotas,
        sample_seed=0,
    )
    assert summary["pre_submission_gate"]["skipped_count"] == 1
    assert summary["pre_submission_gate"]["skipped_cases"][0]["id"] == row0["id"]
    assert summary["pre_submission_gate"]["evaluated_paired_n"] == len(fresh_rows) - 1
    assert summary["per_arm_overall"]["original"]["exact_accuracy_pct"] == 100.0
    assert summary["per_arm_overall"]["halo_proxy"]["exact_accuracy_pct"] == 100.0
    assert summary["per_arm_overall"]["plain_redacted"]["exact_accuracy_pct"] == 0.0
    assert summary["per_arm_overall"]["plain_redacted"]["non_pii_slot_accuracy_pct"] == 100.0

    # 3. BudgetGuard enforces upfront worst-case cap and live USD/call circuit breaker
    guard = BudgetGuard(
        model="gpt-4.1-2025-04-14",
        input_usd_per_1m=2.0,
        output_usd_per_1m=8.0,
        upfront_cap_usd=0.001,
        hard_cap_usd=0.005,
        max_calls=2,
        max_tokens_per_call=384,
    )
    msgs = [{"role": "user", "content": "Short test message"}]
    with pytest.raises(BudgetExceededError):
        guard.check_upfront_bound([msgs])
    r1 = guard.reserve(msgs)
    guard.commit(r1, prompt_tokens=100, completion_tokens=300)
    with pytest.raises(BudgetExceededError):
        guard.reserve(msgs)  # actual (~$0.0026) + reserve (~$0.0032) > hard_cap ($0.005)

    # 4. Deterministic slot scoring handles European/US money, compact IDs, and rejects [REDACTED]
    assert score_answer_slot("money", "-530,54 €", "-530.54 EUR") is True
    assert score_answer_slot("money", "3.657.00 €", "3.657,00 €") is True
    assert score_answer_slot("compact_id", "ES50 2100 1427 9956 9422 6026", "ES5021001427995694226026") is True
    assert score_answer_slot("entity_text", "Asesoría Ramírez SA", "[REDACTED]") is False

    # 5. CLI --paired-3arm --dry-run runs with 0 network calls
    out_p = tmp_path / "paired_dry.json"
    rc = roundtrip_main([
        "--paired-3arm",
        "--baseline", "mock",
        "--slices", "heldout-biz-es,fresh",
        "--limit", "20",
        "--dry-run",
        "--quotas-json", json.dumps({"heldout_es_credit_note": 2, "fresh_en_vendor_contract_review": 2}),
        "--output-json", str(out_p),
    ])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["sample_breakdown"]["n"] == 4
    assert rep["pre_submission_gate"]["vault_isolation_assertions_passed"] == 8


def test_messy_ood_live_spend_guard_and_modal_stage2_plans(tmp_path: Path, capsys):
    from datagen.generate_unstructured import LiveSpendGuard, main as unstructured_main
    from modal_app import build_stage_plan

    # 1. LiveSpendGuard enforces max_calls and max_spend_usd circuit breakers
    guard = LiveSpendGuard(
        max_spend_usd=0.002,
        max_calls=2,
        input_usd_per_1m=1.0,
        output_usd_per_1m=2.0,
        max_tokens=500,
    )
    msgs = [{"role": "user", "content": "Short test message"}]
    r1 = guard.reserve(msgs)
    assert r1 is not None
    guard.commit(r1, prompt_tokens=100, completion_tokens=500)  # $0.0011
    # Next reservation ($0.001135) pushes total over $0.002 -> must block
    assert guard.reserve(msgs) is None
    assert guard.tripped_reason is not None and "max_spend_usd_reached" in guard.tripped_reason

    guard_calls = LiveSpendGuard(
        max_spend_usd=10.0,
        max_calls=1,
        input_usd_per_1m=0.1,
        output_usd_per_1m=0.3,
        max_tokens=500,
    )
    rc1 = guard_calls.reserve(msgs)
    assert rc1 is not None
    guard_calls.commit(rc1, 50, 50)
    assert guard_calls.reserve(msgs) is None
    assert guard_calls.tripped_reason == "max_calls_reached:1"

    # 2. --messy-ood --eval-only --dry-run produces clean ood-unstructured-es-en rows
    ood_dry = tmp_path / "ood_dry.jsonl"
    rc_ood = unstructured_main([
        "--provider", "openai",
        "--n", "6",
        "--seed", "9009",
        "--messy-ood",
        "--eval-only",
        "--pii-free-rate", "0.12",
        "--dry-run",
        "--output", str(ood_dry),
    ])
    assert rc_ood == 0
    s_ood = json.loads(capsys.readouterr().out)
    assert s_ood["split"] == "ood-unstructured-es-en"
    assert s_ood["messy_ood"] is True
    assert s_ood["accepted"] == 6

    # 3. Modal Stage 2 preflight plans enforce hard timeout cap & raw-LoRA warning
    plan_ood = build_stage_plan("eval_paired_ood", batch_size=32, gen_seeds="0")
    assert plan_ood["timeout_seconds"] == 1080
    assert plan_ood["worst_case_modal_usd_at_4_37_hr"] <= 1.35
    assert "--compare-adapter" in plan_ood["command"]

    plan_merge = build_stage_plan("merge_adapter")
    assert "merge_peft_adapters.py" in " ".join(plan_merge["command"])

    plan_sample_lora = build_stage_plan(
        "sample",
        model_id="/mnt/halo/checkpoints/sft-ministral3-8b-v1-lora/checkpoint-2540",
    )
    assert plan_sample_lora["requires_merged_checkpoint_warning"] is True
    assert plan_sample_lora["config_format"] == "auto"
    assert plan_sample_lora["max_model_len"] == 8192

    plan_sample_merged = build_stage_plan(
        "sample",
        model_id="/mnt/halo/checkpoints/sft-ministral3-8b-v1-merged",
    )
    assert plan_sample_merged["requires_merged_checkpoint_warning"] is False


def test_hf_jobs_stage2_budget_timeout_selector_yaml_and_dry_run(tmp_path: Path, capsys):
    import pytest
    import yaml
    from hf_jobs_stage2 import (
        BLACKWELL_IMAGE_TAG,
        DEFAULT_FLAVOR,
        DEFAULT_NAMESPACE,
        DEFAULT_STAGING_REPO,
        _build_grpo_yaml,
        build_hf_job_spec,
        compute_timeout_budget,
        main as hf_stage2_main,
        select_grpo_prompts,
    )

    # 1. Smoke budget defaults to 900s ($0.6875 max at $2.75/hr)
    smoke_b = compute_timeout_budget(stage="smoke", hourly_rate_usd=2.75, max_budget_usd=12.0)
    assert smoke_b["timeout_seconds"] == 900
    assert smoke_b["job_max_cost_usd"] <= 0.69
    assert smoke_b["total_worst_case_usd"] <= 11.50

    # 2. Round 1 translates remaining capped USD strictly into timeout_seconds (<= $11.50 total)
    r1_b = compute_timeout_budget(
        stage="round1",
        hourly_rate_usd=2.75,
        max_budget_usd=12.0,
        prior_spend_usd=0.60,
        reserve_margin_usd=0.50,
    )
    assert r1_b["available_usd"] == 10.9
    assert r1_b["total_worst_case_usd"] <= 11.50
    assert r1_b["timeout_seconds"] == int(10.9 / 2.75 * 3600)

    # 3. Oversized timeout or exhausted budget MUST fail loudly
    with pytest.raises(ValueError, match="exceeds remaining capped budget"):
        compute_timeout_budget(
            stage="round1",
            hourly_rate_usd=2.75,
            max_budget_usd=12.0,
            prior_spend_usd=1.0,
            requested_timeout_seconds=16000,
        )
    with pytest.raises(ValueError, match="No budget headroom left"):
        compute_timeout_budget(
            stage="round1",
            hourly_rate_usd=2.75,
            max_budget_usd=12.0,
            prior_spend_usd=11.50,
            reserve_margin_usd=0.50,
        )

    # 4. Refuses galerna org namespace (0 credits) & verifies spec fields
    with pytest.raises(ValueError, match="galerna-admin"):
        build_hf_job_spec(stage="smoke", namespace="galerna")

    spec = build_hf_job_spec(stage="smoke")
    assert spec["namespace"] == DEFAULT_NAMESPACE
    assert spec["flavor"] == DEFAULT_FLAVOR
    assert spec["image"] == BLACKWELL_IMAGE_TAG
    assert spec["staging_repo"] == DEFAULT_STAGING_REPO
    assert spec["staging_repo_private_required"] is True
    assert spec["timeout_seconds"] == 900
    assert spec["attn_impl"] == "sdpa"
    assert spec["kl_beta"] == 0.02
    assert spec["secrets_keys"] == ["HF_TOKEN"]

    # 5. Deterministic prompt selection (smoke balanced & priority subset)
    fake_rows = (
        [{"id": f"c_{i}", "grpo_bucket": "comma_inverted_names_coref"} for i in range(20)]
        + [{"id": f"u_{i}", "grpo_bucket": "unstructured_messy_es_en_mixed"} for i in range(40)]
        + [{"id": f"d_{i}", "grpo_bucket": "dense_ocr_multiparty_structured"} for i in range(20)]
        + [{"id": f"a_{i}", "grpo_bucket": "adversarial_nonpii_retention"} for i in range(20)]
    )
    smoke_sel = select_grpo_prompts(fake_rows, 16, smoke_balanced=True)
    assert len(smoke_sel) == 16
    assert sum(1 for r in smoke_sel if r["grpo_bucket"] == "comma_inverted_names_coref") == 8
    sub_sel = select_grpo_prompts(fake_rows, 50, smoke_balanced=False)
    assert len(sub_sel) == 50
    assert sum(1 for r in sub_sel if r["grpo_bucket"] == "comma_inverted_names_coref") == 20

    # 6. Resolved GRPO YAML drops num_eval_examples when generate_eval_examples=False
    base_yaml = Path(__file__).resolve().parents[1] / "configs" / "offline_grpo_ministral3_8b.yaml"
    out_yaml = _build_grpo_yaml(
        base_yaml,
        tmp_path / "resolved_grpo.yaml",
        model_path="/tmp/work/sft-merged",
        dataset_jsonl="/tmp/work/r1_scored.jsonl",
        output_dir="/tmp/work/out",
        kl_beta=0.02,
        attn_impl="sdpa",
        test_size=0.05,
        max_steps=4,
        eval_strategy="no",
        save_strategy="no",
    )
    loaded = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert loaded["generate_eval_examples"] is False
    assert "num_eval_examples" not in loaded
    assert loaded["attn_implementation"] == "sdpa"
    assert loaded["kl_beta"] == 0.02
    assert loaded["dataloader_num_workers"] == 0
    assert loaded["report_to"] == "none"

    # 7. CLI --dry-run succeeds with 0 cloud calls
    rc_smoke = hf_stage2_main(["--dry-run", "--stage", "smoke"])
    assert rc_smoke == 0
    smoke_json = json.loads(capsys.readouterr().out)
    assert smoke_json["timeout_seconds"] == 900

    rc_r1 = hf_stage2_main(["--dry-run", "--stage", "round1", "--prior-spend-usd", "0.50"])
    assert rc_r1 == 0
    r1_json = json.loads(capsys.readouterr().out)
    assert r1_json["budget"]["total_worst_case_usd"] <= 11.50







def test_frontier_json_call_sends_completion_cap_and_omits_unset_temperature(monkeypatch):
    sent = []

    class _Completions:
        def create(self, **kwargs):
            sent.append(kwargs)
            usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None,
                                    completion_tokens_details=None)
            choice = SimpleNamespace(message=SimpleNamespace(content='{"a": 1}'), finish_reason="stop")
            return SimpleNamespace(choices=[choice], model=kwargs["model"], usage=usage)

    class _Client:
        def __init__(self, **_):
            self.chat = SimpleNamespace(completions=_Completions())

    monkeypatch.setattr(openai, "OpenAI", _Client)
    model = rr.DEFAULT_FRONTIER_MODEL
    budget = rr.BudgetGuard(model, *rr.MODEL_PRICING_USD_PER_1M[model], max_tokens_per_call=rr.DEFAULT_FRONTIER_MAX_TOKENS)
    messages = [{"role": "user", "content": "x"}]
    for temperature in (None, 0.0):
        rr._call_frontier_json_with_usage(provider=rr.PROVIDERS["openai"], model=model, api_key="k",
                                          messages=messages, budget=budget, temperature=temperature)
    assert model == "gpt-6.1-terra" and rr.MODEL_PRICING_USD_PER_1M[model] == (1.00, 5.00)
    assert sent[0] == {"model": model, "messages": messages, "max_completion_tokens": 2000,
                       "response_format": {"type": "json_object"}}
    assert sent[1]["temperature"] == 0.0 and "max_tokens" not in sent[1]
