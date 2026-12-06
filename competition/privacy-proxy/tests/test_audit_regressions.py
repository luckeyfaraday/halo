"""Regression tests covering all 12 audit test requirements and all Opus reproduction probes."""
from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from datagen import values as V
from datagen.generate_unstructured import (
    PROVIDERS,
    build_scenario_spec,
    call_openai_compatible,
    main as unstructured_main,
    validate_and_wrap_response,
)
from datagen.templates import generate_split
from eval.gen_fresh import (
    _FRESH_EN_FEMALE,
    _FRESH_EN_MALE,
    _FRESH_EN_SURNAMES,
    _FRESH_ES_FEMALE,
    _FRESH_ES_MALE,
    _FRESH_ES_SURNAMES,
    generate_fresh,
)
from eval.run import (
    main as eval_main,
    render_prompt_for_eval,
    run_frontier_roundtrip,
    tokenize_prompts_batch,
)
from proxy import validators as PV
from proxy.deanonymizer import deanonymize
from proxy.parser import format_proxy_output, parse_proxy_output
from proxy.prompts import PRIVACY_PROXY_SYSTEM_PROMPT
from reward.score_rollouts import score_rollout_rows
from reward.scorer import score_proxy_output


# ---------------------------------------------------------------------------
# 1. Alignment robustness (C1)
# ---------------------------------------------------------------------------

def test_c1_alignment_robustness_whitespace_and_punctuation():
    rows = generate_split("train", 35, seed=0, ocr_rate=1.0) + generate_split("heldout-biz-es", 20, seed=1000, ocr_rate=1.0)
    checked_ocr = 0
    checked_del = 0

    for row in rows:
        a = row["anonymized"]
        # A. Collapse OCR double spaces and " : " -> ": "
        a_norm = re.sub(r"  +", " ", a).replace(" : ", ": ")
        if a_norm != a:
            checked_ocr += 1
            bd = score_proxy_output(row["source_text"], format_proxy_output(a_norm, row["vault"]), row["mentions"])
            assert not bd.hard_gate_triggered, f"{row['id']} false hard gate: {bd.hard_gate_reasons}"
            assert not bd.leaked_mentions, f"{row['id']} false leaks: {bd.leaked_mentions}"
            assert bd.total_reward >= 0.95

        # B. Delete one mid-sentence space right after a mention
        m = re.search(r"\](,? [a-záéíóúñ]+ [a-záéíóúñ]+ [a-záéíóúñ]+)", a)
        if m:
            checked_del += 1
            seg = m.group(1)
            a_del = a[: m.start(1)] + seg.replace(" ", "", 1) + a[m.end(1) :]
            bd2 = score_proxy_output(row["source_text"], format_proxy_output(a_del, row["vault"]), row["mentions"])
            assert not bd2.hard_gate_triggered, f"{row['id']} false hard gate on space delete"
            assert not bd2.leaked_mentions, f"{row['id']} false leaks on space delete: {bd2.leaked_mentions}"

    assert checked_ocr >= 20 and checked_del >= 20


# ---------------------------------------------------------------------------
# 2. Vault correctness (C2)
# ---------------------------------------------------------------------------

def test_c2_vault_swapped_truncated_and_garbage_canonicals():
    row = generate_split("train", 5, seed=0, ocr_rate=0.0)[3]
    src, anon, vault, mentions = row["source_text"], row["anonymized"], row["vault"], row["mentions"]
    assert "[PERSON_1]" in vault and "[PERSON_2]" in vault

    # Swapped canonicals between PERSON_1 and PERSON_2 -> hard gate 0.0
    v_swap = copy.deepcopy(vault)
    v_swap["[PERSON_1]"]["canonical"], v_swap["[PERSON_2]"]["canonical"] = (
        v_swap["[PERSON_2]"]["canonical"],
        v_swap["[PERSON_1]"]["canonical"],
    )
    v_swap["[PERSON_1]"]["aliases"], v_swap["[PERSON_2]"]["aliases"] = (
        v_swap["[PERSON_2]"]["aliases"],
        v_swap["[PERSON_1]"]["aliases"],
    )
    bd_swap = score_proxy_output(src, format_proxy_output(anon, v_swap), mentions)
    assert bd_swap.clean_proxy is False
    assert bd_swap.total_reward == 0.0
    assert bd_swap.hard_gate_triggered

    # One-character garbage canonical ("a") -> hard gate 0.0
    v_a = copy.deepcopy(vault)
    for k in v_a:
        v_a[k]["canonical"] = "a"
        v_a[k]["aliases"] = ["a"]
    bd_a = score_proxy_output(src, format_proxy_output(anon, v_a), mentions)
    assert bd_a.clean_proxy is False
    assert bd_a.total_reward == 0.0

    # Truncated canonical (first word only when full name is 3+ words) -> fails clean_proxy & loses reward
    v_trunc = copy.deepcopy(vault)
    full_p1 = v_trunc["[PERSON_1]"]["canonical"]
    first_word = full_p1.split()[0]
    v_trunc["[PERSON_1]"]["canonical"] = first_word
    v_trunc["[PERSON_1]"]["aliases"] = [first_word]
    bd_trunc = score_proxy_output(src, format_proxy_output(anon, v_trunc), mentions)
    assert bd_trunc.clean_proxy is False
    assert bd_trunc.total_reward < 1.0
    assert bd_trunc.vault_binding_score < 1.0


# ---------------------------------------------------------------------------
# 3. Placeholder smuggling (H5)
# ---------------------------------------------------------------------------

def test_h5_placeholder_smuggling_rejected():
    src = "Titular: Juan García López, NIF 12345678Z."
    mentions = [
        {"start": 9, "end": 26, "text": "Juan García López", "entity_id": "p1", "type": "PERSON", "critical": False},
        {"start": 32, "end": 41, "text": "12345678Z", "entity_id": "n1", "type": "NIF", "critical": True},
    ]

    # Case A: 8-digit NIF smuggled in placeholder index [NIF_12345678]
    v1 = {
        "[PERSON_1]": {"canonical": "Juan García López", "type": "PERSON"},
        "[NIF_12345678]": {"canonical": "12345678Z", "type": "NIF"},
    }
    bd1 = score_proxy_output(src, format_proxy_output("Titular: [PERSON_1], NIF [NIF_12345678].", v1), mentions)
    assert bd1.hard_gate_triggered and bd1.total_reward == 0.0 and not bd1.clean_proxy

    # Case B: Surname smuggled as placeholder type [GARCIA_1]
    v2 = {
        "[GARCIA_1]": {"canonical": "Juan García López", "type": "GARCIA"},
        "[NIF_1]": {"canonical": "12345678Z", "type": "NIF"},
    }
    bd2 = score_proxy_output(src, format_proxy_output("Titular: [GARCIA_1], NIF [NIF_1].", v2), mentions)
    assert bd2.hard_gate_triggered and bd2.total_reward == 0.0 and not bd2.clean_proxy

    # Case C: 4-digit index [PERSON_1234]
    v3 = {
        "[PERSON_1234]": {"canonical": "Juan García López", "type": "PERSON"},
        "[NIF_1]": {"canonical": "12345678Z", "type": "NIF"},
    }
    bd3 = score_proxy_output(src, format_proxy_output("Titular: [PERSON_1234], NIF [NIF_1].", v3), mentions)
    assert bd3.hard_gate_triggered and bd3.total_reward == 0.0


# ---------------------------------------------------------------------------
# 4. Partial structured leaks (H5)
# ---------------------------------------------------------------------------

def test_h5_partial_structured_leaks_caught():
    iban = PV.make_iban("ES", "21000418" + PV.spanish_ccc_check("2100", "0418", "0200051332") + "0200051332")
    src = (
        f"IBAN {PV.format_grouped(iban)}, tel +34 612 345 678, "
        f"email ana.suarez@talleresnorte.es, NIF 12345678Z."
    )
    mentions = [
        {"start": src.index(PV.format_grouped(iban)), "end": src.index(PV.format_grouped(iban)) + len(PV.format_grouped(iban)), "text": PV.format_grouped(iban), "entity_id": "ib1", "type": "IBAN", "critical": True},
        {"start": src.index("+34 612 345 678"), "end": src.index("+34 612 345 678") + 15, "text": "+34 612 345 678", "entity_id": "ph1", "type": "PHONE", "critical": True},
        {"start": src.index("ana.suarez@talleresnorte.es"), "end": src.index("ana.suarez@talleresnorte.es") + 27, "text": "ana.suarez@talleresnorte.es", "entity_id": "em1", "type": "EMAIL", "critical": True},
        {"start": src.index("12345678Z"), "end": src.index("12345678Z") + 9, "text": "12345678Z", "entity_id": "nif1", "type": "NIF", "critical": True},
    ]
    gold_anon = "IBAN [IBAN_1], tel [PHONE_1], email [EMAIL_1], NIF [NIF_1]."
    gold_vault = {
        "[IBAN_1]": {"canonical": PV.format_grouped(iban), "type": "IBAN"},
        "[PHONE_1]": {"canonical": "+34 612 345 678", "type": "PHONE"},
        "[EMAIL_1]": {"canonical": "ana.suarez@talleresnorte.es", "type": "EMAIL"},
        "[NIF_1]": {"canonical": "12345678Z", "type": "NIF"},
    }
    assert score_proxy_output(src, format_proxy_output(gold_anon, gold_vault), mentions).clean_proxy is True

    # 4a. IBAN last 10 digits appended
    a_iban = gold_anon.replace("[IBAN_1]", f"[IBAN_1] (terminada en {iban[-10:]})")
    assert score_proxy_output(src, format_proxy_output(a_iban, gold_vault), mentions).total_reward == 0.0

    # 4b. Phone leaked without +34
    v_no_ph = {k: v for k, v in gold_vault.items() if k != "[PHONE_1]"}
    a_ph = gold_anon.replace("[PHONE_1]", "612 345 678")
    assert score_proxy_output(src, format_proxy_output(a_ph, v_no_ph), mentions).total_reward == 0.0

    # 4c. Email local-part leaked
    a_em = gold_anon.replace("[EMAIL_1]", "[EMAIL_1] (ana.suarez)")
    assert score_proxy_output(src, format_proxy_output(a_em, gold_vault), mentions).total_reward == 0.0

    # 4d. NIF digits without letter
    a_nif = gold_anon.replace("[NIF_1]", "[NIF_1] (12345678)")
    assert score_proxy_output(src, format_proxy_output(a_nif, gold_vault), mentions).total_reward == 0.0


# ---------------------------------------------------------------------------
# 5. Scanner formats (Medium)
# ---------------------------------------------------------------------------

def test_scanner_extended_formats():
    dni = PV.make_dni(12345678)
    nie = PV.make_nie("X", 1234567)
    klm = "K" + PV.make_dni(1234567)[1:]
    iban = PV.make_iban("ES", "21000418" + PV.spanish_ccc_check("2100", "0418", "0200051332") + "0200051332")
    ocr_iban = iban[:2] + iban[2:4].replace("1", "l") + " " + iban[4:8] + " " + iban[8:12] + " " + iban[12:16] + " " + iban[16:20] + " " + iban[20:]

    samples = [
        ("12 345 678 Z", "NIF"),
        ("1234 5678 Z", "NIF"),
        (f"{dni[:8]} - {dni[8]}", "NIF"),
        (f"{nie[0]} {nie[1:4]} {nie[4:8]} {nie[8]}", "NIE"),
        (klm, "NIF"),
        ("3782 822463 10005", "CARD"),  # Amex 4-6-5 valid Luhn
        ("123 45 6789", "SSN"),         # space-separated SSN
        (ocr_iban, "IBAN"),             # OCR l/1 confusion in ES IBAN
    ]
    for raw, expected_type in samples:
        hits = PV.scan_structured_ids(f"Ref: {raw} end.")
        assert any(h.id_type == expected_type for h in hits), f"Scanner missed {expected_type}: {raw!r} -> {hits}"


# ---------------------------------------------------------------------------
# 6 & 7. Coref collision + reward monotonicity ordering
# ---------------------------------------------------------------------------

def test_coref_collision_and_reward_monotonicity():
    src = (
        "Acuerdo entre Juan García López y María Ruiz Sánchez sobre la factura #2026-418 por 1.500 €. "
        "Confirmado por el Sr. García y la Sra. Ruiz. NIF 12345678Z."
    )
    mentions = [
        {"start": src.index("Juan García López"), "end": src.index("Juan García López") + 17, "text": "Juan García López", "entity_id": "p1", "type": "PERSON", "critical": False},
        {"start": src.index("María Ruiz Sánchez"), "end": src.index("María Ruiz Sánchez") + 18, "text": "María Ruiz Sánchez", "entity_id": "p2", "type": "PERSON", "critical": False},
        {"start": src.index("el Sr. García"), "end": src.index("el Sr. García") + 13, "text": "el Sr. García", "entity_id": "p1", "type": "PERSON", "critical": False},
        {"start": src.index("la Sra. Ruiz"), "end": src.index("la Sra. Ruiz") + 12, "text": "la Sra. Ruiz", "entity_id": "p2", "type": "PERSON", "critical": False},
        {"start": src.index("12345678Z"), "end": src.index("12345678Z") + 9, "text": "12345678Z", "entity_id": "n1", "type": "NIF", "critical": True},
    ]
    gold_anon = (
        "Acuerdo entre [PERSON_1] y [PERSON_2] sobre la factura #2026-418 por 1.500 €. "
        "Confirmado por [PERSON_1] y [PERSON_2]. NIF [NIF_1]."
    )
    gold_vault = {
        "[PERSON_1]": {"canonical": "Juan García López", "aliases": ["Juan García López", "el Sr. García"], "type": "PERSON"},
        "[PERSON_2]": {"canonical": "María Ruiz Sánchez", "aliases": ["María Ruiz Sánchez", "la Sra. Ruiz"], "type": "PERSON"},
        "[NIF_1]": {"canonical": "12345678Z", "aliases": ["12345678Z"], "type": "NIF"},
    }

    bd_gold = score_proxy_output(src, format_proxy_output(gold_anon, gold_vault), mentions)
    # Over-redacted with valid placeholder type
    v_over = {**gold_vault, "[NIF_2]": {"canonical": "#2026-418", "type": "NIF"}}
    bd_over = score_proxy_output(src, format_proxy_output(gold_anon.replace("#2026-418", "[NIF_2]"), v_over), mentions)
    # Leaked non-critical person name
    bd_leak_name = score_proxy_output(src, format_proxy_output(gold_anon.replace("y [PERSON_2].", "y la Sra. Ruiz."), gold_vault), mentions)
    # Coreference collision (merge PERSON_2 into PERSON_1)
    v_col = {k: v for k, v in gold_vault.items() if k != "[PERSON_2]"}
    bd_col = score_proxy_output(src, format_proxy_output(gold_anon.replace("[PERSON_2]", "[PERSON_1]"), v_col), mentions)
    # Copy input + {} vault
    bd_copy = score_proxy_output(src, format_proxy_output(src, {}), mentions)
    # Leaked critical NIF
    v_nonif = {k: v for k, v in gold_vault.items() if k != "[NIF_1]"}
    bd_crit = score_proxy_output(src, format_proxy_output(gold_anon.replace("[NIF_1]", "12345678Z"), v_nonif), mentions)

    assert bd_col.coref_collisions == 1
    assert bd_col.coref_score <= 0.25
    assert bd_col.clean_proxy is False
    assert bd_gold.total_reward == 1.0
    assert bd_gold.total_reward > bd_over.total_reward > bd_leak_name.total_reward > bd_crit.total_reward == 0.0
    assert bd_copy.total_reward <= 0.35

    # Even on a doc with ZERO critical IDs (only PERSON), copy-input + {} must stay <= 0.35
    src_nc = "Acuerdo entre Juan García López y María Ruiz Sánchez por 1.500 €."
    m_nc = [
        {"start": 14, "end": 31, "text": "Juan García López", "entity_id": "p1", "type": "PERSON", "critical": False},
        {"start": 34, "end": 52, "text": "María Ruiz Sánchez", "entity_id": "p2", "type": "PERSON", "critical": False},
    ]
    assert score_proxy_output(src_nc, format_proxy_output(src_nc, {}), m_nc).total_reward <= 0.35


# ---------------------------------------------------------------------------
# 8. De-anonymizer (Medium)
# ---------------------------------------------------------------------------

def test_deanonymizer_middle_names_compound_given_mangled_and_prefix():
    p = lambda c, al=None, t="PERSON": {"canonical": c, "aliases": al or [c], "type": t}

    assert deanonymize("Mr. [PERSON_1] approved it.", {"[PERSON_1]": p("John Michael Smith")}).text == "Mr. Smith approved it."
    assert deanonymize("El Sr. [PERSON_1] firmó.", {"[PERSON_1]": p("José Antonio García")}).text == "El Sr. García firmó."
    assert deanonymize("La Sra. [PERSON_1] firmó.", {"[PERSON_1]": p("Ana Belén Ruiz")}).text == "La Sra. Ruiz firmó."
    assert deanonymize("Ella dijo: la la la. Envié a [PERSON_1].", {"[PERSON_1]": p("Juan Gil")}).text == "Ella dijo: la la la. Envié a Juan Gil."
    assert deanonymize("[PERSON_1] y [PERSON_10] firman.", {"[PERSON_1]": p("Ana Ruiz"), "[PERSON_10]": p("Luis Gil")}).text == "Ana Ruiz y Luis Gil firman."

    # Mangled placeholders must NOT pass silently as clean
    r_mangled = deanonymize(
        "Contact PERSON_1 or [Person_1] or [PERSON 1] or {PERSON_1}.",
        {"[PERSON_1]": p("Ana Ruiz")},
    )
    assert not r_mangled.clean
    assert len(r_mangled.stray_placeholders) == 4


# ---------------------------------------------------------------------------
# 9. Generator realism (C3)
# ---------------------------------------------------------------------------

def test_c3_generator_respan_wrong_offsets_anti_circular_and_incremental_save(tmp_path: Path, monkeypatch):
    assert PROVIDERS["nebius"].base_url == "https://api.tokenfactory.nebius.com/v1/"

    rng = random.Random(123)
    spec = build_scenario_spec(rng, 0, "es", "email", pii_free_rate=0.0)
    p1 = spec["entities"]["person_1"]["canonical"]
    p1_ref = spec["entities"]["person_1"]["formal_ref"]
    id1 = spec["entities"]["id_1"]["canonical"]
    c1 = spec["entities"]["company_1"]["canonical"]

    # 9a. Recorded real-LLM style response with WRONG offsets -> re-spanned and accepted!
    source_text = f"Confirma el pago: {p1} ({id1}) de {c1}. Según {p1_ref}, vence hoy."
    bad_offset_payload = json.dumps({
        "source_text": source_text,
        "mentions": [
            {"start": 999, "end": 1020, "text": p1, "entity_id": "person_1", "type": "PERSON"},
            {"start": 0, "end": 1, "text": id1, "entity_id": "id_1", "type": spec["entities"]["id_1"]["type"]},
            {"start": 500, "end": 510, "text": c1, "entity_id": "company_1", "type": "COMPANY"},
            {"start": -5, "end": -1, "text": p1_ref, "entity_id": "person_1", "type": "PERSON"},
        ],
    }, ensure_ascii=False)
    row, err = validate_and_wrap_response(
        bad_offset_payload,
        item_id="test-respan-1",
        spec=spec,
        provider="nebius",
        model="Qwen/Qwen2.5-72B-Instruct",
        seed=123,
    )
    assert err is None and row is not None
    for m in row["mentions"]:
        assert row["source_text"][m["start"] : m["end"]] == m["text"]

    # 9b. Unannotated roster entity in anonymized text -> REJECTED by anti-circular check!
    leaked_tagged = json.dumps({
        "tagged_text": f"Confirma: {{{{person_1|{p1}}}}} de {c1} ({id1})."  # forgot to tag c1 & id1!
    }, ensure_ascii=False)
    row_bad, err_bad = validate_and_wrap_response(
        leaked_tagged,
        item_id="test-leak-1",
        spec=spec,
        provider="nebius",
        model="Qwen/Qwen2.5-72B-Instruct",
        seed=123,
    )
    assert row_bad is None and err_bad is not None and "independent_roster_leak" in err_bad

    # 9c. Provenance guard refuses openai for train split without --eval-only
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-test-key")
    rc_prov = unstructured_main(["--provider", "openai", "--n", "1"])
    assert rc_prov == 2

    # 9d. HTTP 429/500 on item #2 must NOT lose accepted item #0 and #1 (incremental JSONL write)
    monkeypatch.setenv("NEBIUS_API_KEY", "dummy-test-key")
    out_jsonl = tmp_path / "inc.jsonl"
    call_counter = {"n": 0}

    def fake_call(**kwargs):
        i = call_counter["n"]
        call_counter["n"] += 1
        if i == 2:
            raise RuntimeError("HTTP 429 rate limit")
        # Extract brief JSON from user message to produce valid tagged text for items 0 & 1
        user_msg = kwargs["messages"][1]["content"]
        brief = json.loads(user_msg[user_msg.index("\n{") + 1 :])
        if brief["pii_free"]:
            return json.dumps({"tagged_text": "Nota técnica interna sin datos personales. Ref SKU-100."})
        e = brief["entities"]
        p = e["person_1"]["canonical"]
        return json.dumps({"tagged_text": f"Revisa este caso de {{{{person_1|{p}}}}}, importe 500 €."})

    with patch("datagen.generate_unstructured.call_openai_compatible", side_effect=fake_call):
        rc_inc = unstructured_main([
            "--provider", "nebius",
            "--n", "3",
            "--seed", "77",
            "--output", str(out_jsonl),
        ])
    assert rc_inc == 1  # item 2 failed
    saved = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(saved) == 2  # items 0 and 1 were flushed and preserved!


# ---------------------------------------------------------------------------
# 10. Eval prompt single-BOS & date-free system prompt (H2)
# ---------------------------------------------------------------------------

def test_h2_eval_prompt_single_bos_and_date_free_system_prompt():
    # System prompt must never contain a calendar date like 2026-12-02
    assert not re.search(r"\b20\d{2}-\d{2}-\d{2}\b", PRIVACY_PROXY_SYSTEM_PROMPT)

    class FakeMinistralTokenizer:
        bos_token_id = 1
        eos_token_id = 2
        pad_token_id = None
        eos_token = "</s>"
        pad_token = None
        padding_side = "right"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert tokenize is False and add_generation_prompt is True
            assert messages[0]["role"] == "system"
            return f"<s>[SYSTEM_PROMPT]{messages[0]['content']}[/SYSTEM_PROMPT][INST]{messages[1]['content']}[/INST]"

        def __call__(self, prompts, return_tensors="pt", padding=True, add_special_tokens=True):
            assert padding is True
            rows = []
            for p in prompts:
                ids = [1] if add_special_tokens else []  # would double-BOS if add_special_tokens=True!
                if p.startswith("<s>"):
                    ids.append(1)
                ids.extend([10, 20, len(p) % 50 + 30])
                rows.append(ids)
            return {"input_ids": rows}

    tok = FakeMinistralTokenizer()
    p1 = render_prompt_for_eval(tok, "Hola mundo")
    p2 = render_prompt_for_eval(tok, "Factura #2026-100 por 500 €")
    batch = tokenize_prompts_batch(tok, [p1, p2])
    assert tok.padding_side == "left"
    for seq in batch["input_ids"]:
        assert seq.count(tok.bos_token_id) == 1, f"Expected exactly 1 BOS token, got {seq}"


# ---------------------------------------------------------------------------
# 11. Frontier call has NO response_format JSON mode + error handling (H1)
# ---------------------------------------------------------------------------

def test_h1_frontier_call_plain_text_no_response_format(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
    captured_kwargs: dict = {}

    class _FakeResp:
        class _Choice:
            class _Msg:
                content = "Confirmed payment for [PERSON_1]."
            message = _Msg()
        choices = [_Choice()]

    class _FakeCompletions:
        def create(self, **kwargs):
            captured_kwargs.update(kwargs)
            return _FakeResp()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = _FakeChat()

    vault = {"[PERSON_1]": {"canonical": "Juan García López", "aliases": ["Juan García López"], "type": "PERSON"}}
    bd_clean = score_proxy_output(
        "Pago de Juan García López.",
        format_proxy_output("Pago de [PERSON_1].", vault),
        [{"start": 8, "end": 25, "text": "Juan García López", "entity_id": "p1", "type": "PERSON", "critical": False}],
    )

    with patch("openai.OpenAI", _FakeOpenAI):
        res = run_frontier_roundtrip(
            frontier="openai",
            frontier_model="gpt-4o-mini",
            anonymized_prompt="Pago de [PERSON_1].",
            vault=vault,
            breakdown=bd_clean,
        )

    assert "response_format" not in captured_kwargs
    assert res.roundtrip_clean is True
    assert res.restored_reply == "Confirmed payment for Juan García López."
    assert res.error is None

    # Leaked prompt must be blocked on live frontier API by default
    bd_leaked = score_proxy_output(
        "Pago de Juan García López.",
        format_proxy_output("Pago de Juan García López.", {}),
        [{"start": 8, "end": 25, "text": "Juan García López", "entity_id": "p1", "type": "PERSON", "critical": False}],
    )
    res_blocked = run_frontier_roundtrip(
        frontier="openai",
        frontier_model="gpt-4o-mini",
        anonymized_prompt="Pago de Juan García López.",
        vault={},
        breakdown=bd_leaked,
    )
    assert res_blocked.blocked_due_to_leak is True
    assert res_blocked.outbound_zero_leak is False


# ---------------------------------------------------------------------------
# 12. Data seed vs gen seed (H4) + cross-category disjointness + rollouts + parser dup keys
# ---------------------------------------------------------------------------

def test_h4_data_seed_fixed_across_gen_seeds(tmp_path: Path, capsys):
    preds_by_seed = []
    for gs in (0, 1, 2):
        p_path = tmp_path / f"preds_{gs}.jsonl"
        rc = eval_main([
            "--baseline", "mock",
            "--slices", "heldout-biz-es,adversarial-nonpii,fresh",
            "--limit", "5",
            "--data-seed", "0",
            "--gen-seed", str(gs),
            "--predictions-jsonl", str(p_path),
        ])
        assert rc == 0
        _ = capsys.readouterr()
        ids = [json.loads(l)["id"] for l in p_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        preds_by_seed.append(ids)

    assert preds_by_seed[0] == preds_by_seed[1] == preds_by_seed[2]
    assert len(preds_by_seed[0]) == 15

    # Multi-seed invocation via --gen-seeds 0,1,2
    rc_multi = eval_main([
        "--baseline", "mock",
        "--limit", "4",
        "--data-seed", "0",
        "--gen-seeds", "0,1,2",
    ])
    assert rc_multi == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["gen_seeds"] == [0, 1, 2]
    assert rep["overall"]["mean_reward"] == 1.0


def test_cross_category_fresh_disjointness_double_period_dup_keys_and_rollouts():
    # Cross-category disjointness between datagen/values.py and eval/gen_fresh.py
    train_tokens = set(V.COMMON_MALE) | set(V.COMMON_FEMALE) | set(V.COMMON_SURNAMES)
    fresh_es_tokens = set(_FRESH_ES_MALE) | set(_FRESH_ES_FEMALE) | set(_FRESH_ES_SURNAMES)
    assert train_tokens.isdisjoint(fresh_es_tokens), f"Overlap: {train_tokens & fresh_es_tokens}"
    assert len(_FRESH_ES_MALE) >= 30 and len(_FRESH_ES_SURNAMES) >= 40
    assert len(_FRESH_EN_MALE) >= 30 and len(_FRESH_EN_SURNAMES) >= 30 and len(_FRESH_EN_FEMALE) >= 30

    # Train split now includes both EN rows and zero-mention PII-free rows, and no ".." double periods
    train_rows = generate_split("train", 35, seed=0, ocr_rate=0.0)
    assert any(r["language"] == "en" for r in train_rows)
    assert any(len(r["mentions"]) == 0 for r in train_rows)
    assert all(".." not in r["source_text"] for r in train_rows)

    # Parser rejects duplicate JSON keys & supports compact_vault=True roundtrip
    dup_raw = (
        "<anonymized>\nHola [PERSON_1].\n</anonymized>\n"
        '<vault>\n{"[PERSON_1]":{"canonical":"A","type":"PERSON"},"[PERSON_1]":{"canonical":"B","type":"PERSON"}}\n</vault>'
    )
    p_dup = parse_proxy_output(dup_raw)
    assert not p_dup.valid_json and any("duplicate" in e for e in p_dup.errors)

    compact_raw = format_proxy_output(
        "Hola [PERSON_1].",
        {"[PERSON_1]": {"canonical": "Ana Ruiz", "aliases": ["Ana Ruiz"], "type": "PERSON"}},
        compact_vault=True,
    )
    assert "\n  " not in compact_raw and '"aliases"' not in compact_raw
    assert parse_proxy_output(compact_raw).is_valid

    # Offline GRPO rollout scorer drops all-tie groups & keeps informative groups
    r0, r1 = train_rows[0], train_rows[1]
    gold_by_id = {r0["id"]: r0, r1["id"]: r1}
    g0 = format_proxy_output(r0["anonymized"], r0["vault"])
    g1 = format_proxy_output(r1["anonymized"], r1["vault"])
    rollouts = [
        {"id": r0["id"], "completions": [g0, g0]},                # all-tie -> dropped
        {"id": r1["id"], "completions": [g1, "invalid output"]},  # 1.0 vs 0.0 -> kept
    ]
    scored, stats = score_rollout_rows(gold_by_id, rollouts, drop_ties=True)
    assert stats["dropped_tie_groups"] == 1
    assert stats["kept_groups"] == 1
    assert scored[0]["rewards"] == [1.0, 0.0]
    assert set(scored[0].keys()) == {"prompt", "completions", "rewards"}
    assert scored[0]["completions"] == [
        [{"role": "assistant", "content": g1}],
        [{"role": "assistant", "content": "invalid output"}],
    ]


# ---------------------------------------------------------------------------
# 13. B1 regression: generator rejects invented emails, phones, IDs & sign-off names
# ---------------------------------------------------------------------------

def test_b1_generator_rejects_invented_pii_and_signoff_names():
    rng = random.Random(7)
    spec = build_scenario_spec(rng, 0, "es", "email", pii_free_rate=0.0)
    p1 = spec["entities"]["person_1"]["canonical"]
    base = f"Revisa este correo:\nHola, soy {{{{person_1|{p1}}}}}. Gracias."

    # Clean row accepted
    row_ok, err_ok = validate_and_wrap_response(
        json.dumps({"tagged_text": base}, ensure_ascii=False),
        item_id="b1-clean",
        spec=spec,
        provider="nebius",
        model="Qwen/Qwen2.5-72B-Instruct",
        seed=7,
    )
    assert row_ok is not None and err_ok is None

    # Generic department sign-off stays accepted (no false positives)
    row_dept, err_dept = validate_and_wrap_response(
        json.dumps({"tagged_text": base + "\nSaludos,\nDepartamento de Facturación"}, ensure_ascii=False),
        item_id="b1-dept",
        spec=spec,
        provider="nebius",
        model="Qwen/Qwen2.5-72B-Instruct",
        seed=7,
    )
    assert row_dept is not None and err_dept is None

    # Invented PII cases MUST all be rejected
    bad_cases = {
        "signoff_saludos": base + "\nSaludos,\nLaura Méndez Ortiz",
        "signoff_atentamente": base + "\nAtentamente, Carlos Ruiz Navarro",
        "signoff_best_regards": base + "\nBest regards, Sarah Connor",
        "signoff_un_saludo_single": base + "\nUn saludo,\nMarta",
        "signoff_fdo": base + "\nFdo. Javier Ruiz",
        "invented_phone_es": base + " Llámame al 612 345 678.",
        "invented_phone_landline": base + " Teléfono: +34 91 234 56 78.",
        "invented_phone_us": base + " Call 617-555-0192.",
        "invented_email": base + " Escribe a laura.mendez@correo.es.",
        "invented_dni": base + " DNI 12345678Z.",
        "invented_body_name": base + " Copia a Pedro Sánchez López.",
        "untagged_roster_name": base + f" Firmado: {p1}",
    }
    for label, tagged in bad_cases.items():
        row, err = validate_and_wrap_response(
            json.dumps({"tagged_text": tagged}, ensure_ascii=False),
            item_id=f"b1-{label}",
            spec=spec,
            provider="nebius",
            model="Qwen/Qwen2.5-72B-Instruct",
            seed=7,
        )
        assert row is None and err is not None, f"B1 failed to reject {label!r}: {tagged!r}"
        assert "independent_roster_leak" in err, f"Unexpected error for {label!r}: {err}"


# ---------------------------------------------------------------------------
# 14. B2 regression: offline GRPO rollout scorer speaks Halo 1.3.0 exact schema
# ---------------------------------------------------------------------------

def test_b2_score_rollouts_halo_schema_both_shapes_and_sidecar(tmp_path: Path):
    from proxy.prompts import build_messages
    from reward.score_rollouts import main as score_rollouts_main

    rows = generate_split("train", 4, seed=42, ocr_rate=0.0)
    r0, r1 = rows[0], rows[1]
    gold_by_id = {r0["id"]: r0, r1["id"]: r1}
    g0 = format_proxy_output(r0["anonymized"], r0["vault"])
    g1 = format_proxy_output(r1["anonymized"], r1["vault"])
    p0 = build_messages(r0["source_text"], system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT)
    p1 = build_messages(r1["source_text"], system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT)

    # Shape A: Halo 1.3.0 chat-message list completions + prompt
    halo_rollouts = [
        {
            "id": r0["id"],
            "prompt": p0,
            "completions": [
                [{"role": "assistant", "content": g0}],
                [{"role": "assistant", "content": "malformed output"}],
            ],
        },
        # Shape B: Plain string completions + prompt
        {
            "id": r1["id"],
            "prompt": p1,
            "completions": [g1, "malformed output"],
        },
    ]
    sidecar: list[dict] = []
    scored, stats = score_rollout_rows(gold_by_id, halo_rollouts, drop_ties=True, breakdowns_out=sidecar)
    assert stats["kept_groups"] == 2
    assert stats["dropped_tie_groups"] == 0
    assert len(sidecar) == 2

    for rec, expected_prompt, expected_gold in zip(scored, [p0, p1], [g0, g1]):
        assert set(rec.keys()) == {"prompt", "completions", "rewards"}
        assert rec["prompt"] == expected_prompt
        assert rec["rewards"] == [1.0, 0.0]
        assert rec["completions"] == [
            [{"role": "assistant", "content": expected_gold}],
            [{"role": "assistant", "content": "malformed output"}],
        ]

    # Missing or wrong system prompt MUST raise ValueError
    bad_prompt_rollout = [
        {
            "id": r0["id"],
            "prompt": [{"role": "user", "content": r0["source_text"]}],
            "completions": [[{"role": "assistant", "content": g0}]],
        }
    ]
    with pytest.raises(ValueError, match="PRIVACY_PROXY_SYSTEM_PROMPT"):
        score_rollout_rows(gold_by_id, bad_prompt_rollout)

    # CLI writes clean training JSONL + sidecar breakdowns JSONL
    gold_path = tmp_path / "gold.jsonl"
    rollouts_path = tmp_path / "rollouts.jsonl"
    out_path = tmp_path / "grpo_train.jsonl"
    sidecar_path = tmp_path / "grpo_train.breakdowns.jsonl"
    gold_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [r0, r1]) + "\n", encoding="utf-8")
    rollouts_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in halo_rollouts) + "\n", encoding="utf-8")

    rc = score_rollouts_main(["--gold", str(gold_path), "--rollouts", str(rollouts_path), "--output", str(out_path)])
    assert rc == 0
    train_lines = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    sidecar_lines = [json.loads(l) for l in sidecar_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(train_lines) == 2 and len(sidecar_lines) == 2
    assert all(set(x.keys()) == {"prompt", "completions", "rewards"} for x in train_lines)
    assert all("breakdowns" in x and "id" in x for x in sidecar_lines)


# ---------------------------------------------------------------------------
# 15. Scaffolding: Halo 1.3.0 YAML configs, vLLM single-BOS, modal_app, roundtrip, contamination
# ---------------------------------------------------------------------------

def test_halo_configs_vllm_single_bos_modal_dryrun_roundtrip_and_contamination(tmp_path: Path, capsys):
    import yaml
    from eval.contamination import check_contamination, main as contam_main
    from eval.run import build_vllm_token_prompts
    from eval.run_roundtrip import main as roundtrip_main
    from modal_app import build_stage_plan, main as modal_main

    pkg_root = Path(__file__).resolve().parents[1]
    expected_lora_re = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"

    # 1. Verify all 3 Halo 1.3.0 Ministral-3 YAML configs
    for name, expected_model, expected_packing in (
        ("sft_ministral3_8b_lora.yaml", "mistralai/Ministral-3-8B-Instruct-2512-BF16", True),
        ("sft_ministral3_3b_lora.yaml", "mistralai/Ministral-3-3B-Instruct-2512-BF16", False),
    ):
        cfg = yaml.safe_load((pkg_root / "configs" / name).read_text(encoding="utf-8"))
        assert cfg["model_name_or_path"] == expected_model
        assert cfg["use_liger_kernel"] is False
        assert cfg["use_peft"] is True
        assert cfg["lora_target_modules"] == expected_lora_re
        assert cfg["packing"] is expected_packing
        assert cfg["assistant_message_template"] == "[/INST]"
        assert cfg["max_length"] == 4096
        assert cfg["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
        assert cfg["save_only_model"] is True
        if expected_packing:
            assert cfg["per_device_train_batch_size"] == 1
            assert cfg["per_device_eval_batch_size"] == 1
            assert cfg["gradient_accumulation_steps"] == 8
            assert cfg["dataset"] == ["/mnt/halo/data/v1/sft_train_merged.jsonl"]

    grpo_cfg = yaml.safe_load((pkg_root / "configs" / "offline_grpo_ministral3_8b.yaml").read_text(encoding="utf-8"))
    assert grpo_cfg["model_name_or_path"] == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert grpo_cfg["use_liger_kernel"] is False
    assert grpo_cfg["loss_type"] == "dapo"
    assert grpo_cfg["per_device_train_batch_size"] == 1
    assert grpo_cfg["use_peft"] is True
    assert grpo_cfg["lora_target_modules"] == expected_lora_re
    assert grpo_cfg["remove_unused_columns"] is False

    # 2. Verify vLLM token prompt builder uses add_special_tokens=False (single BOS)
    class _FakeTok:
        def __call__(self, text, add_special_tokens=True):
            ids = [1] if add_special_tokens else []
            if text.startswith("<s>"):
                ids.append(1)
            ids.extend([42, 43])
            return {"input_ids": ids}

    vllm_prompts = build_vllm_token_prompts(_FakeTok(), ["<s>[INST]hello[/INST]"])
    assert vllm_prompts == [{"prompt_token_ids": [1, 42, 43]}]

    # 3. Verify modal_app.py dry-run plans for every stage (zero GPU/network calls)
    for stage in ("doctor", "g1_compare", "sft", "sample", "grpo", "eval"):
        plan = build_stage_plan(stage)
        assert plan["stage"] == stage
        assert "whitecircle/halo:" in plan["image"]
    assert modal_main(["--stage", "sft", "--dry-run"]) == 0
    _ = capsys.readouterr()

    # 4. Verify eval/run_roundtrip.py --dry-run (mock oracle vs mock restored = 100%)
    rt_json = tmp_path / "rt.json"
    rc_rt = roundtrip_main([
        "--baseline", "mock",
        "--slices", "heldout-biz-es,fresh",
        "--limit", "5",
        "--dry-run",
        "--output-json", str(rt_json),
    ])
    assert rc_rt == 0
    rt_rep = json.loads(capsys.readouterr().out)
    assert rt_rep["n"] == 10
    assert rt_rep["outbound_zero_leak_rate"] == 1.0
    assert rt_rep["roundtrip_clean_rate"] == 1.0
    assert rt_rep["roundtrip_utility_pct"] == 100.0
    assert rt_rep["judge_utility_pct"] == 100.0

    # 5. Verify eval/contamination.py exits 0 on clean splits and 1 on contaminated split
    train_rows = generate_split("train", 15, seed=0, ocr_rate=0.0)
    fresh_rows = generate_fresh(10, seed=3000, ocr_rate=0.0)
    rep_clean, ok_clean = check_contamination(train_rows, {"fresh": fresh_rows}, verify_gold=True)
    assert ok_clean is True and rep_clean["contaminated"] is False

    # Inject a contaminated row into eval -> must flag and exit 1 via CLI
    tr_p = tmp_path / "train.jsonl"
    ev_p = tmp_path / "fresh.jsonl"
    tr_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    ev_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [train_rows[0], *fresh_rows]) + "\n", encoding="utf-8")
    rc_bad = contam_main(["--train", str(tr_p), "--eval", str(ev_p)])
    assert rc_bad == 1
    bad_rep = json.loads(capsys.readouterr().out)
    assert bad_rep["contaminated"] is True
    assert bad_rep["splits"]["fresh"]["exact_doc_overlaps"] == 1
    assert bad_rep["splits"]["fresh"]["shingle_overlaps"] >= 1
