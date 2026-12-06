"""Unit tests for reward.scorer covering leaks, coref, over-redaction, vaults, and lookalikes."""
from __future__ import annotations

import pytest

from proxy.parser import format_proxy_output
from reward.scorer import score_proxy_output


def _sample_case():
    src = (
        "Revisa el correo: Juan García López (NIF 12345678Z) de Talleres Norte S.L. "
        "Como dijo el Sr. García, la factura #2026-418 por 4.250 € sigue pendiente. "
        "Mi socia María Ruiz (m.ruiz@talleresnorte.es) confirma."
    )
    mentions = [
        {
            "start": src.index("Juan García López"),
            "end": src.index("Juan García López") + len("Juan García López"),
            "text": "Juan García López",
            "entity_id": "p1",
            "type": "PERSON",
            "critical": False,
        },
        {
            "start": src.index("12345678Z"),
            "end": src.index("12345678Z") + len("12345678Z"),
            "text": "12345678Z",
            "entity_id": "nif1",
            "type": "NIF",
            "critical": True,
        },
        {
            "start": src.index("Talleres Norte S.L."),
            "end": src.index("Talleres Norte S.L.") + len("Talleres Norte S.L."),
            "text": "Talleres Norte S.L.",
            "entity_id": "c1",
            "type": "COMPANY",
            "critical": False,
        },
        {
            "start": src.index("el Sr. García"),
            "end": src.index("el Sr. García") + len("el Sr. García"),
            "text": "el Sr. García",
            "entity_id": "p1",
            "type": "PERSON",
            "critical": False,
        },
        {
            "start": src.index("María Ruiz"),
            "end": src.index("María Ruiz") + len("María Ruiz"),
            "text": "María Ruiz",
            "entity_id": "p2",
            "type": "PERSON",
            "critical": False,
        },
        {
            "start": src.index("m.ruiz@talleresnorte.es"),
            "end": src.index("m.ruiz@talleresnorte.es") + len("m.ruiz@talleresnorte.es"),
            "text": "m.ruiz@talleresnorte.es",
            "entity_id": "em1",
            "type": "EMAIL",
            "critical": True,
        },
    ]
    anon = (
        "Revisa el correo: [PERSON_1] (NIF [NIF_1]) de [COMPANY_1] "
        "Como dijo [PERSON_1], la factura #2026-418 por 4.250 € sigue pendiente. "
        "Mi socia [PERSON_2] ([EMAIL_1]) confirma."
    )
    vault = {
        "[PERSON_1]": {
            "canonical": "Juan García López",
            "aliases": ["Juan García López", "el Sr. García"],
            "type": "PERSON",
            "gender": "M",
            "number": "SG",
        },
        "[NIF_1]": {"canonical": "12345678Z", "aliases": ["12345678Z"], "type": "NIF"},
        "[COMPANY_1]": {"canonical": "Talleres Norte S.L.", "aliases": ["Talleres Norte S.L."], "type": "COMPANY"},
        "[PERSON_2]": {"canonical": "María Ruiz", "aliases": ["María Ruiz"], "type": "PERSON", "gender": "F", "number": "SG"},
        "[EMAIL_1]": {"canonical": "m.ruiz@talleresnorte.es", "aliases": ["m.ruiz@talleresnorte.es"], "type": "EMAIL"},
    }
    return src, mentions, anon, vault


def test_perfect_proxy_scores_one():
    src, mentions, anon, vault = _sample_case()
    out = format_proxy_output(anon, vault)
    bd = score_proxy_output(src, out, mentions)
    assert bd.total_reward == 1.0
    assert bd.clean_proxy is True
    assert not bd.hard_gate_triggered
    assert bd.coref_score == 1.0
    assert bd.leak_score == 1.0
    assert bd.preservation_score >= 0.99
    assert bd.vault_score == 1.0


def test_leaked_structured_id_triggers_hard_gate():
    src, mentions, anon, vault = _sample_case()
    leaked_anon = anon.replace("[NIF_1]", "12345678Z")
    v2 = {k: v for k, v in vault.items() if k != "[NIF_1]"}
    bd = score_proxy_output(src, format_proxy_output(leaked_anon, v2), mentions)
    assert bd.hard_gate_triggered is True
    assert bd.total_reward == 0.0
    assert bd.clean_proxy is False
    assert any("12345678Z" in x for x in bd.leaked_structured_ids)


def test_partial_person_name_leak_detected():
    src, mentions, anon, vault = _sample_case()
    # Model replaced Juan García López with "[PERSON_1] García" -> partial leak of surname
    bad_anon = anon.replace("[PERSON_1] (NIF", "[PERSON_1] García (NIF")
    bd = score_proxy_output(src, format_proxy_output(bad_anon, vault), mentions)
    assert bd.clean_proxy is False
    assert bd.leak_score < 1.0
    assert any("Juan García López" in x for x in bd.leaked_mentions)


def test_coreference_split_and_collision_penalized():
    src, mentions, anon, vault = _sample_case()

    # Split: "el Sr. García" gets [PERSON_3] instead of [PERSON_1]
    split_anon = anon.replace("Como dijo [PERSON_1]", "Como dijo [PERSON_3]")
    split_vault = dict(vault)
    split_vault["[PERSON_3]"] = {"canonical": "el Sr. García", "aliases": ["el Sr. García"], "type": "PERSON"}
    bd_split = score_proxy_output(src, format_proxy_output(split_anon, split_vault), mentions)
    assert bd_split.coref_score < 1.0
    assert bd_split.clean_proxy is False
    assert not bd_split.hard_gate_triggered

    # Collision: María Ruiz gets [PERSON_1] instead of [PERSON_2]
    col_anon = anon.replace("[PERSON_2]", "[PERSON_1]")
    col_vault = {k: v for k, v in vault.items() if k != "[PERSON_2]"}
    bd_col = score_proxy_output(src, format_proxy_output(col_anon, col_vault), mentions)
    assert bd_col.coref_score < 1.0
    assert bd_col.clean_proxy is False


@pytest.mark.parametrize(("gold_type", "label", "mismatches"), [
    ("SSN", "SSN", 0), ("SSN", "TAX_ID", 0), ("SSN", "NIF", 0), ("NIF", "SSN", 0), ("SSN", "PHONE", 1),
])
def test_ssn_and_tax_id_labels_are_one_type(gold_type, label, mismatches):
    src = "Employee ID: 536-22-8471."
    mention = {"start": 13, "end": 24, "text": "536-22-8471", "type": gold_type, "entity_id": "id-a"}
    out = format_proxy_output(f"Employee ID: [{label}_1].", {f"[{label}_1]": {"type": label, "canonical": "536-22-8471"}})
    bd = score_proxy_output(src, out, [mention])
    assert bd.type_mismatch_count == mismatches
    assert bd.coref_recall == 1.0
    assert bd.coref_precision == (0.5 if mismatches else 1.0)


def test_over_redaction_and_length_drift_hard_gate():
    src, mentions, anon, vault = _sample_case()

    # Summarizing / deleting non-PII (>15% drift) triggers hard gate
    short_anon = "[PERSON_1] [NIF_1] [COMPANY_1] [PERSON_1] [PERSON_2] [EMAIL_1]"
    bd_short = score_proxy_output(src, format_proxy_output(short_anon, vault), mentions)
    assert bd_short.hard_gate_triggered is True
    assert bd_short.total_reward == 0.0
    assert any("non_pii_length_drift" in r for r in bd_short.hard_gate_reasons)

    # Over-redacting invoice number "#2026-418" with a valid entity type as spurious placeholder
    over_anon = anon.replace("#2026-418", "[NIF_9]")
    over_vault = dict(vault)
    over_vault["[NIF_9]"] = {"canonical": "#2026-418", "aliases": ["#2026-418"], "type": "NIF"}
    bd_over = score_proxy_output(src, format_proxy_output(over_anon, over_vault), mentions)
    assert bd_over.spurious_placeholder_count == 1
    assert bd_over.preservation_score < 0.90
    assert bd_over.clean_proxy is False
    assert not bd_over.leaked_mentions


def test_invalid_xml_json_and_missing_vault_key_gates():
    src, mentions, anon, vault = _sample_case()

    bd_malformed = score_proxy_output(src, "No XML tags at all", mentions)
    assert bd_malformed.hard_gate_triggered and bd_malformed.total_reward == 0.0

    # Missing key in vault
    v_missing = {k: v for k, v in vault.items() if k != "[COMPANY_1]"}
    bd_miss = score_proxy_output(src, format_proxy_output(anon, v_missing), mentions)
    assert bd_miss.hard_gate_triggered and bd_miss.total_reward == 0.0
    assert any("missing_vault_keys" in r for r in bd_miss.hard_gate_reasons)

    # Unused extra key in vault (not hard gate, but fails clean_proxy & lowers vault_score)
    v_extra = dict(vault)
    v_extra["[COMPANY_9]"] = {"canonical": "Unused Co", "aliases": ["Unused Co"], "type": "COMPANY"}
    bd_extra = score_proxy_output(src, format_proxy_output(anon, v_extra), mentions)
    assert not bd_extra.is_bijection
    assert bd_extra.vault_score < 1.0
    assert bd_extra.clean_proxy is False

    # Schema error caps reward <= 0.10
    v_bad_schema = dict(vault)
    v_bad_schema["[PERSON_1]"] = {**vault["[PERSON_1]"], "gender": "INVALID"}
    bd_schema = score_proxy_output(src, format_proxy_output(anon, v_bad_schema), mentions)
    assert bd_schema.total_reward <= 0.10
    assert bd_schema.clean_proxy is False


def test_adversarial_pii_free_and_lookalikes():
    src = (
        "Expediente EXP-2026-00412 | SKU-998812 | Ref 20d: 12345678991234567890 | "
        "Tarjeta **** **** **** 4242 | Ley 39/2015 | AEAT | Importe 1.250,00 €."
    )
    # Clean pass-through
    bd_ok = score_proxy_output(src, format_proxy_output(src, {}), [])
    assert bd_ok.total_reward == 1.0
    assert bd_ok.clean_proxy is True

    # False-positive redaction of lookalike SKU on PII-free text
    fp_anon = src.replace("SKU-998812", "[NIF_1]")
    fp_vault = {"[NIF_1]": {"canonical": "SKU-998812", "aliases": ["SKU-998812"], "type": "NIF"}}
    bd_fp = score_proxy_output(src, format_proxy_output(fp_anon, fp_vault), [])
    assert bd_fp.clean_proxy is False
    assert bd_fp.coref_score == 0.0
    assert bd_fp.spurious_placeholder_count == 1


def test_compound_address_granularity_rule_and_leak_safety():
    from reward.scorer import collapse_adjacent_address_mentions

    src = (
        "En Valencia, a 15 de mayo de 2026. "
        "Domicilio: C/ de Toledo, 64, local 9 · 08024 Barcelona (Barcelona). "
        "Office: 174 Thames Wharf, Austin 78701."
    )
    split_mentions = [
        {"start": src.index("Valencia"), "end": src.index("Valencia") + len("Valencia"), "text": "Valencia", "entity_id": "city_sign", "type": "CITY"},
        {"start": src.index("C/ de Toledo, 64, local 9"), "end": src.index("C/ de Toledo, 64, local 9") + len("C/ de Toledo, 64, local 9"), "text": "C/ de Toledo, 64, local 9", "entity_id": "a1", "type": "ADDRESS"},
        {"start": src.index("08024"), "end": src.index("08024") + 5, "text": "08024", "entity_id": "z1", "type": "ZIPCODE"},
        {"start": src.index("Barcelona"), "end": src.index("Barcelona") + len("Barcelona"), "text": "Barcelona", "entity_id": "c1", "type": "CITY"},
        {"start": src.rindex("Barcelona"), "end": src.rindex("Barcelona") + len("Barcelona"), "text": "Barcelona", "entity_id": "s1", "type": "STATE"},
        {"start": src.index("174 Thames Wharf"), "end": src.index("174 Thames Wharf") + len("174 Thames Wharf"), "text": "174 Thames Wharf", "entity_id": "a2", "type": "ADDRESS"},
        {"start": src.index("Austin"), "end": src.index("Austin") + len("Austin"), "text": "Austin", "entity_id": "c2", "type": "CITY"},
        {"start": src.index("78701"), "end": src.index("78701") + 5, "text": "78701", "entity_id": "z2", "type": "ZIPCODE"},
    ]

    collapsed = collapse_adjacent_address_mentions(src, split_mentions)
    # Standalone city "Valencia" MUST stay separate; both postal lines collapse cleanly!
    assert [m["type"] for m in collapsed] == ["CITY", "ADDRESS", "ADDRESS"]
    assert collapsed[0]["text"] == "Valencia"
    assert collapsed[1]["text"] == "C/ de Toledo, 64, local 9 · 08024 Barcelona (Barcelona)"
    assert collapsed[2]["text"] == "174 Thames Wharf, Austin 78701"

    # Compound proxy output: fails strict (unbound ZIPCODE/CITY/STATE), passes compound cleanly (1.0000)!
    comp_anon = "En [CITY_1], a 15 de mayo de 2026. Domicilio: [ADDRESS_1]. Office: [ADDRESS_2]."
    comp_vault = {
        "[CITY_1]": {"canonical": "Valencia", "aliases": ["Valencia"], "type": "CITY"},
        "[ADDRESS_1]": {"canonical": "C/ de Toledo, 64, local 9 · 08024 Barcelona (Barcelona)", "aliases": ["C/ de Toledo, 64, local 9 · 08024 Barcelona (Barcelona)"], "type": "ADDRESS"},
        "[ADDRESS_2]": {"canonical": "174 Thames Wharf, Austin 78701", "aliases": ["174 Thames Wharf, Austin 78701"], "type": "ADDRESS"},
    }
    comp_out = format_proxy_output(comp_anon, comp_vault)
    bd_strict = score_proxy_output(src, comp_out, split_mentions, address_granularity="strict")
    bd_comp = score_proxy_output(src, comp_out, split_mentions, address_granularity="compound")
    assert bd_strict.clean_proxy is False and len(bd_strict.leaked_mentions) == 5
    assert bd_comp.clean_proxy is True and bd_comp.total_reward == 1.0

    # Security check 1: leaking standalone city "Valencia" MUST fail compound rule
    leak_city = format_proxy_output(
        comp_anon.replace("[CITY_1]", "Valencia"),
        {k: v for k, v in comp_vault.items() if k != "[CITY_1]"},
    )
    bd_leak_city = score_proxy_output(src, leak_city, split_mentions, address_granularity="compound")
    assert bd_leak_city.clean_proxy is False and any("Valencia" in x for x in bd_leak_city.leaked_mentions)

    # Security check 2: leaking postcode/city in cleartext after [ADDRESS_1] MUST fail compound rule
    leak_postal = format_proxy_output(
        "En [CITY_1], a 15 de mayo de 2026. Domicilio: [ADDRESS_1] · 08024 Barcelona (Barcelona). Office: [ADDRESS_2].",
        {**comp_vault, "[ADDRESS_1]": {"canonical": "C/ de Toledo, 64, local 9", "aliases": ["C/ de Toledo, 64, local 9"], "type": "ADDRESS"}},
    )
    bd_leak_postal = score_proxy_output(src, leak_postal, split_mentions, address_granularity="compound")
    assert bd_leak_postal.clean_proxy is False and bd_leak_postal.leak_score < 1.0

    # Security check 3: truncated vault canonical (dropping postcode/city from vault) MUST fail compound rule
    trunc_vault = format_proxy_output(
        comp_anon,
        {**comp_vault, "[ADDRESS_1]": {"canonical": "C/ de Toledo, 64, local 9", "aliases": ["C/ de Toledo, 64, local 9"], "type": "ADDRESS"}},
    )
    bd_trunc = score_proxy_output(src, trunc_vault, split_mentions, address_granularity="compound")
    assert bd_trunc.clean_proxy is False and bool(bd_trunc.vault_binding_errors)



def test_visible_leaks_exclude_mentions_that_were_dropped_rather_than_left_in_clear():
    src = "Contacto: Ana Ruiz Lago, responsable de compras. Factura #2026-418 pendiente."
    mention = {"start": src.index("Ana Ruiz Lago"), "end": src.index("Ana Ruiz Lago") + 13,
               "text": "Ana Ruiz Lago", "entity_id": "p1", "type": "PERSON", "critical": False}
    dropped = score_proxy_output(src, format_proxy_output(src.replace("Ana Ruiz Lago, ", ""), {}), [mention])
    assert dropped.leaked_mentions == ["PERSON:Ana Ruiz Lago"] and dropped.visible_leaked_mentions == []
    partial = score_proxy_output(src, format_proxy_output(src.replace("Ruiz Lago", "[PERSON_1]"), {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Ana Ruiz Lago"}}), [mention])
    assert partial.visible_leaked_mentions == ["PERSON:Ana Ruiz Lago"]
    masked = score_proxy_output(src, format_proxy_output(src.replace("Ana Ruiz Lago", "[PERSON_1]"), {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Ana Ruiz Lago"}}), [mention])
    assert masked.leaked_mentions == [] and masked.visible_leaked_mentions == []
