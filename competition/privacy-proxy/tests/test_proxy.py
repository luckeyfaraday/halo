"""Unit tests for proxy.prompts, proxy.validators, proxy.parser, and proxy.deanonymizer."""
from __future__ import annotations

import pytest

from proxy import validators as V
from proxy.deanonymizer import deanonymize
from proxy.grounding import prepare_proxy_output
from proxy.parser import (
    extract_placeholders,
    format_proxy_output,
    normalize_tax_id_output,
    parse_proxy_output,
    validate_vault_schema,
)
from proxy.prompts import (
    CRITICAL_ENTITY_TYPES,
    PRIVACY_PROXY_SYSTEM_PROMPT,
    build_messages,
    normalize_entity_type,
)


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------

def test_prompts_and_normalization():
    assert "<anonymized>" in PRIVACY_PROXY_SYSTEM_PROMPT
    assert "<vault>" in PRIVACY_PROXY_SYSTEM_PROMPT
    assert normalize_entity_type("org") == "COMPANY"
    assert normalize_entity_type("dni") == "NIF"
    assert normalize_entity_type("credit-card") == "CARD"
    assert "IBAN" in CRITICAL_ENTITY_TYPES

    msgs = build_messages("Hola mundo")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == PRIVACY_PROXY_SYSTEM_PROMPT
    msgs_with_asst = build_messages("Hola", "<anonymized>\nHola\n</anonymized>\n<vault>\n{}\n</vault>")
    assert len(msgs_with_asst) == 3 and msgs_with_asst[2]["role"] == "assistant"


# ---------------------------------------------------------------------------
# validators
# ---------------------------------------------------------------------------

def test_dni_nie_cif_nss_validators():
    dni = V.make_dni(12345678)
    assert dni == "12345678Z"
    assert V.is_valid_dni(dni)
    assert V.is_valid_dni("12.345.678-Z")
    assert V.is_valid_dni("12345678 z")
    assert not V.is_valid_dni("12345678A")
    assert V.is_valid_dni("K" + V.make_dni(1234567)[1:])

    nie = V.make_nie("X", 1234567)
    assert V.is_valid_nie(nie)
    assert V.is_valid_nie(f"{nie[0]}-{nie[1:8]}-{nie[8]}")
    assert not V.is_valid_nie("X1234567Z" if nie[-1] != "Z" else "X1234567A")

    cif_b = V.make_cif("B", "2812345")
    assert V.is_valid_cif(cif_b)
    assert V.is_valid_cif("ES" + cif_b)
    assert V.is_valid_cif(f"{cif_b[0]}-{cif_b[1:]}")
    assert not V.is_valid_cif(cif_b[:-1] + ("0" if cif_b[-1] != "0" else "1"))

    cif_p = V.make_cif("P", "2812345")  # letter-only control
    assert cif_p[-1].isalpha()
    assert V.is_valid_cif(cif_p)
    assert V.is_valid_nif(dni) and V.is_valid_nif(nie) and V.is_valid_nif(cif_b)

    nss = V.make_nss(28, 12345678)
    assert V.is_valid_nss(nss)
    assert V.is_valid_nss(f"{nss[:2]}/{nss[2:10]}/{nss[10:]}")
    assert not V.is_valid_nss("99" + nss[2:])
    assert not V.is_valid_nss(nss[:-2] + f"{(int(nss[-2:]) + 1) % 97:02d}")


def test_iban_ccc_bic_ssn_card_and_scanner():
    ccc_dc = V.spanish_ccc_check("2100", "0418", "0200051332")
    ccc = f"21000418{ccc_dc}0200051332"
    assert V.is_valid_ccc(ccc)
    assert not V.is_valid_ccc(ccc[:8] + "99" + ccc[10:])

    iban = V.make_iban("ES", ccc)
    assert V.is_valid_iban(iban)
    assert V.is_valid_iban(V.format_grouped(iban))
    assert not V.is_valid_iban("ES00" + ccc)
    assert not V.is_valid_iban("ZZ91" + ccc)

    assert V.is_valid_bic("CAIXESBBXXX")
    assert V.is_valid_bic("BBVAESMM")
    assert not V.is_valid_bic("BBVAZZMM")

    assert V.is_valid_us_ssn("123-45-6789")
    assert not V.is_valid_us_ssn("000-45-6789")
    assert not V.is_valid_us_ssn("666-45-6789")
    assert not V.is_valid_us_ssn("901-45-6789")
    assert not V.is_valid_us_ssn("123-00-6789")

    assert V.is_valid_luhn("4532 0151 1283 0366")
    assert not V.is_valid_luhn("4532 0151 1283 0367")
    # 13-digit EAN barcode (starts with 841, not a payment card prefix) must be rejected
    assert not V.is_valid_luhn("8412345678905")

    text = f"Placeholder [IBAN_1] ok, leaked {V.format_grouped(iban)} and NIF 12345678Z and SSN 123-45-6789."
    hits = V.scan_structured_ids(text)
    hit_types = [h.id_type for h in hits]
    assert hit_types == ["IBAN", "NIF", "SSN"]


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------

def test_parser_valid_roundtrip_and_errors():
    vault = {
        "[PERSON_1]": {
            "canonical": "Juan García López",
            "aliases": ["Juan García López", "el Sr. García"],
            "type": "PERSON",
            "gender": "M",
            "number": "SG",
        },
        "[NIF_1]": {
            "canonical": "12345678Z",
            "aliases": ["12345678Z"],
            "type": "NIF",
        },
    }
    anon = "Hola [PERSON_1] ([NIF_1]), como dijo [PERSON_1]."
    raw = format_proxy_output(anon, vault)
    parsed = parse_proxy_output(raw)

    assert parsed.is_valid
    assert parsed.is_bijection
    assert parsed.anonymized == anon
    assert parsed.placeholders_in_text == ["[PERSON_1]", "[NIF_1]"]
    assert extract_placeholders(anon) == ["[PERSON_1]", "[NIF_1]"]

    # PII-free empty vault is valid
    empty_raw = format_proxy_output("Factura #2026-100 por 500 €.", {})
    parsed_empty = parse_proxy_output(empty_raw)
    assert parsed_empty.is_valid and parsed_empty.vault == {}

    # Missing block
    assert not parse_proxy_output("<anonymized>Hi</anonymized>").is_valid
    # Extra commentary outside tags
    noisy = "Sure, here is the output:\n" + raw
    p_noisy = parse_proxy_output(noisy)
    assert not p_noisy.is_valid and any("outside XML" in e for e in p_noisy.errors)

    # Invalid JSON
    bad_json = "<anonymized>\n[PERSON_1]\n</anonymized>\n<vault>\n{broken\n</vault>"
    p_bad = parse_proxy_output(bad_json)
    assert p_bad.valid_xml and not p_bad.valid_json

    # Bijection violations
    missing_key = format_proxy_output("Hi [PERSON_1] and [PERSON_2].", {"[PERSON_1]": vault["[PERSON_1]"]})
    p_miss = parse_proxy_output(missing_key)
    assert not p_miss.is_bijection and p_miss.missing_in_vault == ["[PERSON_2]"]

    unused_key = format_proxy_output("Hi [PERSON_1].", vault)
    p_unused = parse_proxy_output(unused_key)
    assert not p_unused.is_bijection and p_unused.unused_in_text == ["[NIF_1]"]

    # Schema errors (type prefix mismatch & bad gender)
    schema_errs = validate_vault_schema({
        "[PERSON_1]": {"canonical": "Ana Ruiz", "type": "COMPANY", "gender": "X", "number": "DUAL"}
    })
    assert len(schema_errs) == 3


# ---------------------------------------------------------------------------
# deanonymizer
# ---------------------------------------------------------------------------

def test_deanonymizer_es_en_articles_aliases_and_unmapped():
    vault = {
        "[PERSON_1]": {
            "canonical": "Juan García López",
            "aliases": ["Juan García López", "el Sr. García"],
            "type": "PERSON",
            "gender": "M",
            "number": "SG",
        },
        "[PERSON_2]": {
            "canonical": "María de la Torre Pérez",
            "aliases": ["María de la Torre Pérez"],
            "type": "PERSON",
            "gender": "F",
            "number": "SG",
        },
        "[PERSON_3]": {
            "canonical": "Oliver Mercer",
            "aliases": ["Oliver Mercer", "Mr. Mercer"],
            "type": "PERSON",
            "gender": "M",
            "number": "SG",
        },
        "[COMPANY_1]": {
            "canonical": "El Corte del Norte S.L.",
            "aliases": ["El Corte del Norte S.L."],
            "type": "COMPANY",
        },
    }

    # Honorific + surname form (ES & EN) + full-name honorific "D."
    r1 = deanonymize(
        "Según el Sr. [PERSON_1] y D. [PERSON_1], habló con la Sra. [PERSON_2] y Mr. [PERSON_3].",
        vault,
    )
    assert r1.clean
    assert "el Sr. García" in r1.text
    assert "D. Juan García López" in r1.text
    assert "la Sra. de la Torre" in r1.text
    assert "Mr. Mercer" in r1.text

    # Bare article cleanup & Spanish contractions (while preserving proper-noun "El Corte...")
    r2 = deanonymize(
        "Hablamos con el [PERSON_1] sobre el contrato del [PERSON_1] para a el departamento de [COMPANY_1].",
        vault,
    )
    assert r2.clean
    assert "con Juan García López" in r2.text
    assert "de Juan García López" in r2.text
    assert "al departamento de El Corte del Norte S.L." in r2.text

    # English possessive preservation
    r3 = deanonymize("[PERSON_3]'s proposal was approved.", vault)
    assert r3.clean
    assert r3.text == "Oliver Mercer's proposal was approved."

    # Double article / double honorific dedup
    r4 = deanonymize("el el Sr. Sr. [PERSON_1] confirmó.", vault)
    assert r4.clean
    assert "el el" not in r4.text.lower()
    assert "Sr. Sr." not in r4.text

    # Unmapped & stray placeholder audit
    r5 = deanonymize("Contact [PERSON_1] and [PERSON_99] immediately.", vault)
    assert not r5.clean
    assert r5.unmapped_placeholders == ["[PERSON_99]"]
    assert r5.stray_placeholders == ["[PERSON_99]"]
    assert "Juan García López" in r5.text

    # Sentence-start capitalization when canonical starts lowercase
    v_lower = {"[PERSON_1]": {"canonical": "el Sr. García", "aliases": ["el Sr. García"], "type": "PERSON"}}
    r6 = deanonymize("[PERSON_1] firmó el acta. [PERSON_1] confirmó.", v_lower)
    assert r6.clean
    assert r6.text == "El Sr. García firmó el acta. El Sr. García confirmó."


def test_deanonymizer_preserves_casing_for_emails_urls_and_structured_ids():
    vault = {
        "[EMAIL_1]": {
            "canonical": "marcus.langley@example.com",
            "aliases": ["marcus.langley@example.com"],
            "type": "EMAIL",
        },
        "[EMAIL_2]": {
            "canonical": "khaddad@limpiezasdelsur.es",
            "aliases": ["khaddad@limpiezasdelsur.es"],
            "type": "EMAIL",
        },
        "[URL_1]": {
            "canonical": "https://portal.example.com/invoices/2026",
            "aliases": ["https://portal.example.com/invoices/2026"],
            "type": "URL",
        },
        "[IP_1]": {
            "canonical": "fe80::1a2b:3c4d",
            "aliases": ["fe80::1a2b:3c4d"],
            "type": "IP",
        },
        "[NIE_1]": {
            "canonical": "x1234567l",
            "aliases": ["x1234567l"],
            "type": "NIE",
        },
        "[PERSON_1]": {
            "canonical": "el Sr. García",
            "aliases": ["el Sr. García"],
            "type": "PERSON",
        },
        "[COMPANY_1]": {
            "canonical": "la cooperativa norte",
            "aliases": ["la cooperativa norte"],
            "type": "COMPANY",
        },
    }

    # Standalone restored emails at string start (the Stage 1 round-trip regression)
    r_em1 = deanonymize("[EMAIL_1]", vault)
    assert r_em1.clean
    assert r_em1.text == "marcus.langley@example.com"

    r_em2 = deanonymize("[EMAIL_2]", vault)
    assert r_em2.clean
    assert r_em2.text == "khaddad@limpiezasdelsur.es"

    # After sentence boundary and after newline
    r_sent = deanonymize("Confirmed. [EMAIL_1]\n[EMAIL_2]", vault)
    assert r_sent.clean
    assert r_sent.text == "Confirmed. marcus.langley@example.com\nkhaddad@limpiezasdelsur.es"

    # In-sentence restored email
    r_mid = deanonymize("Please reply to [EMAIL_1] or copy [EMAIL_2] today.", vault)
    assert r_mid.clean
    assert r_mid.text == "Please reply to marcus.langley@example.com or copy khaddad@limpiezasdelsur.es today."

    # URL, IP, and structured IDs stay exact-case at string/sentence start
    assert deanonymize("[URL_1]", vault).text == "https://portal.example.com/invoices/2026"
    assert deanonymize("Portal: done. [URL_1]", vault).text == "Portal: done. https://portal.example.com/invoices/2026"
    assert deanonymize("[IP_1]", vault).text == "fe80::1a2b:3c4d"
    assert deanonymize("[NIE_1]", vault).text == "x1234567l"

    # Even if vault entry omits "type", token prefix / email syntax still prevents capitalization
    v_no_type = {"[EMAIL_1]": {"canonical": "marcus.langley@example.com", "aliases": ["marcus.langley@example.com"]}}
    assert deanonymize("[EMAIL_1]", v_no_type).text == "marcus.langley@example.com"

    # Prose / person / company canonicals starting lowercase STILL capitalize at sentence start
    r_prose = deanonymize("[PERSON_1] avisó a [COMPANY_1]. [COMPANY_1] respondió.", vault)
    assert r_prose.clean
    assert r_prose.text == "El Sr. García avisó a la cooperativa norte. La cooperativa norte respondió."




def test_tax_id_normalization_masks_reuses_separates_and_restores():
    from eval.run import _spans_to_proxy_output
    from reward.scorer import score_proxy_output

    source = "NIF: 12345678Z · CIF: B12345674 · NIE: 12345678Z"
    expected = "NIF: [TAX_ID_1] · CIF: [TAX_ID_2] · NIE: [TAX_ID_1]"
    vault = {
        "[NIF_1]": {"type": "NIF", "canonical": "12345678Z"},
        "[CIF_1]": {"type": "CIF", "canonical": "B12345674"},
        "[NIE_1]": {"type": "NIE", "canonical": "12345678Z"},
    }
    legacy = format_proxy_output("NIF: [NIF_1] · CIF: [CIF_1] · NIE: [NIE_1]", vault)
    mentions = [
        {"start": 5, "end": 14, "text": "12345678Z", "type": "NIF", "entity_id": "id-a"},
        {"start": 22, "end": 31, "text": "B12345674", "type": "CIF", "entity_id": "id-b"},
        {"start": 39, "end": 48, "text": "12345678Z", "type": "NIE", "entity_id": "id-a"},
    ]
    spans = [(m["start"], m["end"], m["type"]) for m in mentions]
    for output in (normalize_tax_id_output(legacy), _spans_to_proxy_output(source, spans)):
        parsed = parse_proxy_output(output)
        assert parsed.is_valid
        assert parsed.anonymized == expected
        assert set(parsed.vault) == {"[TAX_ID_1]", "[TAX_ID_2]"}
        assert all(entry["canonical"] not in parsed.anonymized for entry in parsed.vault.values())
        assert deanonymize(parsed.anonymized, parsed.vault).text.encode() == source.encode()
        assert score_proxy_output(source, output, mentions).clean_proxy

    parsed_legacy = parse_proxy_output(legacy)
    assert parsed_legacy.is_valid
    assert deanonymize(parsed_legacy.anonymized, parsed_legacy.vault).text == source


@pytest.mark.parametrize(("key", "label"), [
    ("[TAX_ID_1]", "NIF"), ("[TAX_ID_1]", "nie"), ("[TAX_ID_1]", "CIF"), ("[NIF_1]", "TAX_ID"), ("[NIF_1]", "CIF"),
    ("[TAX_ID_1]", "DNI"), ("[NIF_1]", "dni"),
])
def test_tax_id_normalization_repairs_a_tax_subtype_label(key, label):
    source = "Proveedor con NIF 12345678Z."
    output = format_proxy_output(f"Proveedor con NIF {key}.", {key: {"type": label, "canonical": "12345678Z"}})
    assert not parse_proxy_output(output).is_valid

    for repaired in (normalize_tax_id_output(output), prepare_proxy_output(source, output)):
        parsed = parse_proxy_output(repaired)
        assert parsed.is_valid
        assert parsed.anonymized == "Proveedor con NIF [TAX_ID_1]."
        assert parsed.vault == {"[TAX_ID_1]": {"type": "TAX_ID", "canonical": "12345678Z"}}
        assert deanonymize(parsed.anonymized, parsed.vault).text == source


def test_tax_id_normalization_merges_relabeled_entries_by_value():
    output = format_proxy_output("NIF [TAX_ID_1], NIE [TAX_ID_2], CIF [CIF_1]", {
        "[TAX_ID_1]": {"type": "NIF", "canonical": "12345678Z"},
        "[TAX_ID_2]": {"type": "NIE", "canonical": "12345678Z"},
        "[CIF_1]": {"type": "CIF", "canonical": "B12345674"},
    })
    parsed = parse_proxy_output(normalize_tax_id_output(output))
    assert parsed.is_valid
    assert parsed.anonymized == "NIF [TAX_ID_1], NIE [TAX_ID_1], CIF [TAX_ID_2]"
    assert {key: entry["canonical"] for key, entry in parsed.vault.items()} == {
        "[TAX_ID_1]": "12345678Z", "[TAX_ID_2]": "B12345674",
    }


@pytest.mark.parametrize("output", [
    # A non-tax type on a tax key is a real labeling error.
    format_proxy_output("NIF [TAX_ID_1]", {"[TAX_ID_1]": {"type": "PHONE", "canonical": "12345678Z"}}),
    # A tax label repair does not hide an unrelated schema error.
    format_proxy_output("[PERSON_1], NIF [TAX_ID_1]", {
        "[PERSON_1]": {"type": "COMPANY", "canonical": "Ana Ruiz"},
        "[TAX_ID_1]": {"type": "NIF", "canonical": "12345678Z"},
    }),
    format_proxy_output("NIF [TAX_ID_1]", {"[TAX_ID_1]": {"type": "NIF", "canonical": ""}}),
    # Nor a bijection, placeholder or parse error.
    format_proxy_output("NIF [TAX_ID_1], [TAX_ID_2]", {"[TAX_ID_1]": {"type": "NIF", "canonical": "12345678Z"}}),
    format_proxy_output("NIF [TAX_ID_1] [NIF_6573144]", {"[TAX_ID_1]": {"type": "NIF", "canonical": "12345678Z"}}),
    format_proxy_output("NIF [TAX_ID_1]", {"[TAX_ID_1]": {"type": "NIF", "canonical": "12345678Z"}})
    + "\nTrailing commentary",
])
def test_tax_id_normalization_returns_other_errors_unchanged(output):
    assert not parse_proxy_output(output).is_valid
    assert normalize_tax_id_output(output) == output


def test_tax_id_leak_still_triggers_hard_gate():
    from reward.scorer import score_proxy_output

    source = "NIF: 12345678Z"
    mention = {"start": 5, "end": 14, "text": "12345678Z", "type": "TAX_ID", "entity_id": "id-a"}
    output = format_proxy_output("NIF: [TAX_ID_1] (12345678)", {
        "[TAX_ID_1]": {"type": "TAX_ID", "canonical": "12345678Z"},
    })
    score = score_proxy_output(source, output, [mention])
    assert score.hard_gate_triggered
    assert "leaked_critical_identifier" in score.hard_gate_reasons


def test_person_vault_recovers_source_title_without_invented_given_name():
    from proxy.grounding import prepare_proxy_output

    source = "To: Jane Smith\n> Hi Mr. Smith,\nCan you send the invoice?"
    masked = "To: [PERSON_1]\n> Hi [PERSON_2],\nCan you send the invoice?"
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Jane Smith", "aliases": ["Jane Smith"]},
        "[PERSON_2]": {"type": "PERSON", "canonical": "John Smith", "aliases": ["Mr. Smith", "John Smith"]},
    }
    prepared = prepare_proxy_output(source, format_proxy_output(masked, vault))
    parsed = parse_proxy_output(prepared)
    assert parsed.is_valid
    assert parsed.anonymized == masked
    assert parsed.vault["[PERSON_2]"]["canonical"] == "Mr. Smith"
    assert "John" not in parsed.raw_vault
    assert deanonymize("Ask [PERSON_1] and [PERSON_2].", parsed.vault).text == "Ask Jane Smith and Mr. Smith."
    assert prepare_proxy_output(source, prepared) == prepared


def test_person_vault_leaves_unverified_and_swapped_people_masked():
    from proxy.grounding import prepare_proxy_output

    source = "From: Jane Smith. To: Alex Smith."
    masked = "From: [PERSON_1]. To: [PERSON_2]."
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Alex Smith"},
        "[PERSON_2]": {"type": "PERSON", "canonical": "Jane Smith"},
    }
    swapped = parse_proxy_output(prepare_proxy_output(source, format_proxy_output(masked, vault)))
    assert swapped.missing_in_vault == ["[PERSON_1]", "[PERSON_2]"]
    assert deanonymize(swapped.anonymized, swapped.vault).text == masked

    vault["[PERSON_1]"]["canonical"] = "Jane Smith"
    vault["[PERSON_2]"]["canonical"] = "John Smith"
    unverified = parse_proxy_output(prepare_proxy_output(source, format_proxy_output(masked, vault)))
    assert unverified.missing_in_vault == ["[PERSON_2]"]
    assert deanonymize("Tell [PERSON_2].", unverified.vault).unmapped_placeholders == ["[PERSON_2]"]


def test_person_vault_uses_verified_alias_at_the_placeholder():
    from proxy.grounding import prepare_proxy_output

    source = "Signer: Pérez, Juan."
    masked = "Signer: [PERSON_1]."
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Juan Pérez", "aliases": ["Pérez, Juan"]},
    }
    parsed = parse_proxy_output(prepare_proxy_output(source, format_proxy_output(masked, vault)))
    assert parsed.is_valid
    assert parsed.vault["[PERSON_1]"]["canonical"] == "Pérez, Juan"
    assert deanonymize(parsed.anonymized, parsed.vault).text == source


def test_crlf_document_is_shown_with_lf_and_restored_with_crlf():
    source = ("Para: Marta Quiroga Lago\r\nDirección: Calle Mayor 5\r\n28013 Madrid\r\n\r\n"
              "Adjunto la factura F-118.\r\nUn saludo\r\n")
    user = build_messages(source)[1]["content"]
    assert "\r" not in user and user == source.replace("\r\n", "\n")
    lf_output = format_proxy_output(
        "Para: [PERSON_1]\nDirección: [ADDRESS_1]\n\nAdjunto la factura F-118.\nUn saludo\n",
        {"[PERSON_1]": {"type": "PERSON", "canonical": "Marta Quiroga Lago"},
         "[ADDRESS_1]": {"type": "ADDRESS", "canonical": "Calle Mayor 5\n28013 Madrid"}},
    )
    prepared = prepare_proxy_output(source, lf_output)
    parsed = parse_proxy_output(prepared)
    assert parsed.anonymized.count("\r\n") == 5 and parsed.anonymized.count("\n") == 5
    assert parsed.vault["[ADDRESS_1]"]["canonical"] == "Calle Mayor 5\r\n28013 Madrid"
    assert deanonymize(parsed.anonymized, parsed.vault).text == source
    assert prepare_proxy_output(source, prepared) == prepared

    mixed = "Para: Marta Quiroga Lago\r\nAdjunto la factura.\nUn saludo"
    assert build_messages(mixed)[1]["content"] == mixed
    mixed_output = format_proxy_output("Para: [PERSON_1]\r\nAdjunto la factura.\nUn saludo", {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Marta Quiroga Lago"}})
    assert prepare_proxy_output(mixed, mixed_output) == mixed_output


def test_bare_surname_canonical_restores_the_titled_span_it_replaced():
    source = "A la atención de la Sra. Cifuentes:\nEl envío llegó con el precinto roto."
    masked = "A la atención de [PERSON_1]:\nEl envío llegó con el precinto roto."
    output = format_proxy_output(masked, {"[PERSON_1]": {"type": "PERSON", "canonical": "Cifuentes"}})
    parsed = parse_proxy_output(prepare_proxy_output(source, output))
    assert parsed.vault["[PERSON_1]"] == {"type": "PERSON", "canonical": "la Sra. Cifuentes",
                                          "aliases": ["la Sra. Cifuentes"]}
    assert deanonymize(parsed.anonymized, parsed.vault).text == source

    full = source + "\nAtentamente,\nRosa Cifuentes Lago"
    full_output = format_proxy_output(masked + "\nAtentamente,\n[PERSON_1]", {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Cifuentes"}})
    two_spans = parse_proxy_output(prepare_proxy_output(full, full_output))
    assert two_spans.vault["[PERSON_1]"] == {"type": "PERSON", "canonical": "Cifuentes"}


def test_vault_value_missing_from_the_source_is_never_restored():
    source = "Contacto: your.name@example.org\nIBAN de cobro: ES91 2100 0418 4502 0005 1332\nGracias."
    masked = "Contacto: [EMAIL_1]\nIBAN de cobro: [IBAN_1]\nGracias."
    invented = format_proxy_output(masked, {
        "[EMAIL_1]": {"type": "EMAIL", "canonical": "jose.garcia@example.org", "aliases": ["your.name@example.org"]},
        "[IBAN_1]": {"type": "IBAN", "canonical": "ES12 3456 7890 1234 5678 9012", "aliases": ["ES12 3456"]},
    })
    parsed = parse_proxy_output(prepare_proxy_output(source, invented))
    assert parsed.vault == {"[EMAIL_1]": {"type": "EMAIL", "canonical": "your.name@example.org",
                                          "aliases": ["your.name@example.org"]}}
    restored = deanonymize(parsed.anonymized, parsed.vault)
    assert "jose.garcia" not in restored.text and "[IBAN_1]" in restored.unmapped_placeholders

    # A placeholder with no vault entry breaks the mapping; the invented value is still not restored.
    broken = format_proxy_output("Firstname [PERSON_1]\n" + masked, {
        "[EMAIL_1]": {"type": "EMAIL", "canonical": "jose.garcia@example.org"}})
    parsed = parse_proxy_output(prepare_proxy_output("Firstname LASTNAME\n" + source, broken))
    assert parsed.missing_in_vault == ["[PERSON_1]", "[EMAIL_1]", "[IBAN_1]"] and parsed.vault == {}


def test_vault_value_found_up_to_case_spacing_and_id_separators_is_kept():
    source = "Pagar a Laboratorios Sil en ES91-2100-0418-4502-0005-1332.\\nDirección:\\nCalle Mayor 3,\\n28013 Madrid"
    masked = "Pagar a [COMPANY_1] en [IBAN_1].\\nDirección:\\n[ADDRESS_1]"
    vault = {
        "[COMPANY_1]": {"type": "COMPANY", "canonical": "Laboratorios Sil S.A.", "aliases": ["LABORATORIOS SIL"]},
        "[IBAN_1]": {"type": "IBAN", "canonical": "ES9121000418450200051332"},
        "[ADDRESS_1]": {"type": "ADDRESS", "canonical": "Calle Mayor 3, 28013 Madrid"},
    }
    parsed = parse_proxy_output(prepare_proxy_output(source, format_proxy_output(masked, vault)))
    assert parsed.vault["[COMPANY_1]"] == {"type": "COMPANY", "canonical": "LABORATORIOS SIL",
                                           "aliases": ["LABORATORIOS SIL"]}
    assert parsed.vault["[IBAN_1]"] == vault["[IBAN_1]"]
    assert parsed.vault["[ADDRESS_1]"] == vault["[ADDRESS_1]"]
