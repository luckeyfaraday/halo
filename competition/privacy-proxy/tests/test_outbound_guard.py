"""Outbound guard: identifiers left in clear are masked restorably, content loss and broken output are blocked."""
from __future__ import annotations

from proxy.deanonymizer import deanonymize
from proxy.outbound_guard import guard_outbound
from proxy.parser import format_proxy_output, parse_proxy_output

BODY = (
    "Le escribo por la factura F-2026-118 del pedido de cajas de cartón. El importe correcto es "
    "1.240,50 EUR y el plazo de pago vence el día 15 de enero. Si necesita la copia firmada, avíseme."
)
SOURCE = (
    f"Buenos días,\n\n{BODY}\n\nUn saludo,\nMarta Quiroga Lago\nmarta.quiroga@curtidosquiroga.es\n"
    "Tel. +34 612 345 678\nNIF 12345678Z\nIBAN ES91 2100 0418 4502 0005 1332"
)
PERSON = {"[PERSON_1]": {"type": "PERSON", "canonical": "Marta Quiroga Lago"}}
IBAN = {"[IBAN_1]": {"type": "IBAN", "canonical": "ES91 2100 0418 4502 0005 1332"}}


def _restored(decision):
    parsed = parse_proxy_output(decision.output)
    return parsed.anonymized, deanonymize(parsed.anonymized, parsed.vault).text


def test_identifiers_left_in_clear_get_new_vault_entries_and_restore_exactly():
    anonymized = SOURCE.replace("Marta Quiroga Lago", "[PERSON_1]")
    decision = guard_outbound(SOURCE, format_proxy_output(anonymized, PERSON))
    assert not decision.blocked
    assert decision.masked == ("EMAIL:marta.quiroga@curtidosquiroga.es", "PHONE:+34 612 345 678",
                               "TAX_ID:12345678Z", "IBAN:ES91 2100 0418 4502 0005 1332")
    masked_text, restored = _restored(decision)
    assert masked_text.endswith("[PERSON_1]\n[EMAIL_1]\nTel. [PHONE_1]\nNIF [TAX_ID_1]\nIBAN [IBAN_1]")
    assert restored == SOURCE


def test_a_value_already_in_the_vault_reuses_its_placeholder():
    anonymized = SOURCE.replace("Marta Quiroga Lago", "[PERSON_1]").replace("12345678Z", "[TAX_ID_3]")
    anonymized = anonymized.replace("marta.quiroga@curtidosquiroga.es", "[EMAIL_1]").replace("+34 612 345 678", "[PHONE_1]")
    vault = {**PERSON, **IBAN, "[TAX_ID_3]": {"type": "TAX_ID", "canonical": "12345678Z"},
             "[EMAIL_1]": {"type": "EMAIL", "canonical": "marta.quiroga@curtidosquiroga.es"},
             "[PHONE_1]": {"type": "PHONE", "canonical": "+34 612 345 678"}}
    decision = guard_outbound(SOURCE, format_proxy_output(anonymized, vault))
    assert decision.masked == ("IBAN:ES91 2100 0418 4502 0005 1332",)
    assert parse_proxy_output(decision.output).vault.keys() == vault.keys()
    assert _restored(decision)[1] == SOURCE


def test_a_new_placeholder_skips_indices_already_used():
    anonymized = SOURCE.replace("Marta Quiroga Lago", "[PERSON_1]").replace("12345678Z", "[TAX_ID_1]")
    vault = {**PERSON, "[TAX_ID_1]": {"type": "TAX_ID", "canonical": "12345678Z"},
             "[EMAIL_4]": {"type": "EMAIL", "canonical": "otra@curtidosquiroga.es"}}
    source = SOURCE + "\nNIF cónyuge 87654321X"
    decision = guard_outbound(source, format_proxy_output(anonymized + "\nNIF cónyuge 87654321X", vault))
    masked_text, restored = _restored(decision)
    assert "[EMAIL_5]" in masked_text and "NIF cónyuge [TAX_ID_2]" in masked_text
    assert restored == source


def test_a_masked_text_that_dropped_the_body_is_blocked_even_after_masking():
    anonymized = "Buenos días,\n\nUn saludo,\n[PERSON_1]\nmarta.quiroga@curtidosquiroga.es"
    decision = guard_outbound(SOURCE, format_proxy_output(anonymized, PERSON))
    assert decision.blocked and decision.reasons == ("content_lost",)
    assert decision.masked == ("EMAIL:marta.quiroga@curtidosquiroga.es",)
    assert decision.content_retention < 0.5


def test_a_rewritten_body_is_blocked_but_a_faithful_one_passes():
    anonymized = SOURCE.replace("Marta Quiroga Lago", "[PERSON_1]")
    translated = anonymized.replace(BODY, "I am writing about invoice F-2026-118. The amount is 1,240.50 EUR.")
    assert guard_outbound(SOURCE, format_proxy_output(translated, PERSON)).reasons == ("content_lost",)
    faithful = guard_outbound(SOURCE, format_proxy_output(anonymized.replace("avíseme", "avíseme por favor"), PERSON))
    assert not faithful.blocked and faithful.content_retention == 1.0


def test_a_short_document_is_not_blocked_on_retention():
    source = "Llame a Marta Quiroga Lago mañana."
    decision = guard_outbound(source, format_proxy_output("[PERSON_1]", PERSON))
    assert not decision.blocked and decision.content_retention == 0.0


def test_unparseable_output_is_blocked():
    decision = guard_outbound(SOURCE, "<anonymized>Buenos días, [PERSON_1]</anonymized>\n<vault>{not json</vault>")
    assert decision.blocked and decision.reasons == ("unparseable_output",)


def test_a_clean_pii_free_template_with_a_documentation_email_passes_unchanged():
    source = ("Plantilla de alta. Rellene los campos: Apellidos, Nombre; Correo: correo@example.org; "
              "Usuario: your.name@mail.example.com. Revise el formulario antes de enviarlo al departamento "
              "de personal y conserve una copia para su archivo.")
    output = format_proxy_output(source, {})
    decision = guard_outbound(source, output)
    assert decision == decision.__class__(output, False, (), (), 1.0)
    real = guard_outbound(source, format_proxy_output(source.replace("example.org", "curtidos.es"), {}))
    assert real.masked == ("EMAIL:correo@curtidos.es",)


INVERTED = ("Devolución de portátiles — Curtidos del Najerilla\n"
            "• Echevarría Cifuentes, Consuelo (DNI 58311556R): pendiente\n"
            "• Urquijo Toledano, Amparo (NIE Y5095810J): entregado\n"
            "Recuerde a la Sra. Echevarría que el plazo vence el viernes y que la entrega se firma en recepción.\n"
            "Fdo.: Urquijo Toledano, Amparo")
INVERTED_VAULT = {
    "[COMPANY_1]": {"type": "COMPANY", "canonical": "Curtidos del Najerilla"},
    "[PERSON_1]": {"type": "PERSON", "canonical": "Echevarría Cifuentes, Consuelo",
                   "aliases": ["Echevarría Cifuentes, Consuelo", "la Sra. Echevarría"]},
    "[PERSON_2]": {"type": "PERSON", "canonical": "Urquijo Toledano, Amparo"},
    "[TAX_ID_1]": {"type": "TAX_ID", "canonical": "58311556R"},
    "[TAX_ID_2]": {"type": "TAX_ID", "canonical": "Y5095810J"},
}


def _masked_inverted():
    return (INVERTED.replace("Curtidos del Najerilla", "[COMPANY_1]").replace("Echevarría Cifuentes, Consuelo", "[PERSON_1]")
            .replace("la Sra. Echevarría", "[PERSON_1]").replace("Urquijo Toledano, Amparo", "[PERSON_2]")
            .replace("58311556R", "[TAX_ID_1]").replace("Y5095810J", "[TAX_ID_2]"))


def test_given_names_left_beside_their_placeholder_are_masked():
    clean = _masked_inverted()
    assert guard_outbound(INVERTED, format_proxy_output(clean, INVERTED_VAULT)).masked == ()
    leaky = clean.replace("• [PERSON_1] (", "• [PERSON_1], Consuelo (").replace("Fdo.: [PERSON_2]", "Fdo.: [PERSON_2], Amparo")
    decision = guard_outbound(INVERTED, format_proxy_output(leaky, INVERTED_VAULT))
    assert not decision.blocked and decision.masked == ("PERSON:Consuelo", "PERSON:Amparo")
    masked_text, restored = _restored(decision)
    assert "Consuelo" not in masked_text and "Amparo" not in masked_text
    assert restored == deanonymize(leaky, INVERTED_VAULT).text


def test_a_company_word_left_in_clear_is_masked():
    leaky = _masked_inverted().replace("[COMPANY_1]", "[COMPANY_1] (Najerilla)")
    decision = guard_outbound(INVERTED, format_proxy_output(leaky, INVERTED_VAULT))
    assert decision.masked == ("COMPANY:Najerilla",) and "Najerilla" not in _restored(decision)[0]


def test_a_surname_that_is_also_a_common_word_is_masked_only_where_it_names_someone():
    source = ("El Sr. Blanco revisó el informe de la obra. Firmó el documento en blanco y dejó la casilla sin marcar "
              "porque el muro sigue en blanco; el lobo de la mascota es gris y la pintura rosa está pendiente.\n"
              "Atentamente,\nPedro Blanco Lobo")
    vault = {"[PERSON_1]": {"type": "PERSON", "canonical": "Pedro Blanco Lobo",
                            "aliases": ["Pedro Blanco Lobo", "El Sr. Blanco"]}}
    clean = source.replace("Pedro Blanco Lobo", "[PERSON_1]").replace("El Sr. Blanco", "[PERSON_1]")
    assert guard_outbound(source, format_proxy_output(clean, vault)).masked == ()
    leaky = clean.replace("[PERSON_1] revisó", "El Sr. Blanco revisó")
    decision = guard_outbound(source, format_proxy_output(leaky, vault))
    masked_text, restored = _restored(decision)
    assert decision.masked == ("PERSON:Blanco",) and masked_text.startswith("El Sr. [PERSON_2] revisó")
    assert masked_text.count("en blanco") == 2 and "el lobo" in masked_text and restored == source


def test_role_words_in_a_person_alias_are_not_masked():
    source = ("Destinatario: Logística Reyes S.A., a la atención de su administrador Francisca Torres Román, "
              "que firmará el acta de recepción. Rogamos a la Sra. Torres que confirme la fecha.")
    vault = {"[COMPANY_1]": {"type": "COMPANY", "canonical": "Logística Reyes S.A."},
             "[PERSON_1]": {"type": "PERSON", "canonical": "Francisca Torres Román",
                            "aliases": ["Francisca Torres Román", "su administrador", "la Sra. Torres"]}}
    masked = (source.replace("Logística Reyes S.A.", "[COMPANY_1]").replace("Francisca Torres Román", "[PERSON_1]")
              .replace("la Sra. Torres", "[PERSON_1]"))
    assert guard_outbound(source, format_proxy_output(masked, vault)).masked == ()


def test_a_name_written_after_a_literal_escape_is_still_checked():
    source = r"Para: la Sra. Quiroga.\n\nAdjunto la factura F-118 del pedido de cajas y el albarán firmado por el transportista en el muelle de carga.\nUn saludo,\nMarta Quiroga Lago"
    vault = {"[PERSON_1]": {"type": "PERSON", "canonical": "Marta Quiroga Lago",
                            "aliases": ["la Sra. Quiroga", "Marta Quiroga Lago"]}}
    clean = source.replace("la Sra. Quiroga", "[PERSON_1]").replace("Marta Quiroga Lago", "[PERSON_1]")
    decision = guard_outbound(source, format_proxy_output(clean, vault))
    assert not decision.blocked and decision.masked == () and decision.content_retention == 1.0
    leaky = clean.replace(r"\nUn saludo,\n[PERSON_1]", r"\nUn saludo,\nMarta [PERSON_1]")
    assert guard_outbound(source, format_proxy_output(leaky, vault)).masked == ("PERSON:Marta",)


def test_template_filler_phones_stay_and_real_phones_are_masked():
    source = ("Plantilla de contacto: escriba su teléfono como 600 000 000 o +34 666 666 666; no use 123 456 789. "
              "Para dudas, llame al +34 612 345 678 en horario de oficina o escriba al departamento de personal.")
    decision = guard_outbound(source, format_proxy_output(source, {}))
    assert decision.masked == ("PHONE:+34 612 345 678",)


def test_dob_rules_mask_labelled_contextual_and_written_out_es_and_en():
    source = (
        "Ficha de empleado. Fecha cierre: 14-08-2025.\n"
        "DOB 1981-05-02. Born on March 15, 1993.\n"
        "Fecha nacimiento: 10-11-1997. Nací el 12 de abril del 82.\n"
        "Nacido el día tres de marzo de mil novecientos cuarenta y nueve.\n"
        "La niña tiene 5 (19/06/2020) y el documento fue emitido el 23-11-2026."
    )
    decision = guard_outbound(source, format_proxy_output(source, {}))
    assert not decision.blocked
    masked_text, restored = _restored(decision)
    assert restored == source
    assert "14-08-2025" in masked_text and "23-11-2026" in masked_text
    for dob in (
        "1981-05-02",
        "March 15, 1993",
        "10-11-1997",
        "12 de abril del 82",
        "tres de marzo de mil novecientos cuarenta y nueve",
        "19/06/2020",
    ):
        assert dob not in masked_text
        assert f"DOB:{dob}" in decision.masked


def test_spelled_out_digit_sequences_are_masked_without_touching_amounts():
    source = (
        "El importe acordado es de dos mil quinientos euros en tres plazos.\n"
        "Mi DNI es el cero seis uno ocho nueve seis siete cinco y mi teléfono "
        "el seis cinco cuatro treinta y dos diez noventa y ocho, código postal dos cuatro cero uno cero."
    )
    decision = guard_outbound(source, format_proxy_output(source, {}))
    assert not decision.blocked
    masked_text, restored = _restored(decision)
    assert restored == source
    assert "dos mil quinientos euros" in masked_text
    assert "cero seis uno ocho nueve seis siete cinco" not in masked_text
    assert "seis cinco cuatro treinta y dos diez noventa y ocho" not in masked_text
    assert "dos cuatro cero uno cero" not in masked_text


def test_unlabelled_id_patterns_mask_real_ids_and_keep_internal_refs():
    source = (
        "Expediente: REF-57453 | Factura F-2025/3811 | Expediente SUB-2025-9093.\n"
        "Resumen de fechas clave de esta adenda.\n"
        "Jdo. 1ª Inst. nº 4, ETJ 612/2024, NIG: 2807942120240013579, expte 46-112-334.556-8.\n"
        "Abogada col. nº 5.432; inscrita al tomo 2.468, libro 512, folio 84, finca nº 3.741.\n"
        "CCC: 0111 46 3829145 21; préstamo nº 0049-6120-38-0047812; bastidor WVWZZZ3CZWE124891.\n"
        "Perfil @inversiones_kevin.oficial y la contraseña es Clave2024!."
    )
    decision = guard_outbound(source, format_proxy_output(source, {}))
    assert not decision.blocked
    masked_text, restored = _restored(decision)
    assert restored == source
    assert "REF-57453" in masked_text and "F-2025/3811" in masked_text and "SUB-2025-9093" in masked_text
    assert "fechas clave" in masked_text
    for secret in (
        "612/2024",
        "2807942120240013579",
        "46-112-334.556-8",
        "5.432",
        "tomo 2.468, libro 512, folio 84, finca nº 3.741",
        "0111 46 3829145 21",
        "0049-6120-38-0047812",
        "WVWZZZ3CZWE124891",
        "@inversiones_kevin.oficial",
        "Clave2024!",
    ):
        assert secret not in masked_text


def test_mercedes_car_is_not_overmasked_while_leaked_person_mercedes_is():
    source = (
        "VENDE: Mercedes Navarro Paredes.\n"
        "COCHE: Mercedes-Benz Clase A 180 CDI.\n"
        "Transferencia en la cuenta de Mercedes.\n"
        "Mercedes dice que el Mercedes tiene un golpe en la puerta trasera y pide revisar el contrato."
    )
    vault = {
        "[PERSON_1]": {
            "type": "PERSON",
            "canonical": "Mercedes Navarro Paredes",
            "aliases": ["Mercedes Navarro Paredes", "Mercedes"],
        }
    }
    clean = (
        "VENDE: [PERSON_1].\n"
        "COCHE: Mercedes-Benz Clase A 180 CDI.\n"
        "Transferencia en la cuenta de [PERSON_1].\n"
        "[PERSON_1] dice que el Mercedes tiene un golpe en la puerta trasera y pide revisar el contrato."
    )
    ok = guard_outbound(source, format_proxy_output(clean, vault))
    assert not ok.blocked and ok.masked == ()
    assert "Mercedes-Benz" in parse_proxy_output(ok.output).anonymized
    assert "el Mercedes" in parse_proxy_output(ok.output).anonymized

    leaky = clean.replace("cuenta de [PERSON_1]", "cuenta de Mercedes")
    caught = guard_outbound(source, format_proxy_output(leaky, vault))
    assert not caught.blocked and caught.masked == ("PERSON:Mercedes",)
    sent = parse_proxy_output(caught.output).anonymized
    assert "cuenta de [PERSON_1]" in sent and "[PERSON_2]" not in sent
    assert "Mercedes-Benz" in sent and "el Mercedes" in sent
