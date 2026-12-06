"""Unit tests for Spanish/English nickname linking, context rules, ambiguity handling, and restoration."""
from __future__ import annotations

import pytest

from proxy.deanonymizer import deanonymize
from proxy.names import (
    GIVEN_TO_NICKNAMES,
    NICKNAME_TO_GIVEN,
    extract_given_names,
    is_productive_diminutive,
    person_nicknames,
)
from proxy.outbound_guard import guard_outbound
from proxy.parser import format_proxy_output, parse_proxy_output


@pytest.mark.parametrize(
    ("canonical", "expected_nick"),
    [
        ("José García López", "pepe"),
        ("Francisco Ruiz Pérez", "paco"),
        ("Francisco Ruiz Pérez", "curro"),
        ("Francisco Ruiz Pérez", "fran"),
        ("Antonio Morales Díaz", "tonin"),
        ("Antonio Morales Díaz", "tono"),
        ("Dolores Sánchez Gómez", "loli"),
        ("Dolores Sánchez Gómez", "lola"),
        ("Concepción Navarro Gil", "concha"),
        ("Concepción Navarro Gil", "conchi"),
        ("Manuel Ortega Vargas", "manolo"),
        ("Ignacio Romero Castro", "nacho"),
        ("José María Serrano León", "chema"),
        ("Rosario Delgado Ramos", "charo"),
        ("María Teresa Molina Cruz", "maite"),
        ("Leonardo Vega Pardo", "leo"),
        ("William Carter", "bill"),
        ("Robert Smith", "bob"),
        ("Katherine Jones", "kate"),
        ("Michael Brown", "mike"),
    ],
)
def test_nickname_dictionary_covers_spanish_and_english(canonical: str, expected_nick: str):
    nicks = person_nicknames(canonical)
    assert expected_nick in nicks
    assert expected_nick in NICKNAME_TO_GIVEN
    assert GIVEN_TO_NICKNAMES


def test_extract_given_names_handles_compound_honorific_and_inverted():
    assert extract_given_names("José María García López") == ("jose maria", "jose")
    assert extract_given_names("María Teresa Molina Cruz") == ("maria teresa", "maria", "teresa")
    assert extract_given_names("María del Carmen López") == ("maria del carmen", "maria", "carmen")
    assert extract_given_names("Sr. D. Antonio Morales Díaz") == ("antonio",)
    assert extract_given_names("Echevarría Cifuentes, Consuelo") == ("consuelo",)


def test_productive_diminutives():
    assert is_productive_diminutive("leirita", "leire")
    assert is_productive_diminutive("xuanin", "xuan")
    assert is_productive_diminutive("roquet", "roc")
    assert is_productive_diminutive("martinita", "martina")
    assert not is_productive_diminutive("leo", "leo")


def test_nicknames_and_first_names_link_to_existing_vault_placeholder():
    source = (
        "El contrato fue firmado por Antonio Morales Díaz y Dolores Sánchez Gómez. "
        "Toñín entregó las llaves el lunes y Loli revisó la factura. "
        "También avisaron a Antonio y a Dolores para la junta del viernes."
    )
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Antonio Morales Díaz", "aliases": ["Antonio Morales Díaz"]},
        "[PERSON_2]": {"type": "PERSON", "canonical": "Dolores Sánchez Gómez", "aliases": ["Dolores Sánchez Gómez"]},
    }
    leaky = (
        "El contrato fue firmado por [PERSON_1] y [PERSON_2]. "
        "Toñín entregó las llaves el lunes y Loli revisó la factura. "
        "También avisaron a Antonio y a Dolores para la junta del viernes."
    )
    decision = guard_outbound(source, format_proxy_output(leaky, vault))
    assert not decision.blocked
    assert decision.masked == ("PERSON:Toñín", "PERSON:Loli", "PERSON:Antonio", "PERSON:Dolores")

    parsed = parse_proxy_output(decision.output)
    assert "[PERSON_3]" not in parsed.vault
    assert parsed.anonymized == (
        "El contrato fue firmado por [PERSON_1] y [PERSON_2]. "
        "[PERSON_1] entregó las llaves el lunes y [PERSON_2] revisó la factura. "
        "También avisaron a [PERSON_1] y a [PERSON_2] para la junta del viernes."
    )
    assert "Toñín" in parsed.vault["[PERSON_1]"]["aliases"]
    assert "Loli" in parsed.vault["[PERSON_2]"]["aliases"]

    # Frontier reply using the linked placeholder restores cleanly to the full person.
    reply = deanonymize("[PERSON_1] debe firmar antes que el Sr. [PERSON_1] viaje con [PERSON_2].", parsed.vault)
    assert reply.clean
    assert "Antonio Morales Díaz" in reply.text
    assert "Dolores Sánchez Gómez" in reply.text
    assert "Sr. Morales" in reply.text


def test_compound_given_name_nicknames_link_correctly():
    source = (
        "Reunión con José María Serrano León y María Teresa Molina Cruz. "
        "Chema trajo el borrador y Maite propuso dos cambios."
    )
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "José María Serrano León"},
        "[PERSON_2]": {"type": "PERSON", "canonical": "María Teresa Molina Cruz"},
    }
    leaky = (
        "Reunión con [PERSON_1] y [PERSON_2]. "
        "Chema trajo el borrador y Maite propuso dos cambios."
    )
    decision = guard_outbound(source, format_proxy_output(leaky, vault))
    assert not decision.blocked
    assert decision.masked == ("PERSON:Chema", "PERSON:Maite")
    parsed = parse_proxy_output(decision.output)
    assert "[PERSON_1] trajo el borrador y [PERSON_2] propuso dos cambios." in parsed.anonymized


def test_explicit_nickname_introduction_links_out_of_dictionary_nickname():
    source = (
        "La niña es Elna, a quien todos llamamos Nani. "
        "Nani empieza el colegio en septiembre."
    )
    vault = {"[PERSON_1]": {"type": "PERSON", "canonical": "Elna"}}
    leaky = (
        "La niña es [PERSON_1], a quien todos llamamos Nani. "
        "Nani empieza el colegio en septiembre."
    )
    decision = guard_outbound(source, format_proxy_output(leaky, vault))
    assert not decision.blocked
    assert decision.masked == ("PERSON:Nani", "PERSON:Nani")
    parsed = parse_proxy_output(decision.output)
    assert "Nani" not in parsed.anonymized
    assert parsed.anonymized.count("[PERSON_1]") == 3


def test_context_rules_protect_non_person_words():
    source = (
        "Clientes: Mercedes Franco, Rosario Delgado, Pilar Gómez, Dolores Ruiz, Leonardo Vega y Francisco Díaz.\n"
        "El coche es un Mercedes-Benz Clase A; el Mercedes está en el taller.\n"
        "Viaje a la ciudad de Rosario (Rosario, Argentina) tras rezar el Rosario.\n"
        "El Pilar fundamental del puente y la Basílica del Pilar siguen intactos.\n"
        "Presenta Dolores de espalda y fuertes Dolores musculares desde ayer.\n"
        "Leo que el plazo vence el Domingo 12 de Julio en el Curro.\n"
        "La oficina está en Calle Francisco Goya, cerca de San Antonio."
    )
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Mercedes Franco"},
        "[PERSON_2]": {"type": "PERSON", "canonical": "Rosario Delgado"},
        "[PERSON_3]": {"type": "PERSON", "canonical": "Pilar Gómez"},
        "[PERSON_4]": {"type": "PERSON", "canonical": "Dolores Ruiz"},
        "[PERSON_5]": {"type": "PERSON", "canonical": "Leonardo Vega"},
        "[PERSON_6]": {"type": "PERSON", "canonical": "Francisco Díaz"},
    }
    clean = source
    for tok, entry in vault.items():
        clean = clean.replace(entry["canonical"], tok)

    decision = guard_outbound(source, format_proxy_output(clean, vault))
    assert not decision.blocked
    assert decision.masked == ()
    sent = parse_proxy_output(decision.output).anonymized
    assert "Mercedes-Benz" in sent and "el Mercedes" in sent
    assert "ciudad de Rosario" in sent and "Rosario, Argentina" in sent
    assert "Pilar fundamental" in sent and "Basílica del Pilar" in sent
    assert "Dolores de espalda" in sent and "fuertes Dolores musculares" in sent
    assert "Leo que el plazo" in sent and "el Curro" in sent
    assert "Calle Francisco Goya" in sent and "San Antonio" in sent


def test_different_surname_is_not_linked_to_vault_person():
    source = (
        "Firmado por Antonio Morales Díaz. "
        "La cita literaria es de Antonio Machado."
    )
    vault = {"[PERSON_1]": {"type": "PERSON", "canonical": "Antonio Morales Díaz"}}
    clean = (
        "Firmado por [PERSON_1]. "
        "La cita literaria es de Antonio Machado."
    )
    decision = guard_outbound(source, format_proxy_output(clean, vault))
    assert not decision.blocked
    assert decision.masked == ()
    assert "Antonio Machado" in parse_proxy_output(decision.output).anonymized


def test_ambiguous_nickname_across_two_vault_persons_masks_without_collision():
    source = (
        "Asistieron José García López y José Martínez Ruiz. "
        "Pepe confirmó la transferencia ayer."
    )
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "José García López"},
        "[PERSON_2]": {"type": "PERSON", "canonical": "José Martínez Ruiz"},
    }
    leaky = (
        "Asistieron [PERSON_1] y [PERSON_2]. "
        "Pepe confirmó la transferencia ayer."
    )
    decision = guard_outbound(source, format_proxy_output(leaky, vault))
    assert not decision.blocked
    assert decision.masked == ("PERSON:Pepe",)
    parsed = parse_proxy_output(decision.output)
    # Must NOT guess [PERSON_1] or [PERSON_2]; creates [PERSON_3] so there is no collision and no leak.
    assert "[PERSON_3] confirmó la transferencia ayer." in parsed.anonymized
    assert parsed.vault["[PERSON_3]"]["canonical"] == "Pepe"
    assert deanonymize(parsed.anonymized, parsed.vault).text == source


def test_ambiguous_nickname_disambiguated_by_local_introduction():
    source = (
        "Asistieron José García López y José Martínez Ruiz, al que todos llamamos Pepe. "
        "Pepe confirmó la transferencia ayer."
    )
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "José García López"},
        "[PERSON_2]": {"type": "PERSON", "canonical": "José Martínez Ruiz"},
    }
    leaky = (
        "Asistieron [PERSON_1] y [PERSON_2], al que todos llamamos Pepe. "
        "Pepe confirmó la transferencia ayer."
    )
    decision = guard_outbound(source, format_proxy_output(leaky, vault))
    assert not decision.blocked
    parsed = parse_proxy_output(decision.output)
    assert "[PERSON_3]" not in parsed.vault
    assert "[PERSON_2] confirmó la transferencia ayer." in parsed.anonymized


def test_split_nickname_vault_entry_merges_when_unambiguous():
    source = (
        "Herencia de Eulalio Tordesillas Cárdeno. "
        "Lalo dejó el testamento en la notaría."
    )
    vault = {
        "[PERSON_1]": {"type": "PERSON", "canonical": "Eulalio Tordesillas Cárdeno"},
        "[PERSON_2]": {"type": "PERSON", "canonical": "Lalo"},
    }
    split = (
        "Herencia de [PERSON_1]. "
        "[PERSON_2] dejó el testamento en la notaría."
    )
    decision = guard_outbound(source, format_proxy_output(split, vault))
    assert not decision.blocked
    parsed = parse_proxy_output(decision.output)
    assert "[PERSON_2]" not in parsed.vault
    assert parsed.anonymized == "Herencia de [PERSON_1]. [PERSON_1] dejó el testamento en la notaría."
    assert "Lalo" in parsed.vault["[PERSON_1]"]["aliases"]


def test_lowercase_document_links_nickname_safely():
    source = "soy irune zubeldia armentia, en casa me dicen nuni y leo el contrato luego"
    vault = {"[PERSON_1]": {"type": "PERSON", "canonical": "irune zubeldia armentia"}}
    leaky = "soy [PERSON_1], en casa me dicen nuni y leo el contrato luego"
    decision = guard_outbound(source, format_proxy_output(leaky, vault))
    assert not decision.blocked
    assert decision.masked == ("PERSON:nuni",)
    parsed = parse_proxy_output(decision.output)
    assert "nuni" not in parsed.anonymized
    assert "leo el contrato" in parsed.anonymized
