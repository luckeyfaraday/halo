"""Unit tests for the anti-merge safety check (`proxy/anti_merge.py`)."""
from __future__ import annotations

from proxy.anti_merge import names_compatible, split_merged_persons
from proxy.deanonymizer import deanonymize
from proxy.outbound_guard import guard_outbound
from proxy.parser import format_proxy_output, parse_proxy_output


class TestNamesCompatible:
    def test_legitimate_variants_stay_together(self) -> None:
        assert names_compatible("Francisco Ruiz Navarro", "Curro")
        assert names_compatible("Francisco Ruiz Navarro", "Paco Ruiz")
        assert names_compatible("María José Soler", "Mª José Soler")
        assert names_compatible("Juan García López", "Sr. García")
        assert names_compatible("Juan García López", "J. García López")
        assert names_compatible("Lucía Romero Castellanos", "LRC")
        assert names_compatible("Elena Pardo Mendoza", "su administrador")

    def test_clearly_different_people_are_incompatible(self) -> None:
        assert not names_compatible("Elena Pardo Mendoza", "Loli")
        assert not names_compatible("Elena Pardo Mendoza", "Julián")
        assert not names_compatible("Elena Pardo Mendoza", "Marta")
        assert not names_compatible("Sofía Martín Vega", "Beatriz Castro Gil")
        # Father vs son (conflicting second surname)
        assert not names_compatible("Carlos Romero Vidal", "Carlos Romero Sanz")
        # Widow vs daughter
        assert not names_compatible("María Dolores Soler Ruiz", "Dolores Ruiz Vda. de Soler")
        # Password / social handle vs person
        assert not names_compatible("Javier Navarro Gil", "Clave2024!")
        assert not names_compatible("Javier Navarro Gil", "@cuenta_ejemplo")


class TestAntiMergeInGuard:
    def test_splits_five_merged_people_into_separate_placeholders_with_clean_restoration(self) -> None:
        source = (
            "Elena Pardo Mendoza trabaja en casa. "
            "Loli me llamó, luego Julián dijo que sí, Puri trajo las llaves y Marta firmó. "
            "Loli volvió a escribir."
        )
        anon = (
            "[PERSON_1] trabaja en casa. "
            "[PERSON_1] me llamó, luego [PERSON_1] dijo que sí, [PERSON_1] trajo las llaves y [PERSON_1] firmó. "
            "[PERSON_1] volvió a escribir."
        )
        vault = {
            "[PERSON_1]": {
                "canonical": "Elena Pardo Mendoza",
                "aliases": ["Elena Pardo Mendoza", "Loli", "Puri"],
                "type": "PERSON",
            }
        }
        dec = guard_outbound(source, format_proxy_output(anon, vault))
        assert not dec.blocked
        parsed = parse_proxy_output(dec.output)
        # 5 distinct people -> 5 distinct placeholders, and Loli's two mentions share one placeholder
        assert len(parsed.vault) == 5
        canonicals = {v["canonical"] for v in parsed.vault.values()}
        assert canonicals == {"Elena Pardo Mendoza", "Loli", "Julián", "Puri", "Marta"}
        restored = deanonymize(parsed.anonymized, parsed.vault)
        assert restored.clean
        assert restored.text == source

    def test_preserves_legitimate_nickname_and_abbreviation_without_splitting(self) -> None:
        source = "Francisco Ruiz Navarro llamó; Curro confirmó que Mª Carmen Soler y María Carmen Soler son la misma."
        anon = "[PERSON_1] llamó; [PERSON_1] confirmó que [PERSON_2] y [PERSON_2] son la misma."
        vault = {
            "[PERSON_1]": {"canonical": "Francisco Ruiz Navarro", "aliases": ["Francisco Ruiz Navarro", "Curro"], "type": "PERSON"},
            "[PERSON_2]": {"canonical": "María Carmen Soler", "aliases": ["Mª Carmen Soler", "María Carmen Soler"], "type": "PERSON"},
        }
        dec = guard_outbound(source, format_proxy_output(anon, vault))
        assert not dec.blocked
        parsed = parse_proxy_output(dec.output)
        assert len(parsed.vault) == 2
        assert parsed.anonymized == anon

    def test_splits_and_recovers_missing_vault_entry_when_two_people_merged(self) -> None:
        source = "Sofía Martín Vega envió el contrato a Beatriz Castro Gil."
        anon = "[PERSON_1] envió el contrato a [PERSON_1]."
        dec = guard_outbound(source, format_proxy_output(anon, {}))
        assert not dec.blocked
        parsed = parse_proxy_output(dec.output)
        assert "[PERSON_1]" in parsed.vault and "[PERSON_2]" in parsed.vault
        restored = deanonymize(parsed.anonymized, parsed.vault)
        assert restored.clean
        assert restored.text == source
