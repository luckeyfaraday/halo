"""Unit tests for opt-in name-variant fixes (`proxy/name_variants.py`) and GLiNER safety net (`proxy/gliner_guard.py`)."""
from __future__ import annotations

import json

from proxy.deanonymizer import deanonymize
from proxy.gliner_guard import find_gliner_person_hits, predict_gliner_person_spans
from proxy.name_variants import (
    expand_given_abbreviations,
    extended_person_nicknames,
    person_initials,
)
from proxy.outbound_guard import guard_outbound
from proxy.parser import format_proxy_output, parse_proxy_output


def _make_output(anonymized: str, vault: dict) -> str:
    return format_proxy_output(anonymized, vault)


class TestNameVariantsHelpers:
    def test_expand_given_abbreviations(self) -> None:
        assert expand_given_abbreviations("Mª Carmen Soler") == "María Carmen Soler"
        assert expand_given_abbreviations("M.ª Carmen López") == "María Carmen López"
        assert expand_given_abbreviations("Fco. Javier Ruiz") == "Francisco Javier Ruiz"

    def test_cross_lingual_variants(self) -> None:
        assert "amparin" in extended_person_nicknames("EMPAR SERRA I VIDAL")
        assert "vicentet" in extended_person_nicknames("Vicent Joan Ribas")
        assert "pepe" in extended_person_nicknames("Josep Puig")
        assert "nacho" in extended_person_nicknames("Iñaki Etxeberria")

    def test_person_initials_and_acronym_guard(self) -> None:
        assert person_initials("Lucía Romero Castellanos") == "LRC"
        assert person_initials("Juan García López") == "JGL"
        # 2-word names do not produce initials (too many 2-letter acronyms)
        assert person_initials("Juan García") is None
        # Common acronyms are excluded
        assert person_initials("Diego Navarro Ibáñez") is None  # DNI


class TestNameVariantsInGuard:
    def test_name_variants_enabled_by_default_and_can_be_disabled(self) -> None:
        source = "EMPAR SERRA I VIDAL habló con Amparito y Mª Carmen Soler."
        vault = {"[PERSON_1]": {"canonical": "EMPAR SERRA I VIDAL", "aliases": ["EMPAR SERRA I VIDAL"], "type": "PERSON"}}
        out = _make_output("[PERSON_1] habló con Amparito y Mª Carmen Soler.", vault)

        dec_off = guard_outbound(source, out, enable_name_variants=False)
        assert not dec_off.blocked
        parsed_off = parse_proxy_output(dec_off.output)
        assert "Amparito" in parsed_off.anonymized
        assert "Mª Carmen Soler" in parsed_off.anonymized

        dec_default = guard_outbound(source, out)
        assert not dec_default.blocked
        parsed_on = parse_proxy_output(dec_default.output)
        assert "Amparito" not in parsed_on.anonymized
        assert "Mª Carmen Soler" not in parsed_on.anonymized
        # Standalone cross-lingual diminutive ("Amparito" vs "EMPAR SERRA I VIDAL") gets its own
        # separate placeholder instead of merging into [PERSON_1], preserving restoration fidelity.
        assert parsed_on.anonymized.count("[PERSON_1]") == 1
        assert "[PERSON_2]" in parsed_on.anonymized
        assert "[PERSON_3]" in parsed_on.anonymized
        canonicals = {v["canonical"] for v in parsed_on.vault.values()}
        assert "Amparito" in canonicals
        assert "Mª Carmen Soler" in canonicals
        restored = deanonymize(parsed_on.anonymized, parsed_on.vault)
        assert restored.clean
        assert restored.text == source

    def test_cross_lingual_variant_links_when_surname_also_matches(self) -> None:
        source = "EMPAR SERRA I VIDAL firmó; luego Amparo Serra confirmó el envío."
        vault = {"[PERSON_1]": {"canonical": "EMPAR SERRA I VIDAL", "aliases": ["EMPAR SERRA I VIDAL"], "type": "PERSON"}}
        out = _make_output("[PERSON_1] firmó; luego Amparo Serra confirmó el envío.", vault)
        dec = guard_outbound(source, out)
        assert not dec.blocked
        parsed = parse_proxy_output(dec.output)
        assert "Amparo" not in parsed.anonymized
        assert "[PERSON_1]" in parsed.anonymized
        assert parsed.anonymized.count("[PERSON_1]") == 2

    def test_abbreviated_name_in_street_or_school_context_not_masked(self) -> None:
        source = "El colegio Colegio Mª Auxiliadora está en Calle Mª Cristina 10."
        out = _make_output(source, {})
        dec = guard_outbound(source, out, enable_name_variants=True)
        assert not dec.blocked
        assert dec.masked == ()
        assert parse_proxy_output(dec.output).anonymized == source

    def test_vault_initials_linked_and_acronyms_preserved(self) -> None:
        source = "Adjunto Nomina_oct25_LRC.pdf de Lucía Romero Castellanos según RGPD y DNI."
        vault = {
            "[PERSON_1]": {
                "canonical": "Lucía Romero Castellanos",
                "aliases": ["Lucía Romero Castellanos"],
                "type": "PERSON",
            }
        }
        out = _make_output("Adjunto Nomina_oct25_LRC.pdf de [PERSON_1] según RGPD y DNI.", vault)
        dec = guard_outbound(source, out, enable_name_variants=True)
        assert not dec.blocked
        parsed = parse_proxy_output(dec.output)
        assert "LRC" not in parsed.anonymized
        assert "Nomina_oct25_[PERSON_1].pdf" in parsed.anonymized
        assert "RGPD" in parsed.anonymized
        assert "DNI" in parsed.anonymized

    def test_dotted_initials_and_initial_surname(self) -> None:
        source = "Firmado por L.R.C. y J. García para Juan García López."
        vault = {
            "[PERSON_1]": {"canonical": "Lucía Romero Castellanos", "type": "PERSON"},
            "[PERSON_2]": {"canonical": "Juan García López", "type": "PERSON"},
        }
        out = _make_output("Firmado por L.R.C. y J. García para [PERSON_2].", vault)
        dec = guard_outbound(source, out, enable_name_variants=True)
        parsed = parse_proxy_output(dec.output)
        assert "L.R.C." not in parsed.anonymized
        assert "J. García" not in parsed.anonymized
        assert "[PERSON_1]" in parsed.anonymized
        assert parsed.anonymized.count("[PERSON_2]") == 2


class TestGlinerSafetyNet:
    def test_gliner_off_by_default_never_invokes_predictor(self) -> None:
        called = False

        def _boom(chunk: str, labels: list[str], thr: float) -> list[dict]:
            nonlocal called
            called = True
            return []

        source = "Habló con Pilarín ayer."
        out = _make_output(source, {})
        dec = guard_outbound(source, out, gliner_predictor=_boom)
        assert not called
        assert "Pilarín" in parse_proxy_output(dec.output).anonymized

    def test_gliner_masks_confident_person_and_skips_placeholders_and_institutions(self) -> None:
        text = "[PERSON_1] llamó a Pilarín desde el Juzgado de Zaragoza y Calle Mayor."

        def _mock_predictor(chunk: str, labels: list[str], thr: float) -> list[dict]:
            hits = []
            for needle, score in [
                ("[PERSON_1]", 0.99),
                ("Pilarín", 0.85),
                ("Juzgado de Zaragoza", 0.90),
                ("Mayor", 0.88),
                ("llamó", 0.80),
            ]:
                idx = chunk.find(needle)
                if idx != -1 and score >= thr:
                    hits.append({"start": idx, "end": idx + len(needle), "text": needle, "label": "person", "score": score})
            return hits

        vault = {"[PERSON_1]": {"canonical": "Carlos Ruiz", "type": "PERSON"}}
        out = _make_output(text, vault)
        dec = guard_outbound(
            "Carlos Ruiz llamó a Pilarín desde el Juzgado de Zaragoza y Calle Mayor.",
            out,
            enable_gliner_guard=True,
            gliner_threshold=0.50,
            gliner_predictor=_mock_predictor,
        )
        assert not dec.blocked
        parsed = parse_proxy_output(dec.output)
        assert "Pilarín" not in parsed.anonymized
        assert "[PERSON_2]" in parsed.anonymized
        assert parsed.vault["[PERSON_2]"]["canonical"] == "Pilarín"
        assert "Juzgado de Zaragoza" in parsed.anonymized
        assert "Calle Mayor" in parsed.anonymized
        assert deanonymize(parsed.anonymized, parsed.vault).clean

    def test_gliner_strips_leading_honorific(self) -> None:
        text = "Estimado Sr. Soler, adjunto el informe."

        def _mock_predictor(chunk: str, labels: list[str], thr: float) -> list[dict]:
            idx = chunk.find("Sr. Soler")
            return [{"start": idx, "end": idx + len("Sr. Soler"), "text": "Sr. Soler", "score": 0.92}]

        hits = find_gliner_person_hits(text, protected_spans=set(), threshold=0.50, predictor=_mock_predictor)
        assert len(hits) == 1
        assert hits[0][3] == "Soler"

    def test_gliner_windowing_handles_long_document_and_deduplicates(self) -> None:
        prefix = "Texto legal de prueba. " * 60  # > 1300 chars
        text = prefix + "Testigo presencial: Pilarín."

        def _mock_predictor(chunk: str, labels: list[str], thr: float) -> list[dict]:
            idx = chunk.find("Pilarín")
            if idx == -1:
                return []
            return [{"start": idx, "end": idx + len("Pilarín"), "text": "Pilarín", "score": 0.91}]

        spans = predict_gliner_person_spans(text, threshold=0.50, predictor=_mock_predictor)
        assert len(spans) == 1
        assert spans[0]["text"] == "Pilarín"
        assert text[spans[0]["start"] : spans[0]["end"]] == "Pilarín"
