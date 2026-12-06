"""Unit tests for the two-tier leak scorer (`reward/tier_scorer.py`)."""
from __future__ import annotations

import pytest

from reward.tier_scorer import (
    classify_leak_tier,
    classify_tier2_category,
    split_leaks_by_tier,
    summarize_pack_texts_tiered,
    summarize_scored_cases_tiered,
)


class TestTierClassification:
    @pytest.mark.parametrize(
        "label",
        [
            "PERSON", "NIF", "NIE", "DNI", "CIF", "TAX_ID", "NSS", "SSN", "CCC",
            "PASSPORT", "IBAN", "BANKACCOUNT", "BIC", "CARD", "PHONE", "EMAIL",
            "ADDRESS", "NUM_EXPEDIENTE", "NCOLEGIADO", "PLATE", "VIN",
            "REF_CATASTRAL", "USERNAME", "PASSWORD", "IP", "URL", "OTHER_ID",
        ],
    )
    def test_tier1_direct_identifiers(self, label: str) -> None:
        assert classify_leak_tier(label) == "tier1"

    @pytest.mark.parametrize(
        "label",
        ["CITY", "STATE", "PROVINCE", "ZIPCODE", "POSTCODE", "AGE", "DOB", "DATE_OF_BIRTH", "DATE", "COMPANY", "ORG"],
    )
    def test_tier2_context(self, label: str) -> None:
        assert classify_leak_tier(label) == "tier2"

    def test_unknown_type_defaults_conservatively_to_tier1(self) -> None:
        assert classify_leak_tier("BIOMETRIC_HASH") == "tier1"

    def test_tier2_categories(self) -> None:
        assert classify_tier2_category("CITY", "València") == "city"
        assert classify_tier2_category("STATE", "Badajoz") == "state_province"
        assert classify_tier2_category("ZIPCODE", "28001") == "zipcode"
        assert classify_tier2_category("AGE", "64 años") == "age"
        assert classify_tier2_category("DATE_OF_BIRTH", "12/03/1980") == "date_of_birth"
        assert classify_tier2_category("ORG", "Juzgado de lo Social nº 4") == "court"
        assert classify_tier2_category("ORG", "Hospital Universitario La Paz") == "school_or_healthcare"
        assert classify_tier2_category("ORG", "CEIP Miguel de Cervantes") == "school_or_healthcare"
        assert classify_tier2_category("ORG", "Colegio Oficial de Graduados Sociales") == "public_institution"
        assert classify_tier2_category("ORG", "ICA Zaragoza") == "public_institution"
        assert classify_tier2_category("ORG", "Talleres García S.L.") == "employer_or_company"


class TestSplitAndSummaries:
    def test_split_leaks_by_tier(self) -> None:
        items = [
            "PERSON:Ana López",
            "PLATE:7821 KTR",
            "CITY:Madrid",
            "ORG:Juzgado de Primera Instancia nº 2",
            "AGE:42 años",
        ]
        tb = split_leaks_by_tier(items)
        assert tb.tier1_count == 2
        assert tb.tier2_count == 3
        assert tb.total_count == 5
        assert tb.tier1_by_type == {"PERSON": 1, "PLATE": 1}
        assert tb.tier2_by_type == {"CITY": 1, "COMPANY": 1, "AGE": 1}
        assert tb.tier2_by_category == {"city": 1, "court": 1, "age": 1}

    def test_summarize_scored_cases_tiered_aggregates_without_values(self) -> None:
        cases = {
            ("slice_a", "1"): {
                "guard": {"blocked": False},
                "clean_proxy": False,
                "roundtrip_clean": True,
                "model_visible_leaked_mentions": ["PERSON:Secret Name", "CITY:Bilbao"],
                "model_leaked_structured_ids": ["NIF:12345678Z"],
                "visible_leaked_mentions": ["CITY:Bilbao"],
                "leaked_structured_ids": [],
            },
            ("slice_a", "2"): {
                "guard": {"blocked": False},
                "clean_proxy": True,
                "roundtrip_clean": True,
                "model_visible_leaked_mentions": [],
                "model_leaked_structured_ids": [],
                "visible_leaked_mentions": [],
                "leaked_structured_ids": [],
            },
        }
        summary = summarize_scored_cases_tiered(cases)
        ov = summary["overall"]
        assert ov["n"] == 2
        assert ov["clean_proxy"] == 1
        assert ov["before_guard"]["tier1_items"] == 2
        assert ov["before_guard"]["tier2_items"] == 1
        assert ov["after_guard"]["tier1_items"] == 0
        assert ov["after_guard"]["tier2_items"] == 1
        assert "Secret Name" not in str(summary)
        assert "Bilbao" not in str(summary)

    def test_summarize_pack_texts_tiered(self) -> None:
        texts = [
            {
                "blocked": False,
                "roundtrip_clean": True,
                "over_masked": [],
                "split_entities": [],
                "merged_entities": [],
                "leaks_covered": ["PERSON:Juan", "CITY:Sevilla", "ORG:Juzgado nº 1"],
                "leaks_uncovered": ["OTHER_ID:12345", "AGE:30 años"],
            },
            {
                "blocked": True,
                "roundtrip_clean": False,
                "over_masked": [],
                "split_entities": [],
                "merged_entities": [],
                "leaks_covered": [],
                "leaks_uncovered": [],
            },
        ]
        summary = summarize_pack_texts_tiered(texts)
        assert summary["n"] == 2
        assert summary["blocked"] == 1
        assert summary["sent"] == 1
        assert summary["tier1_items"] == 2
        assert summary["tier1_covered"] == 1
        assert summary["tier1_uncovered"] == 1
        assert summary["tier2_items"] == 3
        assert summary["tier2_covered"] == 2
        assert summary["tier2_uncovered"] == 1
        assert summary["tier2_by_category"] == {"city": 1, "court": 1, "age": 1}
        assert "Juan" not in str(summary)
        assert "Sevilla" not in str(summary)
