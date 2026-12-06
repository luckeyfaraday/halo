"""Two-tier leak classification and re-scoring over saved proxy outputs.

Splits leaked PII items into two operational tiers:
- **Tier 1 (direct identifiers):** person names, tax/national IDs (DNI/NIE/NIF/CIF/NSS/SSN/CCC/passport),
  phones, emails, IBANs and bank/card accounts, full street addresses, case/expediente numbers,
  collegiate numbers, licence plates/VINs, cadastral refs, credentials/network IDs, and other
  direct identifiers (policy/claim/protocol/IMEI).
- **Tier 2 (context / quasi-identifiers):** cities, provinces/states, standalone postal codes,
  ages, dates (including dates of birth), and organizations (employers, companies, institutions,
  courts, schools, hospitals).

All aggregate summaries report counts and categories only — never raw values — so they can be
shared safely even when computed over private evaluation sets.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from proxy.prompts import normalize_entity_type

TierName = Literal["tier1", "tier2"]

TIER1_TYPES: frozenset[str] = frozenset({
    "PERSON",
    "NIF",
    "NIE",
    "DNI",
    "CIF",
    "TAX_ID",
    "NSS",
    "SSN",
    "CCC",
    "PASSPORT",
    "IBAN",
    "BANKACCOUNT",
    "BIC",
    "CARD",
    "PHONE",
    "EMAIL",
    "ADDRESS",
    "NUM_EXPEDIENTE",
    "NCOLEGIADO",
    "PLATE",
    "VIN",
    "REF_CATASTRAL",
    "USERNAME",
    "PASSWORD",
    "IP",
    "URL",
    "OTHER_ID",
})

TIER2_TYPES: frozenset[str] = frozenset({
    "CITY",
    "STATE",
    "ZIPCODE",
    "AGE",
    "DOB",
    "DATE_OF_BIRTH",
    "DATE",
    "COMPANY",
    "ORG",
    "ORGANIZATION",
})

_COURT_RE = re.compile(
    r"\b(?:juzgado|jdo\.?|tribunal|audiencia|fiscal[ií]a|sala\s+de\s+lo)\b",
    re.IGNORECASE,
)
_SCHOOL_HEALTH_RE = re.compile(
    r"\b(?:ceip|ies|hospital|centro\s+de\s+salud|centro\s+m[eé]dico|cl[ií]nica|ambulatorio|universidad|instituto|escuela|guarder[ií]a)\b",
    re.IGNORECASE,
)
_PUBLIC_INST_RE = re.compile(
    r"\b(?:registro|r\.?\s*m\.?\s+de|colegio\s+oficial|colegio\s+de|ica\s+\w+|icali|comisar[ií]a|subdelegaci[oó]n|"
    r"administraci[oó]n\s+de|servicio\s+de|smac|jpt|agencia|ayuntamiento|cafmadrid|"
    r"ministerio|conselleria|diputaci[oó]n|notar[ií]a|tesorer[ií]a|inspecci[oó]n|oficina\s+de\s+extranjer[ií]a|"
    r"delegaci[oó]n\s+del\s+gobierno|direcci[oó]n\s+general|jefatura\s+provincial)\b",
    re.IGNORECASE,
)


def parse_leak_item(item: str) -> tuple[str, str]:
    """Split a ``TYPE:value`` leak label into ``(raw_type, value)``."""
    if ":" in item:
        raw_type, value = item.split(":", 1)
        return raw_type.strip(), value
    return item.strip(), ""


def classify_leak_tier(entity_type: str) -> TierName:
    """Return ``'tier1'`` (direct identifier) or ``'tier2'`` (context) for an entity type.

    Unknown types default conservatively to ``'tier1'`` so no novel identifier is silently downgraded.
    """
    raw = entity_type.strip().upper().replace("-", "_").replace(" ", "_")
    if raw in TIER2_TYPES:
        return "tier2"
    if raw in TIER1_TYPES:
        return "tier1"
    norm = normalize_entity_type(raw)
    if norm in TIER2_TYPES:
        return "tier2"
    return "tier1"


def classify_tier2_category(entity_type: str, text: str = "") -> str:
    """Return a coarse, value-free category name for a Tier 2 leak item."""
    raw = entity_type.strip().upper().replace("-", "_").replace(" ", "_")
    norm = normalize_entity_type(raw)
    if norm == "CITY":
        return "city"
    if norm == "STATE":
        return "state_province"
    if norm == "ZIPCODE":
        return "zipcode"
    if norm == "AGE" or raw == "AGE":
        return "age"
    if norm == "DOB" or raw in ("DATE_OF_BIRTH", "DATE"):
        return "date_of_birth"
    if norm == "COMPANY" or raw in ("ORG", "ORGANIZATION"):
        if text:
            if _COURT_RE.search(text):
                return "court"
            if _SCHOOL_HEALTH_RE.search(text):
                return "school_or_healthcare"
            if _PUBLIC_INST_RE.search(text):
                return "public_institution"
        return "employer_or_company"
    return norm.lower()


@dataclass(frozen=True)
class TieredLeakBreakdown:
    """Per-document Tier 1 / Tier 2 leak breakdown."""

    tier1_items: tuple[str, ...] = ()
    tier2_items: tuple[str, ...] = ()
    tier1_by_type: dict[str, int] = field(default_factory=dict)
    tier2_by_type: dict[str, int] = field(default_factory=dict)
    tier2_by_category: dict[str, int] = field(default_factory=dict)

    @property
    def tier1_count(self) -> int:
        return len(self.tier1_items)

    @property
    def tier2_count(self) -> int:
        return len(self.tier2_items)

    @property
    def total_count(self) -> int:
        return len(self.tier1_items) + len(self.tier2_items)


def split_leaks_by_tier(leaked_items: Iterable[str]) -> TieredLeakBreakdown:
    """Partition an iterable of ``TYPE:value`` strings into Tier 1 and Tier 2."""
    t1: list[str] = []
    t2: list[str] = []
    t1_types: Counter[str] = Counter()
    t2_types: Counter[str] = Counter()
    t2_cats: Counter[str] = Counter()

    for item in leaked_items:
        raw_type, value = parse_leak_item(item)
        tier = classify_leak_tier(raw_type)
        norm_type = normalize_entity_type(raw_type)
        if tier == "tier1":
            t1.append(item)
            t1_types[norm_type] += 1
        else:
            t2.append(item)
            t2_types[norm_type] += 1
            t2_cats[classify_tier2_category(raw_type, value)] += 1

    return TieredLeakBreakdown(
        tier1_items=tuple(t1),
        tier2_items=tuple(t2),
        tier1_by_type=dict(t1_types),
        tier2_by_type=dict(t2_types),
        tier2_by_category=dict(t2_cats),
    )


def _case_leak_items(case: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Collect deduplicated readable leak items (visible mentions + structured IDs) for a scored case."""
    visible = list(case.get(f"{prefix}visible_leaked_mentions") or ())
    structured = list(case.get(f"{prefix}leaked_structured_ids") or ())
    # Deduplicate structured IDs already listed in visible_leaked_mentions by exact string
    seen: set[str] = set()
    out: list[str] = []
    for item in visible + structured:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def summarize_scored_cases_tiered(
    cases: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate Tier 1 and Tier 2 leak counts over ``eval.round2_review.score_cases`` output.

    Returns value-free aggregate counts overall and per slice, both before and after the outbound guard.
    """
    def _empty_bucket() -> dict[str, Any]:
        return {
            "n": 0,
            "blocked": 0,
            "clean_proxy": 0,
            "roundtrip_clean": 0,
            "before_guard": {
                "docs_with_any_leak": 0,
                "docs_with_tier1_leak": 0,
                "docs_with_tier2_leak": 0,
                "tier1_items": 0,
                "tier2_items": 0,
                "total_items": 0,
                "tier1_by_type": Counter(),
                "tier2_by_type": Counter(),
                "tier2_by_category": Counter(),
            },
            "after_guard": {
                "docs_with_any_leak": 0,
                "docs_with_tier1_leak": 0,
                "docs_with_tier2_leak": 0,
                "tier1_items": 0,
                "tier2_items": 0,
                "total_items": 0,
                "tier1_by_type": Counter(),
                "tier2_by_type": Counter(),
                "tier2_by_category": Counter(),
            },
        }

    overall = _empty_bucket()
    by_slice: dict[str, dict[str, Any]] = defaultdict(_empty_bucket)

    def _accumulate(bucket: dict[str, Any], case: Mapping[str, Any]) -> None:
        bucket["n"] += 1
        if (case.get("guard") or {}).get("blocked"):
            bucket["blocked"] += 1
        if case.get("clean_proxy"):
            bucket["clean_proxy"] += 1
        if case.get("roundtrip_clean"):
            bucket["roundtrip_clean"] += 1

        for stage, prefix in (("before_guard", "model_"), ("after_guard", "")):
            items = _case_leak_items(case, prefix)
            tb = split_leaks_by_tier(items)
            st = bucket[stage]
            if tb.total_count:
                st["docs_with_any_leak"] += 1
            if tb.tier1_count:
                st["docs_with_tier1_leak"] += 1
            if tb.tier2_count:
                st["docs_with_tier2_leak"] += 1
            st["tier1_items"] += tb.tier1_count
            st["tier2_items"] += tb.tier2_count
            st["total_items"] += tb.total_count
            st["tier1_by_type"].update(tb.tier1_by_type)
            st["tier2_by_type"].update(tb.tier2_by_type)
            st["tier2_by_category"].update(tb.tier2_by_category)

    for (slice_name, _case_id), case in cases.items():
        _accumulate(overall, case)
        _accumulate(by_slice[slice_name], case)

    def _finalize(bucket: dict[str, Any]) -> dict[str, Any]:
        out = {
            "n": bucket["n"],
            "blocked": bucket["blocked"],
            "clean_proxy": bucket["clean_proxy"],
            "clean_proxy_rate_pct": round(100.0 * bucket["clean_proxy"] / bucket["n"], 2) if bucket["n"] else 0.0,
            "roundtrip_clean": bucket["roundtrip_clean"],
            "roundtrip_clean_rate_pct": round(100.0 * bucket["roundtrip_clean"] / bucket["n"], 2) if bucket["n"] else 0.0,
        }
        for stage in ("before_guard", "after_guard"):
            st = bucket[stage]
            out[stage] = {
                "docs_with_any_leak": st["docs_with_any_leak"],
                "docs_with_tier1_leak": st["docs_with_tier1_leak"],
                "docs_with_tier2_leak": st["docs_with_tier2_leak"],
                "tier1_items": st["tier1_items"],
                "tier2_items": st["tier2_items"],
                "total_items": st["total_items"],
                "tier1_by_type": dict(st["tier1_by_type"].most_common()),
                "tier2_by_type": dict(st["tier2_by_type"].most_common()),
                "tier2_by_category": dict(st["tier2_by_category"].most_common()),
            }
        return out

    return {
        "overall": _finalize(overall),
        "by_slice": {sname: _finalize(b) for sname, b in sorted(by_slice.items())},
    }


def summarize_pack_texts_tiered(texts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate Tier 1 and Tier 2 leak counts over the private human-written stress pack per-text scored records.

    Expects each item in ``texts`` to have ``blocked``, ``leaks_covered``, ``leaks_uncovered``,
    ``over_masked``, ``roundtrip_clean``, ``split_entities``, ``merged_entities`` (as produced
    by ``score_cliente_dificil.score_text``). Returns aggregates and category counts only.
    """
    n = 0
    blocked = 0
    roundtrip_clean = 0
    over_masked_items = 0
    split_entities = 0
    merged_entities = 0
    texts_with_any_leak = 0
    texts_with_tier1_leak = 0
    texts_with_tier2_leak = 0

    t1_total = 0
    t2_total = 0
    t1_covered = 0
    t1_uncovered = 0
    t2_covered = 0
    t2_uncovered = 0

    t1_by_type: Counter[str] = Counter()
    t2_by_type: Counter[str] = Counter()
    t2_by_category: Counter[str] = Counter()

    for t in texts:
        n += 1
        if t.get("blocked"):
            blocked += 1
            continue
        if t.get("roundtrip_clean"):
            roundtrip_clean += 1
        over_masked_items += len(t.get("over_masked") or ())
        split_entities += len(t.get("split_entities") or ())
        merged_entities += len(t.get("merged_entities") or ())

        cov_tb = split_leaks_by_tier(t.get("leaks_covered") or ())
        unc_tb = split_leaks_by_tier(t.get("leaks_uncovered") or ())

        doc_t1 = cov_tb.tier1_count + unc_tb.tier1_count
        doc_t2 = cov_tb.tier2_count + unc_tb.tier2_count
        if doc_t1 + doc_t2 > 0:
            texts_with_any_leak += 1
        if doc_t1 > 0:
            texts_with_tier1_leak += 1
        if doc_t2 > 0:
            texts_with_tier2_leak += 1

        t1_covered += cov_tb.tier1_count
        t1_uncovered += unc_tb.tier1_count
        t2_covered += cov_tb.tier2_count
        t2_uncovered += unc_tb.tier2_count
        t1_total += doc_t1
        t2_total += doc_t2

        t1_by_type.update(cov_tb.tier1_by_type)
        t1_by_type.update(unc_tb.tier1_by_type)
        t2_by_type.update(cov_tb.tier2_by_type)
        t2_by_type.update(unc_tb.tier2_by_type)
        t2_by_category.update(cov_tb.tier2_by_category)
        t2_by_category.update(unc_tb.tier2_by_category)

    return {
        "n": n,
        "blocked": blocked,
        "sent": n - blocked,
        "roundtrip_clean": roundtrip_clean,
        "over_masked_items": over_masked_items,
        "split_entities": split_entities,
        "merged_entities": merged_entities,
        "texts_with_any_leak": texts_with_any_leak,
        "texts_with_tier1_leak": texts_with_tier1_leak,
        "texts_with_tier2_leak": texts_with_tier2_leak,
        "tier1_items": t1_total,
        "tier1_covered": t1_covered,
        "tier1_uncovered": t1_uncovered,
        "tier2_items": t2_total,
        "tier2_covered": t2_covered,
        "tier2_uncovered": t2_uncovered,
        "total_items": t1_total + t2_total,
        "tier1_by_type": dict(t1_by_type.most_common()),
        "tier2_by_type": dict(t2_by_type.most_common()),
        "tier2_by_category": dict(t2_by_category.most_common()),
    }
