"""Quantitative entity-linking analysis: honorific+surname, nicknames/short forms, and shared surnames.

Uses the exact same `_align_mentions_to_anonymized` alignment as `reward.scorer`
and `score_cliente_dificil.py`.
"""
from __future__ import annotations

import re
import statistics
import unicodedata
from typing import Any

from proxy.grounding import prepare_proxy_output
from proxy.outbound_guard import guard_outbound
from proxy.parser import parse_proxy_output
from reward.scorer import _align_mentions_to_anonymized

_HONORIFIC_RE = re.compile(
    r"^(?:el\s+|la\s+)?(?:sr\.?|sra\.?|srta\.?|d\.|dña\.?|doña|don|dr\.?|dra\.?|mr\.?|ms\.?|mrs\.?|prof\.?)\s+",
    re.IGNORECASE,
)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s).strip().lower()


def _words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", _norm(s)) if len(w) >= 2]


def _surnames(mentions: list[dict[str, Any]]) -> set[str]:
    """Extract candidate surname tokens from full-name mentions of a PERSON entity."""
    out: set[str] = set()
    for m in mentions:
        txt = m["text"]
        if _HONORIFIC_RE.match(txt):
            ws = _words(_HONORIFIC_RE.sub("", txt))
            if ws:
                out.add(ws[-1])
        else:
            ws = _words(txt)
            if len(ws) >= 2:
                out.add(ws[-1])
            if len(ws) >= 3:
                out.add(ws[-2])
    return {s for s in out if len(s) >= 3}


def _classify_person_entity(mentions: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return `(has_honorific_pair, has_short_or_nickname_pair)` for a PERSON entity's mentions."""
    texts = [m["text"] for m in mentions]
    norm_distinct = {_norm(t) for t in texts}
    if len(norm_distinct) < 2:
        return False, False

    full_forms = [t for t in texts if not _HONORIFIC_RE.match(t) and len(_words(t)) >= 2]
    if not full_forms:
        return False, False
    max_words = max(len(_words(t)) for t in full_forms)

    has_honorific = any(
        bool(_HONORIFIC_RE.match(t)) and len(_words(_HONORIFIC_RE.sub("", t))) < max_words
        for t in texts
    )
    has_short_nick = any(
        not _HONORIFIC_RE.match(t) and len(_words(t)) == 1
        for t in texts
    )
    return has_honorific, has_short_nick


def analyze_linking(
    predictions: list[dict[str, Any]],
    gold: dict[tuple[str, str], dict[str, Any]],
    *,
    apply_proxy: bool = True,
    scored_cases: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute linking metrics for honorific+surname, nicknames/short forms, and shared surnames."""
    honorific = {"entities": 0, "linked": 0, "split": 0, "missed": 0, "blocked": 0}
    nickname = {"entities": 0, "linked": 0, "split": 0, "missed": 0, "blocked": 0}
    shared_surname = {"pairs": 0, "kept_separate": 0, "merged_collision": 0, "missed": 0, "blocked": 0}

    for rec in predictions:
        key = (str(rec["slice"]), str(rec["id"]))
        row = gold.get(key)
        if row is None:
            continue
        source = row["source_text"]
        mentions = sorted(row["mentions"], key=lambda m: (m["start"], m["end"]))
        if not mentions:
            continue

        # Group PERSON mentions by entity_id
        person_groups: dict[str, list[dict[str, Any]]] = {}
        for m in mentions:
            if m.get("type") == "PERSON" and m.get("entity_id"):
                person_groups.setdefault(str(m["entity_id"]), []).append(m)

        if not person_groups:
            continue

        raw_out = rec["raw_output"] if (not apply_proxy and "raw_output" in rec) else rec["model_output"]
        if apply_proxy:
            prepared = prepare_proxy_output(source, raw_out)
            decision = guard_outbound(source, prepared)
            is_blocked = decision.blocked
            sent_out = decision.output if not is_blocked else ""
        else:
            is_blocked = False
            sent_out = raw_out

        assigned_by_idx: list[str | None] = [None] * len(mentions)
        if not is_blocked:
            parsed = parse_proxy_output(sent_out)
            if parsed.valid_xml:
                assigned_by_idx, _ = _align_mentions_to_anonymized(source, parsed.anonymized, mentions)

        # Map mention index -> assigned placeholder
        eid_to_phs: dict[str, list[str | None]] = {}
        for m, ph in zip(mentions, assigned_by_idx, strict=True):
            if m.get("type") == "PERSON" and m.get("entity_id"):
                eid_to_phs.setdefault(str(m["entity_id"]), []).append(ph)

        for eid, ms in person_groups.items():
            has_hon, has_nick = _classify_person_entity(ms)
            phs = eid_to_phs.get(eid, [])
            non_null = {p for p in phs if p is not None}
            any_none = any(p is None for p in phs)

            for flag, bucket in ((has_hon, honorific), (has_nick, nickname)):
                if not flag:
                    continue
                bucket["entities"] += 1
                if is_blocked:
                    bucket["blocked"] += 1
                elif any_none:
                    bucket["missed"] += 1
                elif len(non_null) == 1:
                    bucket["linked"] += 1
                else:
                    bucket["split"] += 1

        # Shared surname pairs among distinct PERSON entities in the same doc
        eids = sorted(person_groups.keys())
        surnames_map = {eid: _surnames(person_groups[eid]) for eid in eids}
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                e1, e2 = eids[i], eids[j]
                if not (surnames_map[e1] & surnames_map[e2]):
                    continue
                shared_surname["pairs"] += 1
                if is_blocked:
                    shared_surname["blocked"] += 1
                    continue
                p1 = {p for p in eid_to_phs.get(e1, []) if p is not None}
                p2 = {p for p in eid_to_phs.get(e2, []) if p is not None}
                if not p1 or not p2:
                    shared_surname["missed"] += 1
                elif p1 & p2:
                    shared_surname["merged_collision"] += 1
                else:
                    shared_surname["kept_separate"] += 1

    def _with_rate(d: dict[str, int], num_key: str, den_key: str) -> dict[str, Any]:
        den = d[den_key]
        return {**d, "rate_pct": round(100.0 * d[num_key] / den, 2) if den else 0.0}

    out: dict[str, Any] = {
        "honorific_surname_linking": _with_rate(honorific, "linked", "entities"),
        "nickname_short_form_linking": _with_rate(nickname, "linked", "entities"),
        "shared_surname_separation": _with_rate(shared_surname, "kept_separate", "pairs"),
    }

    if scored_cases is not None:
        multi_vals = [
            float(c["coref_recall"])
            for k, c in scored_cases.items()
            if not c["pii_free"] and not c["guard"]["blocked"]
        ]
        out["overall_coref"] = {
            "non_blocked_pii_docs": len(multi_vals),
            "mean_coref_recall_pct": round(100.0 * statistics.mean(multi_vals), 2) if multi_vals else 0.0,
            "total_coref_collisions": sum(int(c["coref_collisions"]) for c in scored_cases.values()),
            "docs_with_collision": sum(1 for c in scored_cases.values() if int(c["coref_collisions"]) > 0),
        }
    return out
