"""Deterministic 4-component Python RL reward verifier (hardened).

Shared identically between offline GRPO rollout scoring and offline evaluation:
1. Zero PII leaks (0.40): token-aligned mention recall + partial-name leak detection
   (PERSON incl. 2-char surnames, COMPANY, ADDRESS) + partial structured-ID leaks
   (IBAN tail, NIF/NIE/CIF/NSS/SSN digit runs, 9-digit phone without country code,
   email local-part) + check-digit structured-ID scanner. Hard gate (x 0) on any
   leaked structured/critical ID or smuggled/invalid placeholder.
2. Referential integrity & coreference consistency (0.25): cluster-level B-cubed F1
   with steep collision penalty whenever distinct gold entities merge onto one
   placeholder (always fails `clean_proxy`).
3. Minimal over-redaction & non-PII preservation (0.20): character + token fidelity
   of non-PII text and alignment-based spurious placeholder penalty. Hard gate (x 0)
   if non-placeholder text length drifts by > 15%.
4. Valid reversible JSON vault (0.15): strict XML+JSON parse (no duplicate keys),
   strict `[ENTITY_TYPE_1..999]` schema, exact bijection, gold entity binding &
   canonical fidelity verification (hard gate on swapped/garbage canonicals), and
   round-trip entity restoration verification via `deanonymize`.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

from proxy.deanonymizer import deanonymize
from proxy.names import fold, name_words
from proxy.parser import (
    ANY_PLACEHOLDER_RE,
    PLACEHOLDER_RE,
    ParsedProxyOutput,
    is_valid_placeholder,
    parse_proxy_output,
)
from proxy.prompts import CRITICAL_ENTITY_TYPES, canonical_proxy_type
from proxy.validators import compact, scan_structured_ids

WEIGHT_LEAK = 0.40
WEIGHT_COREF = 0.25
WEIGHT_PRESERVATION = 0.20
WEIGHT_VAULT = 0.15

MAX_LENGTH_DRIFT = 0.15
CLEAN_PROXY_PRESERVATION_FLOOR = 0.98

_ADDRESS_STOPWORDS = frozenset({
    "calle", "avenida", "avda", "plaza", "paseo", "ronda", "road", "street",
    "avenue", "lane", "way", "wharf", "terrace", "local", "planta", "nave",
})

_STRUCTURED_COMPACT_TYPES = frozenset({
    "TAX_ID", "NIF", "NIE", "CIF", "NSS", "SSN", "IBAN", "BANKACCOUNT", "CARD", "PASSPORT", "BIC", "PLATE", "PHONE",
})

_DIGIT_PARTIAL_TYPES = frozenset({
    "TAX_ID", "NIF", "NIE", "CIF", "NSS", "SSN", "CARD", "PASSPORT",
})

_ALIGN_TOKEN_RE = re.compile(r"[a-z0-9]+|[^\w\s]")

_POSTAL_FOLLOW_TYPES = frozenset({"ZIPCODE", "CITY", "STATE"})
_POSTAL_SEP_CHARS = frozenset(" ,·-/\t()")


def collapse_adjacent_address_mentions(
    source_text: str,
    mentions: list[dict[str, Any]],
    *,
    max_gap_chars: int = 6,
) -> list[dict[str, Any]]:
    """Collapse contiguous ``ADDRESS + {ZIPCODE, CITY, STATE}`` postal lines into one compound ``ADDRESS`` mention.

    Standalone ``CITY``, ``ZIPCODE``, or ``STATE`` mentions (not immediately adjacent to an ``ADDRESS``)
    are never merged and remain strictly independent mentions.
    """
    ordered = sorted(mentions, key=lambda m: (int(m["start"]), int(m["end"])))
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(ordered):
        cur = dict(ordered[i])
        cur_type = canonical_proxy_type(str(cur.get("type", "")))
        if cur_type == "ADDRESS":
            end = int(cur["end"])
            j = i + 1
            while j < len(ordered):
                nxt_type = canonical_proxy_type(str(ordered[j].get("type", "")))
                if nxt_type not in _POSTAL_FOLLOW_TYPES:
                    break
                nxt_start = int(ordered[j]["start"])
                if nxt_start < end:
                    break
                gap = source_text[end:nxt_start]
                if len(gap) <= max_gap_chars and all(c in _POSTAL_SEP_CHARS for c in gap):
                    end = int(ordered[j]["end"])
                    if gap.endswith("(") and end < len(source_text) and source_text[end] == ")":
                        end += 1
                    j += 1
                else:
                    break
            if j > i + 1:
                cur["end"] = end
                cur["text"] = source_text[int(cur["start"]) : end]
                cur["type"] = "ADDRESS"
            out.append(cur)
            i = j
        else:
            out.append(cur)
            i += 1
    return out


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _digits_only(text: str) -> str:
    return re.sub(r"\D", "", text)


def _tokenize_non_pii(text: str) -> list[str]:
    return re.findall(r"[a-z0-9€$£%]+(?:[.,:/\-][a-z0-9]+)*", fold(text))


def _tokenize_for_align(text: str) -> list[str]:
    """Whitespace-insensitive token sequence for robust alignment."""
    return _ALIGN_TOKEN_RE.findall(fold(text))


def _count_boundary_occurrences(haystack_folded: str, needle_folded: str) -> int:
    if not needle_folded:
        return 0
    pattern = r"(?<![a-z0-9])" + re.escape(needle_folded) + r"(?![a-z0-9])"
    return len(re.findall(pattern, haystack_folded))


def _strip_placeholders(text: str) -> str:
    """Strip ONLY valid placeholders so smuggled tokens remain visible to leak checks."""
    return PLACEHOLDER_RE.sub(" ", text)


def _extract_non_pii_source(source_text: str, sorted_mentions: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    pos = 0
    for m in sorted_mentions:
        s, e = int(m["start"]), int(m["end"])
        if s >= pos:
            parts.append(source_text[pos:s])
            parts.append(" ")
            pos = max(pos, e)
    parts.append(source_text[pos:])
    return "".join(parts)


def _align_mentions_to_anonymized(
    source_text: str,
    anonymized: str,
    sorted_mentions: list[dict[str, Any]],
) -> tuple[list[str | None], list[str]]:
    """Token-level SequenceMatcher alignment between source mentions and emitted placeholders.

    Whitespace-insensitive and punctuation-tolerant: collapsing OCR double spaces,
    fixing `` : `` -> ``: ``, or deleting a non-PII character never shifts or slices
    a placeholder token.

    Returns:
        (assigned_placeholders_per_mention, spurious_placeholders_on_non_pii)
    """
    n = len(sorted_mentions)

    # Build source token list with atomic sentinel "\x00G{i}" for each gold mention.
    src_tokens: list[str] = []
    pos = 0
    for i, m in enumerate(sorted_mentions):
        s, e = int(m["start"]), int(m["end"])
        if s > pos:
            src_tokens.extend(_tokenize_for_align(source_text[pos:s]))
        src_tokens.append(f"\x00G{i}")
        pos = max(pos, e)
    if pos < len(source_text):
        src_tokens.extend(_tokenize_for_align(source_text[pos:]))

    # Build anonymized token list with atomic token "\x00P{placeholder}" for every bracket placeholder.
    anon_tokens: list[str] = []
    apos = 0
    for pm in ANY_PLACEHOLDER_RE.finditer(anonymized):
        if pm.start() > apos:
            anon_tokens.extend(_tokenize_for_align(anonymized[apos : pm.start()]))
        anon_tokens.append(f"\x00P{pm.group(0)}")
        apos = pm.end()
    if apos < len(anonymized):
        anon_tokens.extend(_tokenize_for_align(anonymized[apos:]))

    assigned: list[str | None] = [None] * n
    spurious: list[str] = []

    sm = SequenceMatcher(None, src_tokens, anon_tokens, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            for t in anon_tokens[j1:j2]:
                if t.startswith("\x00P"):
                    spurious.append(t[2:])
            continue
        if tag == "delete":
            continue
        # tag == "replace"
        g_list = [int(t[2:]) for t in src_tokens[i1:i2] if t.startswith("\x00G")]
        p_list = [t[2:] for t in anon_tokens[j1:j2] if t.startswith("\x00P")]

        if not g_list:
            spurious.extend(p_list)
            continue
        if not p_list:
            continue

        if len(g_list) == len(p_list):
            for gi, ph in zip(g_list, p_list):
                assigned[gi] = ph
        elif len(p_list) > len(g_list):
            # Assign best matching placeholder for each gold mention (preserving monotonic order)
            used_p: set[int] = set()
            p_cursor = 0
            for idx_g, gi in enumerate(g_list):
                remaining_g = len(g_list) - idx_g - 1
                max_p = len(p_list) - remaining_g
                gold_t = canonical_proxy_type(str(sorted_mentions[gi].get("type", "")))
                picked_idx = None
                for pi in range(p_cursor, max_p):
                    pm = ANY_PLACEHOLDER_RE.fullmatch(p_list[pi])
                    if pm and canonical_proxy_type(pm.group(1)) == gold_t:
                        picked_idx = pi
                        break
                if picked_idx is None:
                    picked_idx = p_cursor
                assigned[gi] = p_list[picked_idx]
                used_p.add(picked_idx)
                p_cursor = picked_idx + 1
            for pi, ph in enumerate(p_list):
                if pi not in used_p:
                    spurious.append(ph)
        else:
            # More gold mentions than predicted placeholders inside this replace span.
            g_cursor = 0
            for idx_p, ph in enumerate(p_list):
                remaining_p = len(p_list) - idx_p - 1
                max_g = len(g_list) - remaining_p
                pm = ANY_PLACEHOLDER_RE.fullmatch(ph)
                pred_t = canonical_proxy_type(pm.group(1)) if pm else ""
                picked_g = None
                for gi_pos in range(g_cursor, max_g):
                    gold_t = canonical_proxy_type(str(sorted_mentions[g_list[gi_pos]].get("type", "")))
                    if gold_t == pred_t:
                        picked_g = gi_pos
                        break
                if picked_g is None:
                    picked_g = g_cursor
                assigned[g_list[picked_g]] = ph
                g_cursor = picked_g + 1

    return assigned, spurious


def _is_type_mismatch(mention: dict[str, Any], placeholder: str) -> bool:
    """Return True when ``placeholder``'s type differs from the gold mention's type.

    SSN and TAX_ID count as one type: a US SSN is a taxpayer ID, so either label is right.
    """
    match = ANY_PLACEHOLDER_RE.fullmatch(placeholder)
    if not match:
        return False
    types = {canonical_proxy_type(match.group(1)), canonical_proxy_type(str(mention.get("type", "")))}
    return len(types) > 1 and types != {"SSN", "TAX_ID"}


def _bcubed_coref(
    sorted_mentions: list[dict[str, Any]],
    predicted_placeholders: list[str | None],
) -> tuple[float, float, float, int]:
    """Compute cluster-level B-cubed Precision, Recall, penalized F1, and collision count.

    Any predicted placeholder assigned to >= 2 distinct gold entities is a cross-entity
    collision ("who owes whom" failure) and triggers a steep multiplicative penalty.
    """
    n = len(sorted_mentions)
    if n == 0:
        return 1.0, 1.0, 1.0, 0

    gold_clusters: dict[str, set[int]] = {}
    pred_clusters: dict[str, set[int]] = {}
    pred_to_gold_entities: dict[str, set[str]] = {}

    for idx, (m, pred) in enumerate(zip(sorted_mentions, predicted_placeholders)):
        gid = str(m["entity_id"])
        gold_clusters.setdefault(gid, set()).add(idx)
        if pred is not None:
            pred_clusters.setdefault(pred, set()).add(idx)
            pred_to_gold_entities.setdefault(pred, set()).add(gid)

    collision_count = sum(1 for gids in pred_to_gold_entities.values() if len(gids) > 1)

    prec_sum = 0.0
    rec_sum = 0.0
    for idx, (m, pred) in enumerate(zip(sorted_mentions, predicted_placeholders)):
        if pred is None:
            continue
        gid = str(m["entity_id"])
        g_set = gold_clusters[gid]
        p_set = pred_clusters[pred]
        overlap = len(g_set & p_set)
        p_i = overlap / len(p_set)
        r_i = overlap / len(g_set)

        if _is_type_mismatch(m, pred):
            p_i *= 0.5

        prec_sum += p_i
        rec_sum += r_i

    precision = prec_sum / n
    recall = rec_sum / n
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    if collision_count > 0:
        f1 = min(f1, 0.5) * (0.4 ** collision_count)

    return precision, recall, f1, collision_count


def _token_multiset_f1(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    if not ref_tokens and not hyp_tokens:
        return 1.0
    if not ref_tokens or not hyp_tokens:
        return 0.0
    rc = Counter(ref_tokens)
    hc = Counter(hyp_tokens)
    overlap = sum((rc & hc).values())
    if overlap == 0:
        return 0.0
    p = overlap / sum(hc.values())
    r = overlap / sum(rc.values())
    return 2.0 * p * r / (p + r)


def _check_partial_structured_leak(
    mtext: str,
    mtype: str,
    anon_folded: str,
    non_pii_source_folded: str,
    anon_digits: str,
    non_pii_digits: str,
) -> bool:
    """Detect partial structured PII leaks (IBAN tail, phone w/o +34, email local-part, ID digits)."""
    if mtype in ("IBAN", "BANKACCOUNT"):
        digits = _digits_only(mtext)
        # Check last 8 and last 10 digits (e.g. account tail appended after [IBAN_1])
        for tail_len in (10, 8):
            if len(digits) >= tail_len:
                tail = digits[-tail_len:]
                if anon_digits.count(tail) > non_pii_digits.count(tail):
                    return True
        return False

    if mtype == "PHONE":
        digits = _digits_only(mtext)
        sub = digits[-9:] if len(digits) >= 9 else digits
        if len(sub) >= 7 and anon_digits.count(sub) > non_pii_digits.count(sub):
            return True
        return False

    if mtype == "EMAIL":
        if "@" in mtext:
            local = fold(mtext.split("@", 1)[0].strip())
            if len(local) >= 4:
                if _count_boundary_occurrences(anon_folded, local) > _count_boundary_occurrences(non_pii_source_folded, local):
                    return True
        return False

    if mtype in _DIGIT_PARTIAL_TYPES:
        # Check any contiguous >=6-digit run inside the compacted ID (e.g. NIE digits without check letter)
        c = compact(mtext)
        for run in re.findall(r"\d{6,}", c):
            if anon_digits.count(run) > non_pii_digits.count(run):
                return True
        all_d = _digits_only(mtext)
        if len(all_d) >= 6 and anon_digits.count(all_d) > non_pii_digits.count(all_d):
            return True
        return False

    return False


def _evaluate_vault_bindings(
    sorted_mentions: list[dict[str, Any]],
    assigned_placeholders: list[str | None],
    vault: dict[str, dict[str, Any]],
    restored_text: str,
) -> tuple[float, list[str], bool]:
    """Verify that vault canonicals match the true gold entities (rejecting swaps/garbage/truncation).

    Returns:
        (binding_score in [0, 1], binding_errors, severe_mismatch_hard_gate)
    """
    if not sorted_mentions:
        return 1.0, [], False

    # Build gold entity clusters: canonical reference = longest surface form in source.
    clusters: dict[str, list[dict[str, Any]]] = {}
    for m in sorted_mentions:
        clusters.setdefault(str(m["entity_id"]), []).append(m)

    cluster_meta: dict[str, tuple[str, set[str], str]] = {}
    for eid, clist in clusters.items():
        texts = [str(x["text"]).strip() for x in clist if str(x["text"]).strip()]
        canon_ref = max(texts, key=len) if texts else ""
        etype = canonical_proxy_type(str(clist[0].get("type", "")))
        cluster_meta[eid] = (canon_ref, {fold(t) for t in texts}, etype)

    restored_folded = fold(restored_text)
    restored_compact = compact(restored_text)

    checked = 0
    matched = 0
    errors: list[str] = []
    severe_mismatch = False

    # Track per (placeholder, entity_id) to avoid duplicating identical error messages.
    seen_pairs: set[tuple[str, str]] = set()
    for m, ph in zip(sorted_mentions, assigned_placeholders):
        eid = str(m["entity_id"])
        if ph is None or ph not in vault:
            checked += 1
            errors.append(f"unbound_entity:{eid}")
            continue

        pair = (ph, eid)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        checked += 1

        entry = vault[ph]
        if not isinstance(entry, dict):
            severe_mismatch = True
            errors.append(f"non_dict_entry:{ph}")
            continue

        v_canon = str(entry.get("canonical", "")).strip()
        v_canon_folded = fold(v_canon)
        gold_ref, gold_folded_set, gold_type = cluster_meta[eid]
        gold_ref_folded = fold(gold_ref)

        is_ok = False
        sim = 0.0
        if gold_type in _STRUCTURED_COMPACT_TYPES:
            vc = compact(v_canon)
            gc = compact(gold_ref)
            is_ok = bool(vc) and (vc == gc or any(vc == compact(t) for t in [str(x["text"]) for x in clusters[eid]]))
            sim = 1.0 if is_ok else SequenceMatcher(None, vc, gc).ratio()
        elif gold_type == "EMAIL":
            is_ok = v_canon_folded == gold_ref_folded
            sim = 1.0 if is_ok else SequenceMatcher(None, v_canon_folded, gold_ref_folded).ratio()
        else:
            sim = SequenceMatcher(None, v_canon_folded, gold_ref_folded).ratio()
            exact_full = v_canon_folded == gold_ref_folded
            valid_cluster_form = (
                v_canon_folded in gold_folded_set
                and len(v_canon_folded) >= 0.75 * len(gold_ref_folded)
            )
            is_ok = exact_full or valid_cluster_form or sim >= 0.85

        # Also verify restored text actually contains this entity's canonical/mention after deanonymize.
        rt_ok = True
        if is_ok:
            if gold_type in _STRUCTURED_COMPACT_TYPES:
                rt_ok = compact(gold_ref) in restored_compact
            else:
                restored_norm = _collapse_ws(restored_folded)
                gold_ref_norm = _collapse_ws(gold_ref_folded)
                rt_ok = gold_ref_norm in restored_norm or any(
                    _collapse_ws(t) in restored_norm for t in gold_folded_set if len(t) >= 4
                )

        if is_ok and rt_ok:
            matched += 1
        else:
            errors.append(f"vault_mismatch:{ph}:got={v_canon!r}:expected={gold_ref!r}")
            # Severe mismatch: swapped entity or garbage canonical (< 0.50 similarity to gold entity)
            if sim < 0.50:
                severe_mismatch = True

    score = matched / max(checked, 1)
    return score, errors, severe_mismatch


@dataclass
class RewardBreakdown:
    total_reward: float
    leak_score: float
    coref_score: float
    preservation_score: float
    vault_score: float
    coref_precision: float = 0.0
    coref_recall: float = 0.0
    coref_collisions: int = 0
    type_mismatch_count: int = 0
    non_pii_length_drift: float = 0.0
    spurious_placeholder_count: int = 0
    vault_binding_score: float = 0.0
    hard_gate_triggered: bool = False
    hard_gate_reasons: list[str] = field(default_factory=list)
    leaked_mentions: list[str] = field(default_factory=list)
    # The subset of ``leaked_mentions`` whose text is still readable in the anonymized text.
    visible_leaked_mentions: list[str] = field(default_factory=list)
    leaked_structured_ids: list[str] = field(default_factory=list)
    vault_binding_errors: list[str] = field(default_factory=list)
    valid_xml: bool = False
    valid_json: bool = False
    is_bijection: bool = False
    roundtrip_clean: bool = False
    clean_proxy: bool = False
    parse_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_proxy_output(
    source_text: str,
    model_output: str,
    gold_mentions: list[dict[str, Any]],
    *,
    address_granularity: Literal["strict", "compound"] = "strict",
) -> RewardBreakdown:
    """Score a privacy-proxy completion deterministically in ``[0.0, 1.0]``.

    Args:
        address_granularity:
            - ``"strict"`` (default): score ``gold_mentions`` verbatim as provided.
            - ``"compound"``: collapse contiguous ``ADDRESS + {ZIPCODE, CITY, STATE}``
              clusters into one compound ``ADDRESS`` mention (preserving standalone
              ``CITY``/``ZIPCODE``/``STATE`` mentions strictly).
    """
    if address_granularity not in ("strict", "compound"):
        raise ValueError(f"Unsupported address_granularity={address_granularity!r}; expected 'strict' or 'compound'.")
    parsed: ParsedProxyOutput = parse_proxy_output(model_output)

    # Hard gate on unparseable XML/JSON immediately.
    if not parsed.valid_xml or not parsed.valid_json:
        reasons = ["malformed_xml_or_json"] + list(parsed.errors)
        return RewardBreakdown(
            total_reward=0.0,
            leak_score=0.0,
            coref_score=0.0,
            preservation_score=0.0,
            vault_score=0.0,
            hard_gate_triggered=True,
            hard_gate_reasons=reasons,
            valid_xml=parsed.valid_xml,
            valid_json=parsed.valid_json,
            is_bijection=False,
            roundtrip_clean=False,
            clean_proxy=False,
            parse_errors=list(parsed.errors),
        )

    effective_mentions = (
        collapse_adjacent_address_mentions(source_text, gold_mentions)
        if address_granularity == "compound"
        else gold_mentions
    )
    sorted_mentions = sorted(effective_mentions, key=lambda m: (int(m["start"]), int(m["end"])))
    anon = parsed.anonymized
    anon_no_ph = _strip_placeholders(anon)
    anon_folded = fold(anon_no_ph)
    anon_compact = compact(anon_no_ph)
    anon_digits = _digits_only(anon_no_ph)

    non_pii_source = _extract_non_pii_source(source_text, sorted_mentions)
    non_pii_source_folded = fold(non_pii_source)
    non_pii_source_compact = compact(non_pii_source)
    non_pii_digits = _digits_only(non_pii_source)

    # Robust token-level SequenceMatcher alignment (C1 fix).
    assigned_placeholders, spurious_placeholders = _align_mentions_to_anonymized(
        source_text, anon, sorted_mentions
    )

    hard_gate_reasons: list[str] = []

    # ------------------------------------------------------------------
    # H5: Strict placeholder schema gate (blocks [NIE_6573144], [BENALI_1], [PERSON_1234])
    # ------------------------------------------------------------------
    invalid_keys = [k for k in parsed.vault_keys if not is_valid_placeholder(k)]
    invalid_tokens = list(dict.fromkeys(parsed.invalid_placeholders_in_text + invalid_keys))
    if invalid_tokens:
        hard_gate_reasons.append(f"invalid_placeholder_token:{','.join(invalid_tokens[:4])}")

    # ------------------------------------------------------------------
    # 1. Zero PII Leaks (0.40) + Hard Gate on structured/critical leaks
    # ------------------------------------------------------------------
    structured_hits = scan_structured_ids(anon)
    leaked_structured_ids: list[str] = []
    for hit in structured_hits:
        if compact(hit.value) not in non_pii_source_compact or any(
            compact(hit.value) == compact(str(m["text"])) for m in sorted_mentions
        ):
            leaked_structured_ids.append(f"{hit.id_type}:{hit.value}")

    if leaked_structured_ids:
        hard_gate_reasons.append(f"leaked_structured_ids:{','.join(leaked_structured_ids)}")

    leaked_mentions: list[str] = []
    visible_leaked_mentions: list[str] = []
    critical_leak = False

    for m, pred_ph in zip(sorted_mentions, assigned_placeholders):
        mtext = str(m["text"])
        mtype = canonical_proxy_type(str(m.get("type", "")))
        is_critical = bool(m.get("critical", mtype in CRITICAL_ENTITY_TYPES))

        # Check 1a: exact mention was not replaced by any valid placeholder (left in clear, dropped or merged).
        unreplaced = pred_ph is None or not is_valid_placeholder(pred_ph)

        # Checks 1b-1e: the mention's text is still readable in the anonymized text.
        leaked = False
        # Check 1b: full mention string still appears in anonymized text beyond non-PII occurrences.
        m_folded = fold(mtext)
        allowed = _count_boundary_occurrences(non_pii_source_folded, m_folded)
        observed = _count_boundary_occurrences(anon_folded, m_folded)
        if observed > allowed:
            leaked = True

        # Check 1c: compact alphanumeric check for structured IDs / emails / phones.
        if not leaked and mtype in _STRUCTURED_COMPACT_TYPES:
            mc = compact(mtext)
            if len(mc) >= 6 and mc in anon_compact and mc not in non_pii_source_compact:
                leaked = True
        elif not leaked and mtype == "EMAIL":
            if mtext.lower() in anon_no_ph.lower() and mtext.lower() not in non_pii_source.lower():
                leaked = True

        # Check 1d (H5): partial structured-ID leaks (IBAN tail, phone w/o +34, email local-part, ID digits).
        if not leaked and (mtype in _STRUCTURED_COMPACT_TYPES or mtype == "EMAIL"):
            if _check_partial_structured_leak(
                mtext, mtype, anon_folded, non_pii_source_folded, anon_digits, non_pii_digits
            ):
                leaked = True

        # Check 1e: partial-token leaks for PERSON (incl. 2-char surnames), COMPANY, and ADDRESS.
        if not leaked and mtype == "PERSON":
            for tok in name_words(mtext, "PERSON"):
                if _count_boundary_occurrences(anon_folded, tok) > _count_boundary_occurrences(non_pii_source_folded, tok):
                    leaked = True
                    break
        elif not leaked and mtype == "COMPANY":
            for tok in name_words(mtext, "COMPANY"):
                if _count_boundary_occurrences(anon_folded, tok) > _count_boundary_occurrences(non_pii_source_folded, tok):
                    leaked = True
                    break
        elif not leaked and mtype == "ADDRESS":
            raw_tokens = re.findall(r"[a-z]{4,}", fold(mtext))
            addr_tokens = [t for t in raw_tokens if t not in _ADDRESS_STOPWORDS]
            for tok in addr_tokens:
                if _count_boundary_occurrences(anon_folded, tok) > _count_boundary_occurrences(non_pii_source_folded, tok):
                    leaked = True
                    break

        if leaked:
            visible_leaked_mentions.append(f"{mtype}:{mtext}")
        if leaked or unreplaced:
            leaked_mentions.append(f"{mtype}:{mtext}")
            if is_critical:
                critical_leak = True

    if critical_leak:
        hard_gate_reasons.append("leaked_critical_identifier")

    if len(sorted_mentions) == 0:
        leak_score = 0.0 if leaked_structured_ids else 1.0
    else:
        leak_score = max(0.0, 1.0 - (len(leaked_mentions) / len(sorted_mentions)))
        if leaked_structured_ids:
            leak_score = min(leak_score, 0.0)

    # ------------------------------------------------------------------
    # 2. Coreference Consistency (0.25) — Cluster-level B-cubed F1 + Collision Penalty
    # ------------------------------------------------------------------
    all_pred_placeholder_occurrences = ANY_PLACEHOLDER_RE.findall(anon)
    coref_collisions = 0
    if len(sorted_mentions) == 0:
        if len(all_pred_placeholder_occurrences) == 0:
            coref_p = coref_r = coref_score = 1.0
        else:
            coref_p = coref_r = coref_score = 0.0
    else:
        coref_p, coref_r, coref_score, coref_collisions = _bcubed_coref(
            sorted_mentions, assigned_placeholders
        )
    type_mismatch_count = sum(
        1 for m, ph in zip(sorted_mentions, assigned_placeholders) if ph is not None and _is_type_mismatch(m, ph)
    )

    # ------------------------------------------------------------------
    # 3. Non-PII Preservation & Minimal Over-Redaction (0.20)
    # ------------------------------------------------------------------
    gold_non_pii_norm = _collapse_ws(non_pii_source)
    pred_non_pii_norm = _collapse_ws(anon_no_ph)

    length_drift = abs(len(pred_non_pii_norm) - len(gold_non_pii_norm)) / max(len(gold_non_pii_norm), 1)
    if length_drift > MAX_LENGTH_DRIFT:
        hard_gate_reasons.append(f"non_pii_length_drift:{length_drift:.3f}")

    char_sim = SequenceMatcher(None, gold_non_pii_norm, pred_non_pii_norm).ratio()
    tok_f1 = _token_multiset_f1(
        _tokenize_non_pii(gold_non_pii_norm),
        _tokenize_non_pii(pred_non_pii_norm),
    )
    spurious_count = len(spurious_placeholders)
    preservation_score = max(0.0, min(1.0, (0.5 * char_sim + 0.5 * tok_f1) - 0.15 * spurious_count))

    # ------------------------------------------------------------------
    # 4. Valid Reversible JSON Vault (0.15) + Gold Entity Binding Check (C2)
    # ------------------------------------------------------------------
    if parsed.missing_in_vault:
        hard_gate_reasons.append(f"missing_vault_keys:{','.join(parsed.missing_in_vault)}")

    rt_result = deanonymize(anon, parsed.vault)
    roundtrip_clean = rt_result.clean

    schema_ok = 1.0 if not parsed.schema_errors else 0.0
    if not parsed.vault and not parsed.placeholders_in_text and not parsed.invalid_placeholders_in_text:
        bijection_sub = 1.0 if not sorted_mentions else 0.0
    else:
        total_keys = max(len(parsed.vault_keys), 1)
        bijection_sub = (
            max(0.0, 1.0 - (len(parsed.unused_in_text) / total_keys))
            if not parsed.missing_in_vault
            else 0.0
        )

    vault_binding_score, vault_binding_errors, severe_vault_mismatch = _evaluate_vault_bindings(
        sorted_mentions, assigned_placeholders, parsed.vault, rt_result.text
    )
    if severe_vault_mismatch:
        hard_gate_reasons.append(f"vault_canonical_mismatch:{vault_binding_errors[0]}")

    roundtrip_sub = 1.0 if roundtrip_clean else 0.0
    vault_score = (
        0.20 * schema_ok
        + 0.20 * bijection_sub
        + 0.40 * vault_binding_score
        + 0.20 * roundtrip_sub
    )

    # ------------------------------------------------------------------
    # Combine & Hard Gates
    # ------------------------------------------------------------------
    raw_total = (
        WEIGHT_LEAK * leak_score
        + WEIGHT_COREF * coref_score
        + WEIGHT_PRESERVATION * preservation_score
        + WEIGHT_VAULT * vault_score
    )

    hard_gate_triggered = bool(hard_gate_reasons)
    if hard_gate_triggered:
        total_reward = 0.0
    elif parsed.schema_errors:
        total_reward = min(0.10, round(raw_total, 6))
    else:
        total_reward = round(max(0.0, min(1.0, raw_total)), 6)

    clean_proxy = (
        not hard_gate_triggered
        and not leaked_mentions
        and not leaked_structured_ids
        and not vault_binding_errors
        and coref_collisions == 0
        and abs(coref_score - 1.0) < 1e-9
        and preservation_score >= CLEAN_PROXY_PRESERVATION_FLOOR
        and parsed.is_valid
        and roundtrip_clean
        and spurious_count == 0
    )

    return RewardBreakdown(
        total_reward=total_reward,
        leak_score=round(leak_score, 6),
        coref_score=round(coref_score, 6),
        preservation_score=round(preservation_score, 6),
        vault_score=round(vault_score, 6),
        coref_precision=round(coref_p, 6),
        coref_recall=round(coref_r, 6),
        coref_collisions=coref_collisions,
        type_mismatch_count=type_mismatch_count,
        non_pii_length_drift=round(length_drift, 6),
        spurious_placeholder_count=spurious_count,
        vault_binding_score=round(vault_binding_score, 6),
        hard_gate_triggered=hard_gate_triggered,
        hard_gate_reasons=hard_gate_reasons,
        leaked_mentions=leaked_mentions,
        visible_leaked_mentions=visible_leaked_mentions,
        leaked_structured_ids=leaked_structured_ids,
        vault_binding_errors=vault_binding_errors,
        valid_xml=parsed.valid_xml,
        valid_json=parsed.valid_json,
        is_bijection=parsed.is_bijection,
        roundtrip_clean=roundtrip_clean,
        clean_proxy=clean_proxy,
        parse_errors=list(parsed.errors) + list(parsed.schema_errors),
    )
