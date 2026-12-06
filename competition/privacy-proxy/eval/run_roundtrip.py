#!/usr/bin/env python3
"""End-to-end Round-Trip Utility Evaluator for Local Round-Trip Privacy Proxy.

Measures the headline product claim (PLAN §5):
  1. Run local proxy (or baseline / precomputed predictions) on each item.
  2. Verify outbound zero-leak via deterministic `score_proxy_output`.
  3. Query a closed frontier LLM (OpenRouter / Mistral / OpenAI / Nebius, or `--mock`)
     on BOTH:
       - the raw prompt (oracle ceiling), and
       - the anonymized prompt (blocked if outbound leak unless `--allow-leaked-outbound`).
  4. Restore the anonymized frontier reply locally via `proxy.deanonymizer.deanonymize`.
  5. Score equivalence of the restored reply vs. the raw-prompt frontier oracle:
       - Deterministic entity-slot recall + non-PII numeric/code fact recall + token F1
         (penalized for stray/unmapped placeholders).
       - Optional frontier LLM judge rubric (0-100%) via `--judge <provider|mock>`.

Zero network calls in `--dry-run` or `--mock` mode:
    python3 competition/privacy-proxy/eval/run_roundtrip.py --baseline mock --dry-run --limit 20
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datagen.generate_unstructured import PROVIDERS, ProviderConfig, call_openai_compatible
from eval.run import (
    DEFAULT_SLICES,
    _build_predictor,
    load_eval_slices,
    load_jsonl,
)
from proxy.deanonymizer import _MANGLED_PLACEHOLDER_RE, deanonymize
from proxy.grounding import prepare_proxy_output
from proxy.names import name_words
from proxy.parser import ANY_PLACEHOLDER_RE, PLACEHOLDER_RE, extract_placeholders, parse_proxy_output
from proxy.prompts import normalize_entity_type
from proxy.validators import EMAIL_RE, PHONE_RE, compact, scan_structured_ids
from reward.scorer import (
    _ADDRESS_STOPWORDS,
    _STRUCTURED_COMPACT_TYPES,
    _check_partial_structured_leak,
    _count_boundary_occurrences,
    _digits_only,
    _extract_non_pii_source,
    score_proxy_output,
)

_FRONTIER_SYSTEM_PROMPT = (
    "Answer the user's request concisely and accurately in plain text. "
    "If the prompt contains typed placeholders such as [PERSON_1], [COMPANY_1], or [IBAN_1], "
    "preserve every placeholder verbatim without altering brackets, casing, or indices."
)

_JUDGE_SYSTEM_PROMPT = (
    "You are evaluating a privacy-preserving round-trip proxy. Compare the ORACLE reply "
    "(generated from the raw prompt) with the RESTORED reply (generated from an anonymized "
    "prompt and locally de-anonymized). Score task equivalence from 0 to 100 based on "
    "correct entities, amounts, dates, actions, and natural language quality. "
    "Return STRICT JSON: {\"score\": <0-100 integer>, \"reason\": \"<short reason>\"}."
)

# Non-PII business facts: amounts, dates, invoice/order/SKU codes, law references.
_FACT_TOKEN_RE = re.compile(
    r"(?:"
    r"\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?\s*(?:€|EUR|USD|\$|%)"
    r"|(?:FAC|INV|PED|PO|SKU|ART|EXP|REF)[\-\s#]?[A-Z0-9\-/]{3,}"
    r"|#\d{4}[\-/]\d+"
    r"|\b\d{2}[/\-]\d{2}[/\-]\d{4}\b"
    r"|\b(?:Ley|Art\.?|RGPD|GDPR|SOC2)\s*[0-9A-Za-z/.\-]+"
    r")",
    re.IGNORECASE,
)


def _fold(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _word_tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", _fold(s))


def _token_f1(ref: str, hyp: str) -> float:
    ref_toks = _word_tokens(ref)
    hyp_toks = _word_tokens(hyp)
    if not ref_toks and not hyp_toks:
        return 1.0
    if not ref_toks or not hyp_toks:
        return 0.0
    c_ref = Counter(ref_toks)
    c_hyp = Counter(hyp_toks)
    overlap = sum((c_ref & c_hyp).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(hyp_toks)
    rec = overlap / len(ref_toks)
    return (2.0 * prec * rec) / (prec + rec)


def _mock_frontier_answer(prompt_text: str) -> str:
    """Deterministic local frontier simulator echoing key facts and placeholders/entities."""
    phs = extract_placeholders(prompt_text)
    facts = list(dict.fromkeys(m.group(0).strip() for m in _FACT_TOKEN_RE.finditer(prompt_text)))[:4]
    first_line = prompt_text.strip().splitlines()[0][:140] if prompt_text.strip() else ""
    parts = [f"Confirmed action ({first_line})."]
    if phs:
        parts.append("Entities: " + ", ".join(phs) + ".")
    if facts:
        parts.append("Key figures/references: " + "; ".join(facts) + ".")
    return " ".join(parts)


def _mock_raw_oracle_answer(row: dict[str, Any]) -> str:
    """Deterministic oracle reply matching `_mock_frontier_answer` after exact gold restoration."""
    anon_mock = _mock_frontier_answer(row["anonymized"])
    return deanonymize(anon_mock, row["vault"]).text


def _call_frontier(
    *,
    provider_name: str,
    model: str | None,
    prompt_text: str,
) -> tuple[str, str | None]:
    if provider_name not in PROVIDERS:
        raise ValueError(f"Unsupported frontier provider {provider_name!r}; expected mock or {sorted(PROVIDERS)}")
    prov = PROVIDERS[provider_name]
    api_key = os.environ.get(prov.env_var, "").strip()
    if not api_key:
        raise RuntimeError(f"Frontier provider '{provider_name}' requires {prov.env_var} in environment.")
    use_model = model or prov.default_model
    try:
        reply = call_openai_compatible(
            provider=prov,
            model=use_model,
            api_key=api_key,
            messages=[
                {"role": "system", "content": _FRONTIER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
            temperature=0.0,
            max_tokens=1024,
            json_mode=False,
        )
        return reply, None
    except Exception as exc:
        return "", f"frontier_api_error:{type(exc).__name__}:{exc}"


def score_reply_equivalence(
    *,
    raw_oracle_reply: str,
    restored_reply: str,
    gold_vault: dict[str, dict[str, Any]],
    stray_placeholders: list[str],
    unmapped_placeholders: list[str],
) -> dict[str, float]:
    """Deterministically score equivalence between restored reply and raw-prompt oracle reply."""
    if not restored_reply.strip():
        return {
            "entity_slot_recall": 0.0,
            "non_pii_fact_recall": 0.0,
            "token_f1": 0.0,
            "equivalence": 0.0,
        }

    oracle_folded = _fold(raw_oracle_reply)
    restored_folded = _fold(restored_reply)
    oracle_compact = compact(raw_oracle_reply)
    restored_compact = compact(restored_reply)

    # 1. Entity slot recall: for each gold entity mentioned in the oracle reply, check recovery in restored reply.
    oracle_entities = 0
    matched_entities = 0
    for entry in gold_vault.values():
        canon = str(entry.get("canonical", "")).strip()
        if not canon:
            continue
        etype = str(entry.get("type", "")).upper()
        if etype in ("TAX_ID", "NIF", "NIE", "CIF", "NSS", "SSN", "IBAN", "BANKACCOUNT", "CARD", "PHONE"):
            c = compact(canon)
            if c and c in oracle_compact:
                oracle_entities += 1
                if c in restored_compact:
                    matched_entities += 1
        else:
            cf = _fold(canon)
            if cf and cf in oracle_folded:
                oracle_entities += 1
                if cf in restored_folded:
                    matched_entities += 1

    entity_slot_recall = (matched_entities / oracle_entities) if oracle_entities > 0 else 1.0

    # 2. Non-PII business fact recall (amounts, dates, invoice/order codes, legal citations).
    oracle_facts = list(dict.fromkeys(_fold(m.group(0).strip()) for m in _FACT_TOKEN_RE.finditer(raw_oracle_reply)))
    if oracle_facts:
        matched_facts = sum(1 for f in oracle_facts if f in restored_folded)
        non_pii_fact_recall = matched_facts / len(oracle_facts)
    else:
        non_pii_fact_recall = 1.0

    # 3. Lexical token F1.
    tok_f1 = _token_f1(raw_oracle_reply, restored_reply)

    equiv = 0.40 * entity_slot_recall + 0.30 * non_pii_fact_recall + 0.30 * tok_f1
    if stray_placeholders or unmapped_placeholders:
        equiv *= 0.5

    return {
        "entity_slot_recall": round(entity_slot_recall, 4),
        "non_pii_fact_recall": round(non_pii_fact_recall, 4),
        "token_f1": round(tok_f1, 4),
        "equivalence": round(max(0.0, min(1.0, equiv)), 4),
    }


def _score_with_judge(
    *,
    judge: str,
    judge_model: str | None,
    source_text: str,
    raw_oracle_reply: str,
    restored_reply: str,
    det_equiv: float,
) -> tuple[float | None, str | None]:
    if judge == "none":
        return None, None
    if judge == "mock":
        return round(det_equiv, 4), "mock_judge"
    prov = PROVIDERS[judge]
    api_key = os.environ.get(prov.env_var, "").strip()
    if not api_key:
        raise RuntimeError(f"--judge {judge} requires {prov.env_var} in environment.")
    use_model = judge_model or prov.default_model
    user_msg = (
        f"USER REQUEST & DOCUMENT (raw):\n{source_text}\n\n"
        f"ORACLE REPLY (from raw prompt):\n{raw_oracle_reply}\n\n"
        f"RESTORED REPLY (from anonymized prompt + local vault):\n{restored_reply}"
    )
    try:
        raw = call_openai_compatible(
            provider=prov,
            model=use_model,
            api_key=api_key,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=256,
            json_mode=True,
        )
        parsed = json.loads(raw)
        score = max(0.0, min(100.0, float(parsed["score"]))) / 100.0
        return round(score, 4), str(parsed.get("reason", ""))
    except Exception as exc:
        return None, f"judge_error:{type(exc).__name__}:{exc}"


def evaluate_roundtrip(
    *,
    rows: list[dict[str, Any]],
    predictions_by_id: dict[str, str],
    frontier: str = "mock",
    frontier_model: str | None = None,
    judge: str = "none",
    judge_model: str | None = None,
    allow_leaked_outbound: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run end-to-end round-trip evaluation across `rows` and return `(summary, details)`."""
    details: list[dict[str, Any]] = []

    for row in rows:
        item_id = str(row["id"])
        model_out = prepare_proxy_output(row["source_text"], predictions_by_id[item_id])
        bd = score_proxy_output(row["source_text"], model_out, row["mentions"])
        parsed = parse_proxy_output(model_out)
        outbound_zero_leak = not bd.leaked_mentions and not bd.leaked_structured_ids
        vault_valid = parsed.valid_xml and parsed.valid_json and parsed.is_bijection and not parsed.errors

        if frontier == "mock":
            raw_oracle = _mock_raw_oracle_answer(row)
            oracle_err = None
        else:
            raw_oracle, oracle_err = _call_frontier(
                provider_name=frontier,
                model=frontier_model,
                prompt_text=row["source_text"],
            )

        blocked_due_to_leak = False
        anon_err: str | None = None
        anon_reply = ""
        restored_reply = ""
        stray: list[str] = []
        unmapped: list[str] = []
        rt_clean = False

        if not parsed.is_valid:
            anon_err = "invalid_proxy_output"
        elif frontier != "mock" and not outbound_zero_leak and not allow_leaked_outbound:
            blocked_due_to_leak = True
            anon_err = "blocked_leaked_outbound_prompt"
        else:
            if frontier == "mock":
                anon_reply = _mock_frontier_answer(parsed.anonymized)
            else:
                anon_reply, anon_err = _call_frontier(
                    provider_name=frontier,
                    model=frontier_model,
                    prompt_text=parsed.anonymized,
                )
            if anon_reply:
                rt = deanonymize(anon_reply, parsed.vault)
                restored_reply = rt.text
                stray = rt.stray_placeholders
                unmapped = rt.unmapped_placeholders
                rt_clean = rt.clean

        eq = score_reply_equivalence(
            raw_oracle_reply=raw_oracle,
            restored_reply=restored_reply,
            gold_vault=row["vault"],
            stray_placeholders=stray,
            unmapped_placeholders=unmapped,
        )
        judge_score, judge_note = _score_with_judge(
            judge=judge,
            judge_model=judge_model,
            source_text=row["source_text"],
            raw_oracle_reply=raw_oracle,
            restored_reply=restored_reply,
            det_equiv=eq["equivalence"],
        )

        details.append({
            "id": item_id,
            "slice": row.get("split"),
            "language": row.get("language"),
            "outbound_zero_leak": outbound_zero_leak,
            "coref_f1": bd.coref_score,
            "vault_valid": vault_valid,
            "clean_proxy": bd.clean_proxy,
            "roundtrip_clean": rt_clean,
            "blocked_due_to_leak": blocked_due_to_leak,
            "stray_placeholders": stray,
            "unmapped_placeholders": unmapped,
            "oracle_error": oracle_err,
            "anon_error": anon_err,
            "equivalence": eq,
            "judge_score": judge_score,
            "judge_note": judge_note,
            "raw_oracle_reply": raw_oracle,
            "anon_frontier_reply": anon_reply,
            "restored_reply": restored_reply,
        })

    n = len(details)
    if n == 0:
        return {"n": 0}, details

    judge_vals = [d["judge_score"] for d in details if d["judge_score"] is not None]
    summary: dict[str, Any] = {
        "n": n,
        "frontier": frontier,
        "frontier_model": frontier_model or ("mock" if frontier == "mock" else PROVIDERS[frontier].default_model),
        "judge": judge,
        "outbound_zero_leak_rate": round(sum(1 for d in details if d["outbound_zero_leak"]) / n, 4),
        "mean_coref_f1": round(sum(d["coref_f1"] for d in details) / n, 4),
        "vault_valid_rate": round(sum(1 for d in details if d["vault_valid"]) / n, 4),
        "clean_proxy_rate": round(sum(1 for d in details if d["clean_proxy"]) / n, 4),
        "roundtrip_clean_rate": round(sum(1 for d in details if d["roundtrip_clean"]) / n, 4),
        "stray_placeholder_rate": round(
            sum(1 for d in details if d["stray_placeholders"] or d["unmapped_placeholders"]) / n, 4
        ),
        "blocked_due_to_leak_count": sum(1 for d in details if d["blocked_due_to_leak"]),
        "error_count": sum(1 for d in details if d["oracle_error"] or d["anon_error"]),
        "mean_entity_slot_recall": round(sum(d["equivalence"]["entity_slot_recall"] for d in details) / n, 4),
        "mean_non_pii_fact_recall": round(sum(d["equivalence"]["non_pii_fact_recall"] for d in details) / n, 4),
        "mean_token_f1": round(sum(d["equivalence"]["token_f1"] for d in details) / n, 4),
        "roundtrip_utility_pct": round(100.0 * sum(d["equivalence"]["equivalence"] for d in details) / n, 2),
    }
    if judge_vals:
        summary["judge_utility_pct"] = round(100.0 * sum(judge_vals) / len(judge_vals), 2)
    return summary, details


# ---------------------------------------------------------------------------
# Paired 3-Arm Deterministic Round-Trip Evaluation (original / halo_proxy / plain_redacted)
# ---------------------------------------------------------------------------

# Reasoning model: it takes only its default temperature and counts reasoning against max_completion_tokens.
DEFAULT_FRONTIER_MODEL = "gpt-6.1-terra"
DEFAULT_FRONTIER_MAX_TOKENS = 2000

# Published standard (uncached) list prices in USD per 1M tokens.
# Cached input discounts are intentionally NOT applied to budget accounting so
# reported spend is a conservative full-list-price upper bound.
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-2025-04-14": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-mini-2025-04-14": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5.4": (2.50, 15.00),
    "gpt-5.4-2026-03-05": (2.50, 15.00),
    "gpt-5.5": (5.00, 30.00),
    "gpt-5.5-2026-04-23": (5.00, 30.00),
    "mock": (0.0, 0.0),
}

DEFAULT_PAIRED_QUOTAS: dict[str, int] = {
    "heldout_es_credit_note": 20,
    "heldout_es_dispute_escalation": 20,
    "heldout_es_nda_dpa": 20,
    "heldout_es_settlement_finiquito": 20,
    "fresh_es_purchase_order_dispute": 15,
    "fresh_es_lease_addendum": 15,
    "fresh_adversarial_lookalikes": 10,
    "fresh_en_vendor_contract_review": 40,
    "fresh_mixed_hr_relocation": 20,
}

_PAIRED_SYSTEM_PROMPT = (
    "You are a precise business document assistant. Read the user's document and answer "
    "the 5 numbered questions strictly from the document, plus write a concise 1-2 sentence "
    "ready-to-send business action reply in the same language as the document.\n\n"
    "Rules:\n"
    '- Return ONLY a valid JSON object with exact keys: "answers" (object with keys "q1", "q2", "q3", "q4", "q5") '
    'and "action_reply" (string).\n'
    "- Preserve any typed placeholders such as [PERSON_1], [COMPANY_1], [IBAN_1], [EMAIL_1], [NIF_1], [NIE_1], "
    "[CIF_1], [ADDRESS_1] verbatim without changing brackets, casing, or indices.\n"
    '- If a requested value is masked as plain [REDACTED] with no distinguishable identifier or is absent, '
    'return "[REDACTED]" for that answer rather than guessing or inventing names, emails, or IDs.\n'
    "- Copy numbers, monetary amounts (including currency symbol/code), dates, and reference codes accurately.\n"
    '- In "action_reply", address the relevant party naturally and state the key reference, amount, and next step.'
)


class BudgetExceededError(RuntimeError):
    """Raised when an API request would exceed the upfront or live USD/call budget cap."""


class VaultIsolationError(RuntimeError):
    """Raised if any vault block or vault JSON leaks into an outbound masked payload."""


def _count_tokens_conservative(messages: list[dict[str, str]]) -> int:
    """Estimate input tokens using o200k_base (+40 chat framing cushion) or char/2.5 fallback."""
    joined = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return len(enc.encode(joined)) + 40
    except Exception:
        return int(math.ceil(len(joined) / 2.5)) + 60


@dataclass
class BudgetGuard:
    model: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    upfront_cap_usd: float = 2.80
    hard_cap_usd: float = 3.00
    max_calls: int = 600
    max_tokens_per_call: int = 384
    calls_made: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    reasoning_tokens: int = 0
    actual_usd: float = 0.0
    reserved_usd: float = 0.0
    uncertain_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def cost_usd(self, in_tokens: int, out_tokens: int) -> float:
        return (in_tokens * self.input_usd_per_1m + out_tokens * self.output_usd_per_1m) / 1_000_000.0

    def check_upfront_bound(self, planned_messages_list: list[list[dict[str, str]]]) -> dict[str, Any]:
        planned_calls = len(planned_messages_list)
        if planned_calls > self.max_calls:
            raise BudgetExceededError(
                f"Planned calls ({planned_calls}) exceed max_calls ({self.max_calls})."
            )
        est_in_tokens = [_count_tokens_conservative(msgs) for msgs in planned_messages_list]
        total_in = sum(est_in_tokens)
        total_out_max = planned_calls * self.max_tokens_per_call
        worst_case_usd = self.cost_usd(total_in, total_out_max)
        if worst_case_usd > self.upfront_cap_usd:
            raise BudgetExceededError(
                f"Upfront worst-case cost ${worst_case_usd:.4f} exceeds upfront cap ${self.upfront_cap_usd:.2f} "
                f"(planned_calls={planned_calls}, est_in={total_in}, max_out={total_out_max})."
            )
        if worst_case_usd > self.hard_cap_usd:
            raise BudgetExceededError(
                f"Upfront worst-case cost ${worst_case_usd:.4f} exceeds hard cap ${self.hard_cap_usd:.2f}."
            )
        return {
            "planned_calls": planned_calls,
            "max_calls_cap": self.max_calls,
            "max_tokens_per_call": self.max_tokens_per_call,
            "estimated_total_input_tokens_upper": total_in,
            "max_prompt_tokens_single_call_upper": max(est_in_tokens) if est_in_tokens else 0,
            "max_total_output_tokens_upper": total_out_max,
            "worst_case_usd": round(worst_case_usd, 6),
            "upfront_cap_usd": self.upfront_cap_usd,
            "hard_cap_usd": self.hard_cap_usd,
        }

    def reserve(self, messages: list[dict[str, str]]) -> float:
        est_in = _count_tokens_conservative(messages)
        reserve_amt = self.cost_usd(est_in, self.max_tokens_per_call)
        with self._lock:
            if self.calls_made + 1 > self.max_calls:
                raise BudgetExceededError(
                    f"Call cap reached: {self.calls_made}/{self.max_calls}."
                )
            projected = self.actual_usd + self.uncertain_usd + self.reserved_usd + reserve_amt
            if projected > self.hard_cap_usd:
                raise BudgetExceededError(
                    f"Live circuit breaker tripped: projected ${projected:.4f} > hard cap ${self.hard_cap_usd:.2f}."
                )
            self.reserved_usd += reserve_amt
            self.calls_made += 1
        return reserve_amt

    def commit(
        self,
        reserve_amt: float,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cached_prompt_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> float:
        call_usd = self.cost_usd(prompt_tokens, completion_tokens)
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - reserve_amt)
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.cached_prompt_tokens += cached_prompt_tokens
            self.reasoning_tokens += reasoning_tokens
            self.actual_usd += call_usd
        return call_usd

    def release_error(self, reserve_amt: float, *, may_have_billed: bool) -> None:
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - reserve_amt)
            if may_have_billed:
                self.uncertain_usd += reserve_amt

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model": self.model,
                "pricing_usd_per_1m_input": self.input_usd_per_1m,
                "pricing_usd_per_1m_output": self.output_usd_per_1m,
                "pricing_basis": "full_uncached_list_price",
                "calls_made": self.calls_made,
                "max_calls_cap": self.max_calls,
                "max_tokens_per_call": self.max_tokens_per_call,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_prompt_tokens": self.cached_prompt_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
                "actual_usd": round(self.actual_usd, 6),
                "uncertain_usd_reserved": round(self.uncertain_usd, 6),
                "total_accounted_usd": round(self.actual_usd + self.uncertain_usd, 6),
                "hard_cap_usd": self.hard_cap_usd,
                "modal_gpu_spend_usd": 0.0,
            }


def make_plain_redacted(row: dict[str, Any]) -> str:
    """Replace every gold PII mention span in ``row['source_text']`` with literal ``[REDACTED]``."""
    src = str(row["source_text"])
    mentions = sorted(row["mentions"], key=lambda m: (int(m["start"]), int(m["end"])))
    parts: list[str] = []
    pos = 0
    for m in mentions:
        s, e = int(m["start"]), int(m["end"])
        if s >= pos:
            parts.append(src[pos:s])
            parts.append("[REDACTED]")
            pos = max(pos, e)
    parts.append(src[pos:])
    return "".join(parts)


def check_outbound_cleartext_leaks(
    *,
    source_text: str,
    masked_text: str,
    gold_mentions: list[dict[str, Any]],
    gold_vault: dict[str, dict[str, Any]],
    extra_vault: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Strict pre-submission cleartext leak gate for masked outbound prompts.

    Checks against gold mentions, gold vault roster, optional local proxy vault,
    `proxy.validators.scan_structured_ids()`, `EMAIL_RE`, and `PHONE_RE`.
    """
    leaks: list[str] = []
    cleaned = PLACEHOLDER_RE.sub(" ", masked_text).replace("[REDACTED]", " ")
    cleaned_folded = _fold(cleaned)
    cleaned_compact = compact(cleaned)
    cleaned_digits = _digits_only(cleaned)

    sorted_mentions = sorted(gold_mentions, key=lambda m: (int(m["start"]), int(m["end"])))
    non_pii = _extract_non_pii_source(source_text, sorted_mentions)
    non_pii_folded = _fold(non_pii)
    non_pii_compact = compact(non_pii)
    non_pii_digits = _digits_only(non_pii)

    for hit in scan_structured_ids(cleaned):
        if compact(hit.value) not in non_pii_compact or any(
            compact(hit.value) == compact(str(m["text"])) for m in sorted_mentions
        ):
            leaks.append(f"structured_id:{hit.id_type}:{hit.value}")

    for m in EMAIL_RE.finditer(cleaned):
        val = m.group(0)
        if val.lower() not in non_pii.lower():
            leaks.append(f"email_regex:{val}")

    for m in PHONE_RE.finditer(cleaned):
        val = m.group(0)
        d = _digits_only(val)
        if len(d) >= 7 and d not in non_pii_digits:
            leaks.append(f"phone_regex:{val}")

    check_items: list[tuple[str, str]] = [
        (normalize_entity_type(str(m.get("type", ""))), str(m["text"])) for m in sorted_mentions
    ]
    for vault_obj in (gold_vault, extra_vault):
        if not vault_obj:
            continue
        for entry in vault_obj.values():
            if not isinstance(entry, dict):
                continue
            et = normalize_entity_type(str(entry.get("type", "")))
            canon = str(entry.get("canonical", "")).strip()
            if canon:
                check_items.append((et, canon))
            for al in entry.get("aliases", []):
                if isinstance(al, str) and al.strip():
                    check_items.append((et, al.strip()))

    seen: set[tuple[str, str]] = set()
    for mtype, mtext in check_items:
        key = (mtype, mtext)
        if key in seen or not mtext.strip():
            continue
        seen.add(key)
        mf = _fold(mtext)
        if _count_boundary_occurrences(cleaned_folded, mf) > _count_boundary_occurrences(non_pii_folded, mf):
            leaks.append(f"full_mention:{mtype}:{mtext}")
            continue
        if mtype in _STRUCTURED_COMPACT_TYPES:
            mc = compact(mtext)
            if len(mc) >= 6 and mc in cleaned_compact and mc not in non_pii_compact:
                leaks.append(f"compact_id:{mtype}:{mtext}")
                continue
        if mtype == "EMAIL":
            if mtext.lower() in cleaned.lower() and mtext.lower() not in non_pii.lower():
                leaks.append(f"email_exact:{mtext}")
                continue
        if mtype in _STRUCTURED_COMPACT_TYPES or mtype == "EMAIL":
            if _check_partial_structured_leak(
                mtext, mtype, cleaned_folded, non_pii_folded, cleaned_digits, non_pii_digits
            ):
                leaks.append(f"partial_structured:{mtype}:{mtext}")
                continue
        if mtype == "PERSON":
            for tok in name_words(mtext, "PERSON"):
                if _count_boundary_occurrences(cleaned_folded, tok) > _count_boundary_occurrences(non_pii_folded, tok):
                    leaks.append(f"partial_person:{tok}")
                    break
        elif mtype == "COMPANY":
            for tok in name_words(mtext, "COMPANY"):
                if _count_boundary_occurrences(cleaned_folded, tok) > _count_boundary_occurrences(non_pii_folded, tok):
                    leaks.append(f"partial_company:{tok}")
                    break
        elif mtype == "ADDRESS":
            for tok in [t for t in re.findall(r"[a-z]{4,}", mf) if t not in _ADDRESS_STOPWORDS]:
                if _count_boundary_occurrences(cleaned_folded, tok) > _count_boundary_occurrences(non_pii_folded, tok):
                    leaks.append(f"partial_address:{tok}")
                    break
    return leaks


def assert_vault_isolated(
    *,
    payload_messages: list[dict[str, str]],
    raw_vault: str = "",
    vault_dict: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Programmatically assert NO `<vault>` block or vault JSON appears in outbound API payload."""
    serialized = json.dumps(payload_messages, ensure_ascii=False)
    joined_content = "\n".join(str(m.get("content", "")) for m in payload_messages)
    for blob in (joined_content, serialized):
        low = blob.lower()
        if "<vault>" in low or "</vault>" in low:
            raise VaultIsolationError("Outbound payload contains <vault> XML tag.")
        if "<anonymized>" in low or "</anonymized>" in low:
            raise VaultIsolationError("Outbound payload contains raw <anonymized> XML wrapper.")
        if raw_vault and len(raw_vault.strip()) >= 10 and raw_vault.strip() in blob:
            raise VaultIsolationError("Outbound payload contains raw vault JSON string.")
        if vault_dict:
            compact_json = json.dumps(vault_dict, ensure_ascii=False, separators=(",", ":"))
            spaced_json = json.dumps(vault_dict, ensure_ascii=False)
            if (len(compact_json) >= 10 and compact_json in blob) or (len(spaced_json) >= 10 and spaced_json in blob):
                raise VaultIsolationError("Outbound payload contains serialized vault dict.")
            if '"canonical"' in blob and '"aliases"' in blob:
                raise VaultIsolationError("Outbound payload contains vault schema keys.")


def _entity_canonical_by_id(row: dict[str, Any], entity_id: str) -> str:
    for m in row["mentions"]:
        if m["entity_id"] == entity_id:
            return str(row["vault"][m["placeholder"]]["canonical"]).strip()
    raise KeyError(f"Entity {entity_id!r} not found in row {row.get('id')!r}")


def _rx_one(pattern: str, text: str) -> str:
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        raise ValueError(f"Expected pattern {pattern!r} not found in source text.")
    return re.sub(r"\s+", " ", m.group(1)).strip()


_OCR_M = r"(?:m|rn)"


def build_paired_task(row: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic 5-question task instructions and exact ground-truth answer key.

    Questions contain zero PII and depend ONLY on template role semantics; answer keys
    are extracted deterministically from `row['source_text']`, `row['mentions']`, and `row['vault']`.
    """
    t = str(row["template"])
    s = str(row["source_text"])

    if t == "heldout_es_credit_note":
        questions = {
            "q1": "Razón social completa de la empresa destinataria que recibirá el reembolso.",
            "q2": "Correo electrónico de la persona que emitió la factura rectificativa y acordó el reembolso con el responsable de compras.",
            "q3": "IBAN completo en el que debe ingresarse el reembolso.",
            "q4": "Código exacto de la factura rectificativa (RECT-...).",
            "q5": "Importe exacto del TOTAL ABONO (incluyendo signo negativo y moneda).",
        }
        answer_key = {
            "q1": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "c_buy")},
            "q2": {"kind": "email", "category": "entity", "value": _entity_canonical_by_id(row, "email_acc")},
            "q3": {"kind": "compact_id", "category": "entity", "value": _entity_canonical_by_id(row, "iban_buy")},
            "q4": {"kind": "code", "category": "non_pii", "value": _rx_one(r"FACTURA RECTIFICATIVA\s+(RECT-\d{4}-\d+)", s)},
            "q5": {"kind": "money", "category": "non_pii", "value": _rx_one(r"TOTAL ABONO\s*:\s*(-\s*[\d.,]+\s*(?:€|EUR))", s)},
        }
    elif t == "heldout_es_settlement_finiquito":
        questions = {
            "q1": "Nombre completo de la persona trabajadora que recibe la liquidación.",
            "q2": "NIF o NIE de la persona trabajadora.",
            "q3": "IBAN completo en el que se abonará el finiquito.",
            "q4": "Número exacto de días de vacaciones no disfrutadas.",
            "q5": "Importe exacto del líquido neto a abonar (incluyendo moneda).",
        }
        answer_key = {
            "q1": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "p_worker")},
            "q2": {"kind": "compact_id", "category": "entity", "value": _entity_canonical_by_id(row, "id_worker")},
            "q3": {"kind": "compact_id", "category": "entity", "value": _entity_canonical_by_id(row, "iban_worker")},
            "q4": {"kind": "int", "category": "non_pii", "value": _rx_one(r"Vacaciones no disfrutadas\s*\(\s*(\d+)\s*d[ií]as\s*\)", s)},
            "q5": {"kind": "money", "category": "non_pii", "value": _rx_one(r"L[ií]quido neto a abonar\s*:\s*([\d.,]+\s*(?:€|EUR))", s)},
        }
    elif t == "heldout_es_nda_dpa":
        questions = {
            "q1": "Razón social completa de la empresa Encargada del Tratamiento obligada a notificar incidentes de seguridad.",
            "q2": "Nombre completo de la persona del Responsable del Tratamiento a la que deben notificarse las brechas de seguridad.",
            "q3": "Correo electrónico de la persona que coordinará las auditorías junto con el equipo del Responsable.",
            "q4": "Plazo máximo en horas para notificar una brecha de seguridad.",
            "q5": "Importe del límite de responsabilidad agregada (incluyendo moneda).",
        }
        answer_key = {
            "q1": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "c_proc")},
            "q2": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "p_dpo_a")},
            "q3": {"kind": "email", "category": "entity", "value": _entity_canonical_by_id(row, "email_b")},
            "q4": {"kind": "int", "category": "non_pii", "value": _rx_one(rf"plazo {_OCR_M}[aá]xi{_OCR_M}o de\s+(\d+)\s+horas", s)},
            "q5": {"kind": "money", "category": "non_pii", "value": _rx_one(r"responsabilidad agregada se fija en\s+([\d.,]+\s*(?:€|EUR))", s)},
        }
    elif t == "heldout_es_dispute_escalation":
        questions = {
            "q1": "Razón social completa de la empresa deudora a la que se requiere el pago.",
            "q2": "Correo electrónico del letrado al que debe enviarse el justificante de pago.",
            "q3": "IBAN completo en el que debe realizarse el ingreso.",
            "q4": "Código interno de seguimiento (no bancario) de 20 dígitos.",
            "q5": "Importe total reclamado (suma de las facturas impagadas, incluyendo moneda).",
        }
        answer_key = {
            "q1": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "c_debt")},
            "q2": {"kind": "email", "category": "entity", "value": _entity_canonical_by_id(row, "email_law")},
            "q3": {"kind": "compact_id", "category": "entity", "value": _entity_canonical_by_id(row, "iban_cred")},
            "q4": {"kind": "digits", "category": "non_pii", "value": _rx_one(rf"segui{_OCR_M}iento\s*\(no bancario\)\s*:\s*(\d{{20}})", s)},
            "q5": {"kind": "money", "category": "non_pii", "value": _rx_one(rf"su{_OCR_M}ando\s+([\d.,]+\s*(?:€|EUR))", s)},
        }
    elif t == "fresh_es_purchase_order_dispute":
        questions = {
            "q1": "Razón social completa del proveedor al que se reclama el reembolso.",
            "q2": "Nombre completo de la persona del comprador que informó de la incidencia y figura en la referencia inicial.",
            "q3": "IBAN completo en el que se solicita el reembolso.",
            "q4": "Código exacto del pedido (OC-...).",
            "q5": "Importe afectado indicado en la incidencia (incluyendo moneda).",
        }
        answer_key = {
            "q1": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "comp_2")},
            "q2": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "pers_1")},
            "q3": {"kind": "compact_id", "category": "entity", "value": _entity_canonical_by_id(row, "iban_1")},
            "q4": {"kind": "code", "category": "non_pii", "value": _rx_one(r"Pedido\s+(OC-\d{4}-\d+)", s)},
            "q5": {"kind": "money", "category": "non_pii", "value": _rx_one(rf"I{_OCR_M}porte afectado\s*:\s*([\d.,]+\s*(?:€|EUR))", s)},
        }
    elif t == "fresh_es_lease_addendum":
        questions = {
            "q1": "Nombre completo de la persona arrendadora que designa la cuenta de cobro.",
            "q2": "Razón social completa de la empresa arrendataria que abonará la renta.",
            "q3": "IBAN completo designado para el pago de la renta.",
            "q4": "Fecha de la adenda tal como aparece en el encabezado (DD/MM/YYYY).",
            "q5": "Importe de la nueva renta mensual (incluyendo moneda).",
        }
        answer_key = {
            "q1": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "pers_land")},
            "q2": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "comp_ten")},
            "q3": {"kind": "compact_id", "category": "entity", "value": _entity_canonical_by_id(row, "iban_land")},
            "q4": {"kind": "code", "category": "non_pii", "value": _rx_one(r"Fecha\s*:\s*(\d{2}/\d{2}/\d{4})", s)},
            "q5": {"kind": "money", "category": "non_pii", "value": _rx_one(rf"nueva renta {_OCR_M}ensual ser[aá] de\s+([\d.,]+\s*(?:€|EUR))", s)},
        }
    elif t == "fresh_en_vendor_contract_review":
        questions = {
            "q1": "Full legal name of the Client company seeking Net-45 payment terms.",
            "q2": "Email address of the Vendor account lead who confirmed the Net-15 payment requirement.",
            "q3": "Full name of the Client representative who asked legal counsel to negotiate Net-45.",
            "q4": "Exact Statement of Work identifier (SOW-...).",
            "q5": "Retainer amount stated in the Statement of Work (including currency).",
        }
        answer_key = {
            "q1": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "c_b")},
            "q2": {"kind": "email", "category": "entity", "value": _entity_canonical_by_id(row, "email_v")},
            "q3": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "p_b")},
            "q4": {"kind": "code", "category": "non_pii", "value": _rx_one(r"STATE(?:M|RN)ENT OF WORK\s+(SOW-\d{4}-\d+)", s)},
            "q5": {"kind": "money", "category": "non_pii", "value": _rx_one(r"Retainer\s*:\s*(\$[\d.,]+)", s)},
        }
    elif t == "fresh_mixed_hr_relocation":
        questions = {
            "q1": "Full name of the New Hire whose visa status needs confirmation.",
            "q2": "Email address of the Hiring Manager who confirmed HMRC and AEAT registration.",
            "q3": "Full Payroll IBAN for the New Hire.",
            "q4": "Annual Base salary stated in the memo (including currency).",
            "q5": "Relocation Stipend amount stated in the memo (including currency).",
        }
        answer_key = {
            "q1": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "emp")},
            "q2": {"kind": "email", "category": "entity", "value": _entity_canonical_by_id(row, "email_mgr")},
            "q3": {"kind": "compact_id", "category": "entity", "value": _entity_canonical_by_id(row, "iban_emp")},
            "q4": {"kind": "money", "category": "non_pii", "value": _rx_one(r"Annual Base\s*:\s*([\d.,]+\s*(?:EUR|€))", s)},
            "q5": {"kind": "money", "category": "non_pii", "value": _rx_one(r"Relocation Stipend\s*:\s*([\d.,]+\s*(?:EUR|€))", s)},
        }
    elif t == "fresh_adversarial_lookalikes":
        questions = {
            "q1": "Nombre completo del contacto autorizado que confirmó el registro ante la AEAT.",
            "q2": "NIF o NIE del contacto autorizado.",
            "q3": "Número exacto de factura (INV-...).",
            "q4": "Referencia de almacén de 20 dígitos.",
            "q5": "Importe exacto de la factura (incluyendo moneda).",
        }
        answer_key = {
            "q1": {"kind": "entity_text", "category": "entity", "value": _entity_canonical_by_id(row, "pers_1")},
            "q2": {"kind": "compact_id", "category": "entity", "value": _entity_canonical_by_id(row, "id_1")},
            "q3": {"kind": "code", "category": "non_pii", "value": _rx_one(r"Factura\s+(INV-\d{4}-\d+)", s)},
            "q4": {"kind": "digits", "category": "non_pii", "value": _rx_one(rf"Ref\.\s*al{_OCR_M}ac[eé]n\s+(\d{{20}})", s)},
            "q5": {"kind": "money", "category": "non_pii", "value": _rx_one(rf"I{_OCR_M}porte\s+([\d.,]+\s*(?:EUR|€))", s)},
        }
    else:
        raise ValueError(f"Unsupported template for paired 3-arm task: {t!r}")

    return {"questions": questions, "answer_key": answer_key}


def _build_paired_messages(doc_text: str, questions: dict[str, str]) -> list[dict[str, str]]:
    q_lines = "\n".join(f"{k}: {v}" for k, v in questions.items())
    user_msg = f"DOCUMENT:\n{doc_text}\n\nQUESTIONS:\n{q_lines}"
    return [
        {"role": "system", "content": _PAIRED_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def _parse_money_value(val: str) -> tuple[Decimal, str] | None:
    s = str(val).strip()
    if not s or "[REDACTED]" in s.upper():
        return None
    sign = -1 if s.startswith("-") or re.search(r"-\s*[\$€]?\s*\d", s) else 1
    low = s.lower()
    if "$" in s or "usd" in low:
        cur = "USD"
    elif "€" in s or "eur" in low:
        cur = "EUR"
    else:
        cur = ""
    num_m = re.search(r"\d[\d.,\s]*\d|\d", s)
    if not num_m:
        return None
    raw = re.sub(r"\s+", "", num_m.group(0))
    if "." in raw and "," in raw:
        if raw.rfind(",") > raw.rfind("."):
            norm = raw.replace(".", "").replace(",", ".")
        else:
            norm = raw.replace(",", "")
    elif raw.count(".") > 1:
        parts = raw.split(".")
        norm = "".join(parts[:-1]) + "." + parts[-1] if len(parts[-1]) == 2 else "".join(parts)
    elif raw.count(",") > 1:
        parts = raw.split(",")
        norm = "".join(parts[:-1]) + "." + parts[-1] if len(parts[-1]) == 2 else "".join(parts)
    elif "," in raw:
        parts = raw.split(",")
        norm = parts[0] + "." + parts[1] if len(parts[1]) == 2 else "".join(parts)
    elif "." in raw:
        parts = raw.split(".")
        norm = parts[0] + "." + parts[1] if len(parts[1]) == 2 else "".join(parts)
    else:
        norm = raw
    try:
        dec = (Decimal(norm) * sign).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None
    return (dec, cur)


def _norm_entity_text(val: str) -> str:
    s = _fold(str(val).strip().strip("\"'`<>"))
    s = re.sub(r"[.,]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def score_answer_slot(kind: str, expected: str, predicted: Any) -> bool:
    """Deterministic exact/normalized scoring function applied identically across all 3 arms."""
    if predicted is None:
        return False
    pred_s = str(predicted).strip()
    if not pred_s:
        return False
    # Any unresolved placeholder or [REDACTED] automatically fails exact answer-key scoring.
    if "[REDACTED]" in pred_s.upper() or ANY_PLACEHOLDER_RE.search(pred_s):
        return False

    if kind == "entity_text":
        return _norm_entity_text(pred_s) == _norm_entity_text(expected)
    if kind == "email":
        return pred_s.strip("<>\"' .,;").lower() == expected.strip("<>\"' .,;").lower()
    if kind == "compact_id":
        cleaned = re.sub(r"^(?:IBAN|NIF|NIE|CIF|NSS|SSN)\s*[:#\-]?\s*", "", pred_s, flags=re.IGNORECASE)
        return compact(cleaned) == compact(expected)
    if kind == "code":
        return re.sub(r"\s+", " ", pred_s.strip("\"' .")).upper() == re.sub(r"\s+", " ", expected.strip("\"' .")).upper()
    if kind == "digits":
        cleaned = re.sub(r"[\s\-]", "", pred_s)
        return cleaned.isdigit() and cleaned == re.sub(r"\D", "", expected)
    if kind == "int":
        m = re.fullmatch(r"(\d+)(?:\s*(?:d[ií]as?|horas?|h|days?|hours?))?\.?", pred_s, flags=re.IGNORECASE)
        return bool(m) and int(m.group(1)) == int(expected)
    if kind == "money":
        pe = _parse_money_value(expected)
        pp = _parse_money_value(pred_s)
        if pe is None or pp is None:
            return False
        if pe[0] != pp[0]:
            return False
        if pe[1] and pp[1] and pe[1] != pp[1]:
            return False
        return True
    raise ValueError(f"Unknown answer slot kind: {kind!r}")


def score_paired_answers(
    answer_key: dict[str, dict[str, str]],
    predicted_answers: dict[str, Any],
) -> dict[str, Any]:
    """Score a 5-slot answer dictionary identically against `answer_key`."""
    per_slot: dict[str, bool] = {}
    ent_ok = ent_tot = 0
    non_ok = non_tot = 0
    for qk, meta in answer_key.items():
        ok = score_answer_slot(meta["kind"], meta["value"], predicted_answers.get(qk))
        per_slot[qk] = ok
        if meta["category"] == "entity":
            ent_tot += 1
            ent_ok += int(ok)
        else:
            non_tot += 1
            non_ok += int(ok)
    tot = len(answer_key)
    ok_sum = sum(per_slot.values())
    return {
        "per_slot": per_slot,
        "slots_correct": ok_sum,
        "slots_total": tot,
        "slot_accuracy": round(ok_sum / max(tot, 1), 6),
        "entity_correct": ent_ok,
        "entity_total": ent_tot,
        "non_pii_correct": non_ok,
        "non_pii_total": non_tot,
        "exact_pass": ok_sum == tot,
    }


def _parse_frontier_json(raw_text: str) -> tuple[dict[str, Any], str, str | None]:
    """Parse JSON response into `(answers_dict, action_reply, parse_error)`."""
    if not raw_text or not raw_text.strip():
        return {}, "", "empty_response"
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(txt)
    except Exception as exc:
        return {}, "", f"json_decode_error:{exc}"
    if not isinstance(obj, dict):
        return {}, "", "json_root_not_object"
    answers = obj.get("answers")
    if not isinstance(answers, dict):
        return {}, str(obj.get("action_reply", "")), "missing_answers_object"
    action_reply = str(obj.get("action_reply", ""))
    return answers, action_reply, None


_MASC_SALUTATION_RE = re.compile(
    r"(?:^|[\s(\"'«¡¿])(?:Estimado|Querido|Sr\.?|Don|D\.|Mr\.?|Sir)\s+(\[PERSON_\d+\])",
    re.IGNORECASE,
)
_FEM_SALUTATION_RE = re.compile(
    r"(?:^|[\s(\"'«¡¿])(?:Estimada|Querida|Sra\.?|Srta\.?|Doña|Dña\.?|D\.ª|Mrs\.?|Ms\.?|Madam)\s+(\[PERSON_\d+\])",
    re.IGNORECASE,
)
_UNCONTRACTED_ES_RE = re.compile(r"\b(?:de|a)\s+el\b")
_DUP_ARTICLE_RE = re.compile(r"\b(el|la|los|las|the)\s+\1\b", re.IGNORECASE)
_DUP_HONORIFIC_RE = re.compile(
    r"(?<!\w)(Sr\.?|Sra\.?|Srta\.?|Dr\.?|Dra\.?|Mr\.?|Mrs\.?|Ms\.?|Don|Doña)\s+\1(?!\w)",
    re.IGNORECASE,
)


def audit_restored_halo_output(
    *,
    raw_answers: dict[str, Any],
    raw_action_reply: str,
    restored_answers: dict[str, str],
    restored_action_reply: str,
    answer_rt_results: dict[str, Any],
    reply_rt_result: Any,
    local_vault: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Audit a single `halo_proxy` restored output for placeholder, vault, and ES/EN grammar issues."""
    unresolved: list[str] = []
    vault_misses: list[str] = []
    garbled: list[str] = []
    agreement_defects: list[str] = []

    all_raw_texts = [str(v) for v in raw_answers.values()] + [raw_action_reply]
    for txt in all_raw_texts:
        # Strict valid placeholders are fine pre-restoration; check for mangled forms emitted by frontier LLM.
        no_valid = PLACEHOLDER_RE.sub(" ", txt)
        for m in _MANGLED_PLACEHOLDER_RE.finditer(no_valid):
            tok = m.group(0)
            if tok not in garbled:
                garbled.append(tok)

    for rt in [*answer_rt_results.values(), reply_rt_result]:
        for u in rt.unmapped_placeholders:
            if u not in vault_misses:
                vault_misses.append(u)
        for st in rt.stray_placeholders:
            if PLACEHOLDER_RE.fullmatch(st) or ANY_PLACEHOLDER_RE.fullmatch(st):
                if st not in unresolved:
                    unresolved.append(st)
            elif st not in garbled:
                garbled.append(st)

    # Check ES/EN grammatical agreement defects on restored action_reply.
    if _UNCONTRACTED_ES_RE.search(restored_action_reply):
        agreement_defects.append("uncontracted_es_de_el_or_a_el")
    if _DUP_ARTICLE_RE.search(restored_action_reply):
        agreement_defects.append("duplicate_article")
    if _DUP_HONORIFIC_RE.search(restored_action_reply):
        agreement_defects.append("duplicate_honorific")

    # Bare article right before restored full person name (e.g. "el Juan García").
    for entry in local_vault.values():
        if str(entry.get("type", "")).upper() == "PERSON":
            canon = str(entry.get("canonical", "")).strip()
            if canon and len(canon.split()) >= 2:
                if re.search(rf"\b(?:el|la|del|al)\s+{re.escape(canon)}\b", restored_action_reply):
                    agreement_defects.append(f"bare_article_before_person:{canon}")

    # Check gender mismatch caused by opaque [PERSON_N] placeholders in Spanish/English salutations.
    for m in _MASC_SALUTATION_RE.finditer(raw_action_reply):
        ph = m.group(1)
        entry = local_vault.get(ph, {})
        if str(entry.get("gender", "")).upper() == "F":
            agreement_defects.append(f"gender_mismatch_masc_for_F:{m.group(0).strip()}->{entry.get('canonical')}")
    for m in _FEM_SALUTATION_RE.finditer(raw_action_reply):
        ph = m.group(1)
        entry = local_vault.get(ph, {})
        if str(entry.get("gender", "")).upper() == "M":
            agreement_defects.append(f"gender_mismatch_fem_for_M:{m.group(0).strip()}->{entry.get('canonical')}")

    # Check whether deanonymizer's sentence-start capitalization mutated an EMAIL canonical's case.
    email_case_mutations: list[str] = []
    for qk, raw_v in raw_answers.items():
        raw_s = str(raw_v).strip()
        if raw_s in local_vault and str(local_vault[raw_s].get("type", "")).upper() == "EMAIL":
            expected_c = str(local_vault[raw_s].get("canonical", "")).strip()
            got_c = restored_answers.get(qk, "").strip()
            if expected_c and got_c and got_c != expected_c and got_c.lower() == expected_c.lower():
                email_case_mutations.append(f"{qk}:{expected_c}->{got_c}")

    return {
        "unresolved_placeholders": unresolved,
        "garbled_placeholders": garbled,
        "vault_lookup_misses": vault_misses,
        "agreement_defects": agreement_defects,
        "email_case_mutations": email_case_mutations,
        "clean_restoration": not unresolved and not garbled and not vault_misses,
        "clean_grammar": not agreement_defects,
    }


def _call_frontier_json_with_usage(
    *,
    provider: ProviderConfig,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    budget: BudgetGuard,
    temperature: float | None = None,
    max_tokens: int = DEFAULT_FRONTIER_MAX_TOKENS,
    timeout: float = 90.0,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Call OpenAI-compatible chat endpoint in JSON mode with strict live BudgetGuard accounting.

    ``max_tokens`` is sent as ``max_completion_tokens``; ``temperature`` only when given.
    """
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        **({} if temperature is None else {"temperature": temperature}),
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        reserve_amt = budget.reserve(messages)
        may_have_billed = False
        try:
            try:
                from openai import OpenAI

                client = OpenAI(api_key=api_key, base_url=provider.base_url, timeout=timeout, max_retries=0)
                resp = client.chat.completions.create(**body)
                content = resp.choices[0].message.content or ""
                finish_reason = resp.choices[0].finish_reason
                resolved_model = getattr(resp, "model", model) or model
                usage = getattr(resp, "usage", None)
                p_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_toks = int(getattr(usage, "completion_tokens", 0) or 0)
                p_details = getattr(usage, "prompt_tokens_details", None)
                c_details = getattr(usage, "completion_tokens_details", None)
                cached_toks = int(getattr(p_details, "cached_tokens", 0) or 0)
                reason_toks = int(getattr(c_details, "reasoning_tokens", 0) or 0)
            except ImportError:
                url = provider.base_url.rstrip("/") + "/chat/completions"
                req = urllib.request.Request(
                    url,
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp_http:
                    data = json.loads(resp_http.read().decode("utf-8"))
                choice = data["choices"][0]
                content = choice["message"].get("content") or ""
                finish_reason = choice.get("finish_reason")
                resolved_model = data.get("model", model)
                usage = data.get("usage", {})
                p_toks = int(usage.get("prompt_tokens", 0) or 0)
                c_toks = int(usage.get("completion_tokens", 0) or 0)
                cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
                reason_toks = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)

            call_usd = budget.commit(
                reserve_amt,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                cached_prompt_tokens=cached_toks,
                reasoning_tokens=reason_toks,
            )
            return {
                "content": content,
                "finish_reason": finish_reason,
                "resolved_model": resolved_model,
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "cached_prompt_tokens": cached_toks,
                "reasoning_tokens": reason_toks,
                "usd": round(call_usd, 6),
                "error": None,
            }
        except BudgetExceededError:
            raise
        except Exception as exc:
            last_err = exc
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            if isinstance(exc, (TimeoutError, urllib.error.URLError)) or status is None:
                may_have_billed = True
            budget.release_error(reserve_amt, may_have_billed=may_have_billed)
            retryable = status in (429, 500, 502, 503, 504) or isinstance(exc, (TimeoutError, ConnectionError))
            if not retryable or attempt + 1 >= max_retries:
                return {
                    "content": "",
                    "finish_reason": None,
                    "resolved_model": model,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_prompt_tokens": 0,
                    "reasoning_tokens": 0,
                    "usd": 0.0,
                    "error": f"api_error:{type(exc).__name__}:{exc}",
                }
            time.sleep(1.5 * (2 ** attempt))
    return {
        "content": "",
        "finish_reason": None,
        "resolved_model": model,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_prompt_tokens": 0,
        "reasoning_tokens": 0,
        "usd": 0.0,
        "error": f"api_error:{last_err}",
    }


def _mock_paired_response(arm: str, row: dict[str, Any], task: dict[str, Any], parsed_vault: dict[str, dict[str, Any]]) -> str:
    """Zero-network deterministic mock response for `--paired-3arm --dry-run` testing."""
    ak = task["answer_key"]
    answers: dict[str, str] = {}
    if arm == "original":
        for qk, meta in ak.items():
            answers[qk] = meta["value"]
        reply = f"Confirmed action for {answers['q1']} regarding {answers['q4']} ({answers['q5']})."
    elif arm == "halo_proxy":
        # Map canonical values back to placeholders in local vault.
        canon_to_ph: dict[str, str] = {}
        for ph, entry in parsed_vault.items():
            c = str(entry.get("canonical", "")).strip()
            canon_to_ph[_norm_entity_text(c)] = ph
            canon_to_ph[compact(c)] = ph
            canon_to_ph[c.lower()] = ph
        for qk, meta in ak.items():
            if meta["category"] == "non_pii":
                answers[qk] = meta["value"]
            else:
                v = meta["value"]
                ph = canon_to_ph.get(_norm_entity_text(v)) or canon_to_ph.get(compact(v)) or canon_to_ph.get(v.lower())
                answers[qk] = ph or "[REDACTED]"
        first_p = next((ph for ph in parsed_vault if ph.startswith("[PERSON_")), answers["q1"])
        reply = f"Confirmed action with {first_p} regarding {answers['q4']} ({answers['q5']})."
    else:
        for qk, meta in ak.items():
            answers[qk] = meta["value"] if meta["category"] == "non_pii" else "[REDACTED]"
        reply = f"Confirmed action for [REDACTED] regarding {answers['q4']} ({answers['q5']})."
    return json.dumps({"answers": answers, "action_reply": reply}, ensure_ascii=False)


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts `(b, c)`."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def compute_paired_stats(
    arm_a_pass: list[bool],
    arm_b_pass: list[bool],
    arm_a_slot_acc: list[float],
    arm_b_slot_acc: list[float],
    *,
    seed: int = 0,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Compute exact win/tie/loss, exact McNemar p-value, and deterministic bootstrap 95% CI."""
    n = len(arm_a_pass)
    assert len(arm_b_pass) == n and len(arm_a_slot_acc) == n and len(arm_b_slot_acc) == n
    if n == 0:
        return {"n": 0}

    both_pass = sum(1 for a, b in zip(arm_a_pass, arm_b_pass) if a and b)
    a_only = sum(1 for a, b in zip(arm_a_pass, arm_b_pass) if a and not b)
    b_only = sum(1 for a, b in zip(arm_a_pass, arm_b_pass) if not a and b)
    both_fail = sum(1 for a, b in zip(arm_a_pass, arm_b_pass) if not a and not b)

    item_diffs = [float(a) - float(b) for a, b in zip(arm_a_pass, arm_b_pass)]
    slot_diffs = [a - b for a, b in zip(arm_a_slot_acc, arm_b_slot_acc)]
    mean_item_diff = sum(item_diffs) / n
    mean_slot_diff = sum(slot_diffs) / n

    slot_wins = sum(1 for d in slot_diffs if d > 1e-12)
    slot_ties = sum(1 for d in slot_diffs if abs(d) <= 1e-12)
    slot_losses = sum(1 for d in slot_diffs if d < -1e-12)

    rng = random.Random(seed)
    boot_item: list[float] = []
    boot_slot: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        boot_item.append(sum(item_diffs[i] for i in idxs) / n)
        boot_slot.append(sum(slot_diffs[i] for i in idxs) / n)
    boot_item.sort()
    boot_slot.sort()
    lo_i, hi_i = int(0.025 * n_boot), int(0.975 * n_boot)

    return {
        "n": n,
        "item_exact_diff_pp": round(100.0 * mean_item_diff, 2),
        "item_exact_ci95_pp": [round(100.0 * boot_item[lo_i], 2), round(100.0 * boot_item[hi_i], 2)],
        "item_wins_a_only": a_only,
        "item_losses_b_only": b_only,
        "item_ties_both_pass": both_pass,
        "item_ties_both_fail": both_fail,
        "mcnemar_exact_p": _exact_mcnemar_p(a_only, b_only),
        "slot_acc_diff_pp": round(100.0 * mean_slot_diff, 2),
        "slot_acc_ci95_pp": [round(100.0 * boot_slot[lo_i], 2), round(100.0 * boot_slot[hi_i], 2)],
        "slot_item_wins": slot_wins,
        "slot_item_ties": slot_ties,
        "slot_item_losses": slot_losses,
    }


def stratified_paired_sample(
    rows: list[dict[str, Any]],
    quotas: dict[str, int],
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically draw a stratified paired sample by template (sorted by ID before shuffle)."""
    by_tpl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("mentions"):
            by_tpl[str(r["template"])].append(r)

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for tpl in sorted(quotas):
        q = int(quotas[tpl])
        pool = sorted(by_tpl.get(tpl, []), key=lambda x: str(x["id"]))
        if q <= 0 or not pool:
            continue
        chosen = list(pool)
        rng.shuffle(chosen)
        sampled.extend(sorted(chosen[: min(q, len(chosen))], key=lambda x: str(x["id"])))
    return sampled


def _aggregate_arm_slice(items: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n": 0}
    exact_n = sum(1 for it in items if it["arms"][arm]["score"]["exact_pass"])
    slots_ok = sum(it["arms"][arm]["score"]["slots_correct"] for it in items)
    slots_tot = sum(it["arms"][arm]["score"]["slots_total"] for it in items)
    ent_ok = sum(it["arms"][arm]["score"]["entity_correct"] for it in items)
    ent_tot = sum(it["arms"][arm]["score"]["entity_total"] for it in items)
    non_ok = sum(it["arms"][arm]["score"]["non_pii_correct"] for it in items)
    non_tot = sum(it["arms"][arm]["score"]["non_pii_total"] for it in items)
    return {
        "n": n,
        "exact_correct": exact_n,
        "exact_total": n,
        "exact_accuracy_pct": round(100.0 * exact_n / n, 2),
        "slots_correct": slots_ok,
        "slots_total": slots_tot,
        "slot_accuracy_pct": round(100.0 * slots_ok / max(slots_tot, 1), 2),
        "entity_slots_correct": ent_ok,
        "entity_slots_total": ent_tot,
        "entity_slot_accuracy_pct": round(100.0 * ent_ok / max(ent_tot, 1), 2),
        "non_pii_slots_correct": non_ok,
        "non_pii_slots_total": non_tot,
        "non_pii_slot_accuracy_pct": round(100.0 * non_ok / max(non_tot, 1), 2),
    }


def evaluate_paired_3arm(
    *,
    rows: list[dict[str, Any]],
    predictions_by_id: dict[str, str],
    frontier: str = "openai",
    frontier_model: str = DEFAULT_FRONTIER_MODEL,
    quotas: dict[str, int] | None = None,
    sample_seed: int = 0,
    max_tokens: int = DEFAULT_FRONTIER_MAX_TOKENS,
    temperature: float | None = None,
    upfront_cap_usd: float = 2.80,
    hard_cap_usd: float = 3.00,
    concurrency: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run identical 3-arm paired eval (`original`, `halo_proxy`, `plain_redacted`) with hard privacy & cost gates."""
    pii_pool = [r for r in rows if r.get("mentions") and str(r["id"]) in predictions_by_id]
    use_quotas = quotas if quotas is not None else DEFAULT_PAIRED_QUOTAS
    sampled = stratified_paired_sample(pii_pool, use_quotas, seed=sample_seed)

    # 1. Pre-submission privacy, validity, and vault-isolation gate across ALL sampled cases ($0 spend).
    prepared: list[dict[str, Any]] = []
    skipped_cases: list[dict[str, Any]] = []
    scorer_address_merge_items = 0
    scorer_non_address_flags = 0

    for row in sampled:
        item_id = str(row["id"])
        model_out = prepare_proxy_output(row["source_text"], predictions_by_id[item_id])
        parsed = parse_proxy_output(model_out)
        bd = score_proxy_output(row["source_text"], model_out, row["mentions"])
        if bd.leaked_mentions or bd.leaked_structured_ids:
            types_flagged = {lm.split(":", 1)[0] for lm in bd.leaked_mentions}
            if not bd.leaked_structured_ids and types_flagged <= {"CITY", "ZIPCODE"}:
                scorer_address_merge_items += 1
            else:
                scorer_non_address_flags += 1

        plain_doc = make_plain_redacted(row)
        task = build_paired_task(row)
        orig_msgs = _build_paired_messages(row["source_text"], task["questions"])
        halo_msgs = _build_paired_messages(parsed.anonymized, task["questions"])
        red_msgs = _build_paired_messages(plain_doc, task["questions"])

        skip_reasons: list[str] = []
        if not parsed.is_valid:
            skip_reasons.append(f"invalid_halo_proxy_output:{parsed.errors + parsed.schema_errors}")
        if parsed.invalid_placeholders_in_text:
            skip_reasons.append(f"invalid_placeholders:{parsed.invalid_placeholders_in_text}")

        # Vault-isolation programmatic assertion on BOTH masked arms.
        for arm_name, msgs, rv, vd in (
            ("halo_proxy", halo_msgs, parsed.raw_vault, parsed.vault),
            ("plain_redacted", red_msgs, parsed.raw_vault, row["vault"]),
        ):
            try:
                assert_vault_isolated(payload_messages=msgs, raw_vault=rv, vault_dict=vd)
            except VaultIsolationError as exc:
                skip_reasons.append(f"{arm_name}_vault_isolation_failed:{exc}")

        # Strict cleartext leak check on BOTH masked arms (full outbound user message).
        halo_leaks = check_outbound_cleartext_leaks(
            source_text=row["source_text"],
            masked_text=halo_msgs[1]["content"],
            gold_mentions=row["mentions"],
            gold_vault=row["vault"],
            extra_vault=parsed.vault,
        )
        red_leaks = check_outbound_cleartext_leaks(
            source_text=row["source_text"],
            masked_text=red_msgs[1]["content"],
            gold_mentions=row["mentions"],
            gold_vault=row["vault"],
            extra_vault=None,
        )
        if halo_leaks:
            skip_reasons.append(f"halo_proxy_cleartext_leak:{halo_leaks[:5]}")
        if red_leaks:
            skip_reasons.append(f"plain_redacted_cleartext_leak:{red_leaks[:5]}")

        if skip_reasons:
            skipped_cases.append({
                "id": item_id,
                "slice": row.get("split"),
                "template": row.get("template"),
                "language": row.get("language"),
                "reasons": skip_reasons,
            })
            continue

        prepared.append({
            "row": row,
            "parsed": parsed,
            "bd": bd,
            "plain_doc": plain_doc,
            "task": task,
            "messages": {
                "original": orig_msgs,
                "halo_proxy": halo_msgs,
                "plain_redacted": red_msgs,
            },
        })

    # 2. Upfront hard cost & call bound BEFORE sending a single API request.
    effective_model = "mock" if frontier == "mock" else frontier_model
    if effective_model not in MODEL_PRICING_USD_PER_1M:
        raise ValueError(
            f"Unknown pricing for frontier model {effective_model!r}; add exact published rates to MODEL_PRICING_USD_PER_1M."
        )
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M[effective_model]
    all_planned_msgs = [
        prep["messages"][arm] for prep in prepared for arm in ("original", "halo_proxy", "plain_redacted")
    ]
    budget = BudgetGuard(
        model=effective_model,
        input_usd_per_1m=in_rate,
        output_usd_per_1m=out_rate,
        upfront_cap_usd=upfront_cap_usd,
        hard_cap_usd=hard_cap_usd,
        max_calls=len(all_planned_msgs),
        max_tokens_per_call=max_tokens,
    )
    upfront_bound = budget.check_upfront_bound(all_planned_msgs)

    api_key = ""
    prov: ProviderConfig | None = None
    if frontier != "mock":
        if frontier not in PROVIDERS:
            raise ValueError(f"Unsupported provider {frontier!r}")
        prov = PROVIDERS[frontier]
        api_key = os.environ.get(prov.env_var, "").strip()
        if not api_key:
            raise RuntimeError(f"Provider {frontier!r} requires {prov.env_var} in environment.")

    # 3. Execute all 3 paired arms identically + local restoration for halo_proxy.
    vault_isolation_assertions_passed = 0
    vault_lock = threading.Lock()

    def _run_one_item(prep: dict[str, Any]) -> dict[str, Any]:
        nonlocal vault_isolation_assertions_passed
        row = prep["row"]
        parsed = prep["parsed"]
        task = prep["task"]
        arm_results: dict[str, Any] = {}

        for arm in ("original", "halo_proxy", "plain_redacted"):
            msgs = prep["messages"][arm]
            if arm in ("halo_proxy", "plain_redacted"):
                # Re-assert vault isolation immediately prior to outbound dispatch.
                assert_vault_isolated(
                    payload_messages=msgs,
                    raw_vault=parsed.raw_vault,
                    vault_dict=parsed.vault if arm == "halo_proxy" else row["vault"],
                )
                with vault_lock:
                    vault_isolation_assertions_passed += 1

            if frontier == "mock":
                raw_content = _mock_paired_response(arm, row, task, parsed.vault)
                call_meta = {
                    "content": raw_content,
                    "finish_reason": "stop",
                    "resolved_model": "mock",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_prompt_tokens": 0,
                    "reasoning_tokens": 0,
                    "usd": 0.0,
                    "error": None,
                }
            else:
                assert prov is not None
                call_meta = _call_frontier_json_with_usage(
                    provider=prov,
                    model=effective_model,
                    api_key=api_key,
                    messages=msgs,
                    budget=budget,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

            raw_ans, raw_reply, parse_err = _parse_frontier_json(call_meta["content"])
            final_ans: dict[str, Any] = dict(raw_ans)
            final_reply = raw_reply
            restoration_audit: dict[str, Any] | None = None

            if arm == "halo_proxy":
                restored_ans: dict[str, str] = {}
                ans_rt: dict[str, Any] = {}
                for qk, qv in raw_ans.items():
                    rt_q = deanonymize(str(qv), parsed.vault)
                    restored_ans[qk] = rt_q.text
                    ans_rt[qk] = rt_q
                reply_rt = deanonymize(raw_reply, parsed.vault)
                final_ans = restored_ans
                final_reply = reply_rt.text
                restoration_audit = audit_restored_halo_output(
                    raw_answers=raw_ans,
                    raw_action_reply=raw_reply,
                    restored_answers=restored_ans,
                    restored_action_reply=final_reply,
                    answer_rt_results=ans_rt,
                    reply_rt_result=reply_rt,
                    local_vault=parsed.vault,
                )

            sc = score_paired_answers(task["answer_key"], final_ans)
            arm_results[arm] = {
                "raw_answers": raw_ans,
                "final_answers": final_ans,
                "raw_action_reply": raw_reply,
                "final_action_reply": final_reply,
                "parse_error": parse_err,
                "api_error": call_meta["error"],
                "finish_reason": call_meta["finish_reason"],
                "resolved_model": call_meta["resolved_model"],
                "prompt_tokens": call_meta["prompt_tokens"],
                "completion_tokens": call_meta["completion_tokens"],
                "cached_prompt_tokens": call_meta["cached_prompt_tokens"],
                "reasoning_tokens": call_meta["reasoning_tokens"],
                "usd": call_meta["usd"],
                "score": sc,
                "restoration_audit": restoration_audit,
            }

        return {
            "id": str(row["id"]),
            "slice": str(row.get("split", "")),
            "template": str(row.get("template", "")),
            "language": str(row.get("language", "")),
            "ocr_noise": bool(row.get("ocr_noise", False)),
            "scorer_address_merge_only": bool(
                (prep["bd"].leaked_mentions or prep["bd"].leaked_structured_ids)
                and not prep["bd"].leaked_structured_ids
                and {lm.split(":", 1)[0] for lm in prep["bd"].leaked_mentions} <= {"CITY", "ZIPCODE"}
            ),
            "answer_key": task["answer_key"],
            "arms": arm_results,
        }

    details: list[dict[str, Any]] = []
    if concurrency <= 1 or frontier == "mock":
        for prep in prepared:
            details.append(_run_one_item(prep))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_run_one_item, prep) for prep in prepared]
            for fut in futures:
                details.append(fut.result())

    # 4. Aggregate metrics, breakdowns, paired stats, and restoration audit.
    arms_order = ("original", "halo_proxy", "plain_redacted")
    overall_by_arm = {arm: _aggregate_arm_slice(details, arm) for arm in arms_order}

    by_language: dict[str, Any] = {}
    for lang in sorted({d["language"] for d in details}):
        sub = [d for d in details if d["language"] == lang]
        by_language[lang] = {arm: _aggregate_arm_slice(sub, arm) for arm in arms_order}

    by_slice: dict[str, Any] = {}
    for sl in sorted({d["slice"] for d in details}):
        sub = [d for d in details if d["slice"] == sl]
        by_slice[sl] = {arm: _aggregate_arm_slice(sub, arm) for arm in arms_order}

    by_template: dict[str, Any] = {}
    for tpl in sorted({d["template"] for d in details}):
        sub = [d for d in details if d["template"] == tpl]
        by_template[tpl] = {arm: _aggregate_arm_slice(sub, arm) for arm in arms_order}

    def _pair_bundle(sub: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
        return compute_paired_stats(
            [d["arms"][a]["score"]["exact_pass"] for d in sub],
            [d["arms"][b]["score"]["exact_pass"] for d in sub],
            [d["arms"][a]["score"]["slot_accuracy"] for d in sub],
            [d["arms"][b]["score"]["slot_accuracy"] for d in sub],
            seed=sample_seed,
        )

    paired_comparisons = {
        "halo_proxy_vs_original": _pair_bundle(details, "halo_proxy", "original"),
        "halo_proxy_vs_plain_redacted": _pair_bundle(details, "halo_proxy", "plain_redacted"),
        "plain_redacted_vs_original": _pair_bundle(details, "plain_redacted", "original"),
    }

    # Audit halo_proxy restoration & ES/EN grammar issues across all evaluated items.
    unresolved_items = [d for d in details if d["arms"]["halo_proxy"]["restoration_audit"]["unresolved_placeholders"]]
    garbled_items = [d for d in details if d["arms"]["halo_proxy"]["restoration_audit"]["garbled_placeholders"]]
    vault_miss_items = [d for d in details if d["arms"]["halo_proxy"]["restoration_audit"]["vault_lookup_misses"]]
    agreement_items = [d for d in details if d["arms"]["halo_proxy"]["restoration_audit"]["agreement_defects"]]
    email_case_items = [d for d in details if d["arms"]["halo_proxy"]["restoration_audit"].get("email_case_mutations")]
    agreement_counter: Counter[str] = Counter()
    for d in agreement_items:
        for df in d["arms"]["halo_proxy"]["restoration_audit"]["agreement_defects"]:
            agreement_counter[df.split(":", 1)[0]] += 1

    resolved_models = sorted({
        d["arms"][arm]["resolved_model"] for d in details for arm in arms_order if d["arms"][arm]["resolved_model"]
    })
    finish_reasons = Counter(
        d["arms"][arm]["finish_reason"] for d in details for arm in arms_order
    )
    api_errors = sum(1 for d in details for arm in arms_order if d["arms"][arm]["api_error"])
    parse_errors = sum(1 for d in details for arm in arms_order if d["arms"][arm]["parse_error"])

    summary: dict[str, Any] = {
        "eval_protocol": "paired_3arm_deterministic_qa",
        "frontier_provider": frontier,
        "frontier_model_requested": effective_model,
        "frontier_models_resolved": resolved_models,
        "settings": {
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
            "response_format": "json_object",
            "sample_seed": sample_seed,
            "plain_redacted_method": "gold_mention_spans_replaced_with_literal_[REDACTED]",
            "halo_restoration_method": "local_proxy.deanonymizer.deanonymize_using_ckpt2540_vault",
        },
        "candidate_pool": {
            "total_pii_bearing_heldout_fresh": len(pii_pool),
            "by_slice": dict(Counter(str(r.get("split")) for r in pii_pool)),
            "by_language": dict(Counter(str(r.get("language")) for r in pii_pool)),
            "by_template": dict(Counter(str(r.get("template")) for r in pii_pool)),
            "sampled_before_gate": len(sampled),
        },
        "pre_submission_gate": {
            "evaluated_paired_n": len(details),
            "skipped_count": len(skipped_cases),
            "skipped_cases": skipped_cases,
            "vault_isolation_assertions_passed": vault_isolation_assertions_passed,
            "vault_isolation_assertions_expected": 2 * len(details),
            "scorer_compound_address_merge_items_in_sample": scorer_address_merge_items,
            "scorer_non_address_flags_in_sample": scorer_non_address_flags,
            "note": (
                "Stage 1 compound [ADDRESS_1] merges absorb adjacent [ZIPCODE_1]/[CITY_1] inside the "
                "local vault and leave 0 cleartext PII in outbound prompts."
            ),
        },
        "sample_breakdown": {
            "n": len(details),
            "by_slice": dict(Counter(d["slice"] for d in details)),
            "by_language": dict(Counter(d["language"] for d in details)),
            "by_template": dict(Counter(d["template"] for d in details)),
            "ocr_noise_items": sum(1 for d in details if d["ocr_noise"]),
        },
        "per_arm_overall": overall_by_arm,
        "per_arm_by_language": by_language,
        "per_arm_by_slice": by_slice,
        "per_arm_by_template": by_template,
        "paired_comparisons": paired_comparisons,
        "restoration_audit": {
            "halo_items_audited": len(details),
            "clean_restoration_count": sum(
                1 for d in details if d["arms"]["halo_proxy"]["restoration_audit"]["clean_restoration"]
            ),
            "unresolved_placeholder_items": len(unresolved_items),
            "garbled_placeholder_items": len(garbled_items),
            "vault_lookup_miss_items": len(vault_miss_items),
            "agreement_defect_items": len(agreement_items),
            "agreement_defect_types": dict(agreement_counter),
            "email_case_mutation_items": len(email_case_items),
            "sample_restoration_issues": [
                {
                    "id": d["id"],
                    "template": d["template"],
                    "language": d["language"],
                    "audit": d["arms"]["halo_proxy"]["restoration_audit"],
                    "raw_action_reply": d["arms"]["halo_proxy"]["raw_action_reply"],
                    "final_action_reply": d["arms"]["halo_proxy"]["final_action_reply"],
                }
                for d in details
                if (
                    not d["arms"]["halo_proxy"]["restoration_audit"]["clean_restoration"]
                    or not d["arms"]["halo_proxy"]["restoration_audit"]["clean_grammar"]
                )
            ][:15],
        },
        "execution_health": {
            "api_errors": api_errors,
            "parse_errors": parse_errors,
            "finish_reasons": dict(finish_reasons),
        },
        "budget_upfront_bound": upfront_bound,
        "budget_actual": budget.snapshot(),
    }
    return summary, details


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end Round-Trip Utility Evaluator (Local Proxy -> Frontier API -> De-anonymizer)."
    )
    parser.add_argument("--model", type=str, default=None, help="HF model ID or checkpoint path")
    parser.add_argument("--backend", choices=("transformers", "vllm", "auto"), default="transformers")
    parser.add_argument("--vllm-config-format", choices=("auto", "mistral"), default="auto")
    parser.add_argument("--baseline", choices=("mock", "regex", "presidio", "gliner"), default=None)
    parser.add_argument("--predictions-jsonl", type=Path, default=None, help="Precomputed predictions JSONL (id + model_output)")
    parser.add_argument("--slices", type=str, default=DEFAULT_SLICES)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--data-seed", "--seed", dest="data_seed", type=int, default=0)
    parser.add_argument("--gen-seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ocr-rate", type=float, default=0.25)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--frontier", choices=("mock", "nebius", "mistral", "openrouter", "openai"), default="mock")
    parser.add_argument("--frontier-model", type=str, default=None)
    parser.add_argument("--judge", choices=("none", "mock", "mistral", "openrouter", "openai"), default="none")
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--allow-leaked-outbound", action="store_true")
    parser.add_argument("--paired-3arm", action="store_true", help="Run identical 3-arm paired eval (original / halo_proxy / plain_redacted) with strict privacy & cost caps")
    parser.add_argument("--sample-seed", type=int, default=0, help="Deterministic stratified sampling seed for --paired-3arm")
    parser.add_argument("--frontier-max-tokens", type=int, default=DEFAULT_FRONTIER_MAX_TOKENS, help="Hard completion token cap (reasoning included) per frontier call in --paired-3arm")
    parser.add_argument("--frontier-temperature", type=float, default=None, help="Frontier temperature in --paired-3arm; omitted from the request when unset")
    parser.add_argument("--upfront-cap-usd", type=float, default=2.80, help="Hard upfront worst-case USD bound in --paired-3arm")
    parser.add_argument("--hard-cap-usd", type=float, default=3.00, help="Hard live cumulative USD circuit breaker in --paired-3arm")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent paired items in --paired-3arm")
    parser.add_argument("--quotas-json", type=str, default=None, help="Optional JSON object overriding template quotas in --paired-3arm")
    parser.add_argument("--dry-run", action="store_true", help="Zero network calls: forces mock frontier & mock judge")
    parser.add_argument("--mock", action="store_true", help="Alias for --frontier mock --judge mock")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--details-jsonl", type=Path, default=None)
    args = parser.parse_args(argv)

    frontier = "mock" if (args.dry_run or args.mock) else args.frontier
    judge = "mock" if (args.dry_run or args.mock) else args.judge

    slice_list = [s.strip() for s in args.slices.split(",") if s.strip()]
    if slice_list == ["all"]:
        slice_list = ["heldout-biz-es", "adversarial-nonpii", "fresh"]

    slices_data = load_eval_slices(
        slices=slice_list,
        data_seed=args.data_seed,
        limit=args.limit,
        dataset_dir=args.dataset_dir,
        input_jsonl=args.input_jsonl,
        ocr_rate=args.ocr_rate,
    )
    all_rows = [r for rows in slices_data.values() for r in rows]

    predictions_by_id: dict[str, str] = {}
    if args.predictions_jsonl is not None:
        for rec in load_jsonl(args.predictions_jsonl):
            predictions_by_id[str(rec["id"])] = str(rec["model_output"])
        system_label = f"predictions:{args.predictions_jsonl.name}"
    else:
        if not args.model and not args.baseline:
            args.baseline = "mock" if (args.dry_run or args.mock) else None
        system_label, predictor = _build_predictor(args, args.gen_seed)
        if hasattr(predictor, "predict_batch"):
            outs = predictor.predict_batch(all_rows)  # type: ignore[attr-defined]
            for r, o in zip(all_rows, outs):
                predictions_by_id[str(r["id"])] = o
        else:
            for r in all_rows:
                predictions_by_id[str(r["id"])] = predictor(r)

    if args.paired_3arm:
        quotas = json.loads(args.quotas_json) if args.quotas_json else None
        summary, details = evaluate_paired_3arm(
            rows=all_rows,
            predictions_by_id=predictions_by_id,
            frontier=frontier,
            frontier_model=args.frontier_model or DEFAULT_FRONTIER_MODEL,
            quotas=quotas,
            sample_seed=args.sample_seed,
            max_tokens=args.frontier_max_tokens,
            temperature=args.frontier_temperature,
            upfront_cap_usd=args.upfront_cap_usd,
            hard_cap_usd=args.hard_cap_usd,
            concurrency=args.concurrency,
        )
        report = {"system": system_label, "mode": "dry-run" if args.dry_run else "live", **summary}
    else:
        summary, details = evaluate_roundtrip(
            rows=all_rows,
            predictions_by_id=predictions_by_id,
            frontier=frontier,
            frontier_model=args.frontier_model,
            judge=judge,
            judge_model=args.judge_model,
            allow_leaked_outbound=args.allow_leaked_outbound,
        )
        report = {"system": system_label, "mode": "dry-run" if args.dry_run else "live", **summary}

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.details_jsonl is not None:
        args.details_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.details_jsonl.open("w", encoding="utf-8") as fh:
            for d in details:
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
