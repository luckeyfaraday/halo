#!/usr/bin/env python3
"""Generate cross-generator messy evaluation sets using the exact messy-dev spec.

Mirrors `~/halo-comp/data/round5/build_dev_set.py` (same 12 scenarios,
regions, tones, system prompt, mention extraction, and scorer validation) but
calls non-OpenAI generators (OpenRouter or Mistral API) and checks build-time
contamination against cliente-dificil, established eval slices, messy-dev, and
all training sets.

Usage:
    python3 competition/privacy-proxy/datagen/cross_gen/generate_cross_gen.py \\
      --provider openrouter --model google/gemini-3.8-flash \\
      --slice-name messy-gemini --target 120 \\
      --out ~/halo-comp/data/cross-gen/messy-gemini.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_PROXY_ROOT = Path(__file__).resolve().parents[2]
if str(_PROXY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROXY_ROOT))

from eval.contamination import _extract_row_entities, word_shingles  # noqa: E402
from eval.run import load_jsonl  # noqa: E402
from proxy.parser import format_proxy_output  # noqa: E402
from proxy.prompts import ENTITY_TYPES, canonical_proxy_type  # noqa: E402
from reward.scorer import score_proxy_output  # noqa: E402

DATA = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data"))
PACK_PATH = DATA / "round4/cliente-dificil.jsonl"
TRAIN_PATHS = [
    DATA / "v1/train.jsonl",
    DATA / "v1/train-adversarial.jsonl",
    DATA / "v1/sft_train_merged.jsonl",
    DATA / "v1/grpo_prompts_v1.jsonl",
    DATA / "round2/grpo_prompts_v2.jsonl",
    DATA / "round3/grpo_prompts_v3.jsonl",
    DATA / "round4/grpo_prompts_v4.jsonl",
    DATA / "round5/grpo_prompts_v5.jsonl",
]
EVAL_PATHS = [
    DATA / "v1/heldout-biz-es.jsonl",
    DATA / "v1/adversarial-nonpii.jsonl",
    DATA / "v1/fresh.jsonl",
    DATA / "v1/ood-unstructured-es-en.jsonl",
    DATA / "round2/round2-challenge.jsonl",
    DATA / "round3/round3-challenge.jsonl",
    DATA / "round4/round4-challenge.jsonl",
    DATA / "round5/messy-dev.jsonl",
]

# Exact same 12 scenarios as ~/halo-comp/data/round5/build_dev_set.py
SCENARIOS = [
    ("correo_familia", "Informal email from a client to a Spanish lawyer about a family matter (divorce/custody/inheritance), mentioning spouse, children by first name and nickname, their dates of birth (some informal like 'el 4 de abril del 82' or written out in words), and home address."),
    ("whatsapp_gestoria", "Casual Spanish WhatsApp message to an accountant/gestor with typos/abbreviations, nicknames/diminutives (e.g. Paco, Lola, Nacho, Marisol, Charo, Quique), an informal street intersection or rural address, phone, email, and a DOB."),
    ("nota_voz_transcripcion", "Automatic speech-to-text transcript (no punctuation, lowercase) of a client leaving a voice note with their full name, nickname, company/shop name, informal address, and date of birth."),
    ("contrato_alquiler_informal", "Spanish residential or rural lease summary / email with landlord and tenant full names + nicknames, DOB, rural/cadastral or informal address ('paraje ...', 'polígono ..., parcela ...' or 'calle ... esquina con ...'), IBAN, and DNI/NIE."),
    ("acta_vecinos", "Spanish homeowners' association (comunidad de propietarios) meeting minutes or email thread mentioning several neighbors by full name, surname, or nickname, apartment/floor addresses, and a maintenance company."),
    ("reclamacion_seguro_coche", "Spanish car accident or home insurance claim email mentioning driver/owner names, nicknames, vehicle plate, DOB, workshop/insurer company, and street intersection where it happened."),
    ("herencia_notaria", "Spanish inheritance / estate summary email mentioning deceased relative's full name and DOB written out in Spanish words (e.g. 'doce de octubre de mil novecientos cuarenta y dos'), heirs by first name and diminutive, and rural/urban property addresses."),
    ("burofax_reclamacion", "Formal-meets-messy Spanish burofax or debt claim email with creditor, debtor, representative, company CIF, DNI, postal address, and a date of birth."),
    ("correo_bilingue_rrhh", "Bilingual Spanish/English HR email about onboarding or payroll, with employee full name, first-name-only references, DOB in ISO or English format, NIE, email, phone, and home address."),
    ("hilo_correo_despacho", "Short 2-3 message forwarded email thread between a client and advisor with casual signatures, first-name greetings, nicknames, a DOB, and an informal address."),
    ("factura_autonomo", "Messy email from a freelancer (autónomo) sending invoice details, trade name vs legal name, NIF, IBAN, phone, email, and workshop address."),
    ("consulta_extranjeria", "Spanish immigration/residency inquiry email with applicant's full name, shortened/first-name mentions, NIE/passport, DOB, employer company, and residential address."),
]

SYSTEM_PROMPT = """\
You create realistic, messy Spanish or bilingual (ES/EN) synthetic documents for evaluating a privacy proxy.
Every person, company, ID, email, phone, address, and date of birth MUST be 100% fictional and invented from scratch.

Return ONLY a valid JSON object with two keys:
- "source_text": string (120 to 320 words, realistic, messy, natural — with occasional colloquialisms, nicknames, diminutives, first-name-only references, informal/rural addresses, and dates of birth).
- "mentions": list of objects {"text": exact substring in source_text, "type": one of PERSON, COMPANY, TAX_ID, IBAN, BANKACCOUNT, NSS, EMAIL, PHONE, ADDRESS, ZIPCODE, DOB, PLATE, "entity_id": short id like "p1", "c1", "dob1", "addr1"}.

Critical annotation rules:
1. List EVERY sensitive mention occurring in source_text. If a person is mentioned 3 times (e.g. "Francisco Morales", "Paco", "Sr. Morales"), include all 3 distinct surface forms with the SAME entity_id "p1" and type "PERSON".
2. Do NOT annotate standalone cities/provinces (e.g. "Sevilla", "León") unless they are part of a full street/rural ADDRESS span.
3. Do NOT annotate public institutions (AEAT, TGSS, SEPE, Juzgado, Ayuntamiento, Hospital, Policía, Seguridad Social).
4. Do NOT annotate non-DOB dates (invoice dates, contract dates, deadlines) or monetary amounts or car brands.
5. DO annotate ALL dates of birth as "DOB" (just the date itself, not "nacido el"), ALL nicknames/diminutives/first-name-only person mentions as "PERSON", and ALL street/rural/intersection addresses as "ADDRESS".
6. Every "text" MUST appear verbatim in "source_text". Keep mentions non-overlapping.
"""

_REGIONS = (
    "Galicia", "Asturias", "Cantabria", "Navarra", "La Rioja", "Aragón", "Extremadura",
    "Murcia", "Castilla-La Mancha", "Castilla y León", "Andalucía", "Comunidad Valenciana",
    "Cataluña", "País Vasco", "Islas Baleares", "Canarias", "Madrid",
)
_TONES = (
    "urgent and terse", "chatty and apologetic", "formal with sudden colloquial asides",
    "forwarded note with brief intro", "bulleted checklist from a stressed client",
    "late-night mobile message with minor typos", "detailed narrative with dates and numbers",
)


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _extract_json_text(content: Any) -> str:
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        text = "".join(parts).strip()
    else:
        text = str(content or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return text


def _call_generator(
    provider: str,
    api_key: str,
    model: str,
    scenario_name: str,
    scenario_desc: str,
    seed_idx: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = random.Random(seed_idx * 7919 + 17)
    region = rng.choice(_REGIONS)
    tone = rng.choice(_TONES)
    user_prompt = (
        f"Scenario ({scenario_name}, variant #{seed_idx}, region={region}, tone={tone}): {scenario_desc}\n"
        f"Use completely fresh fictional Spanish/international names (avoid clichés like Juan Pérez or María García) "
        f"and varied opening/closing phrasing. "
        f"Include at least: 1 nickname/diminutive or first-name-only mention, 1 date of birth, and 1 informal or rural address. "
        f"Return ONLY the JSON object."
    )
    if provider == "openrouter":
        url = "https://openrouter.ai/api/v1/chat/completions"
    elif provider == "mistral":
        url = "https://api.mistral.ai/v1/chat/completions"
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
    }

    last_err: Exception | None = None
    for attempt in range(5):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            usage = data.get("usage", {})
            content = data["choices"][0]["message"].get("content")
            raw = json.loads(_extract_json_text(content))
            return raw, {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "cost_usd": float(usage.get("cost", 0.0)) if usage.get("cost") is not None else None,
            }
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 429 and attempt < 4:
                time.sleep(5.0 * (2 ** attempt) + random.uniform(0.0, 2.0))
                continue
            if exc.code in (500, 502, 503, 504) and attempt < 4:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def _find_all_occurrences(source: str, surface: str) -> list[tuple[int, int]]:
    if not surface or not surface.strip():
        return []
    prefix = r"(?<!\w)" if surface[0].isalnum() else ""
    suffix = r"(?!\w)" if surface[-1].isalnum() else ""
    pat = re.compile(prefix + re.escape(surface) + suffix)
    return [(m.start(), m.end()) for m in pat.finditer(source)]


def _build_validated_row(
    raw: dict[str, Any],
    row_id: str,
    slice_name: str,
    scenario: str,
    generator_model: str,
) -> dict[str, Any] | None:
    source = raw.get("source_text")
    raw_mentions = raw.get("mentions")
    if not isinstance(source, str) or len(source.strip()) < 100 or not isinstance(raw_mentions, list):
        return None

    unique_specs: list[tuple[str, str, str]] = []
    seen_specs: set[tuple[str, str]] = set()
    for m in raw_mentions:
        if not isinstance(m, dict):
            continue
        txt = str(m.get("text", "")).strip()
        mtype = canonical_proxy_type(str(m.get("type", "")))
        eid = str(m.get("entity_id", "")).strip() or f"e_{len(unique_specs)}"
        if not txt or mtype not in ENTITY_TYPES or mtype == "OTHER_ID":
            continue
        if (txt, eid) in seen_specs:
            continue
        seen_specs.add((txt, eid))
        unique_specs.append((txt, mtype, eid))

    unique_specs.sort(key=lambda x: len(x[0]), reverse=True)
    occupied: list[tuple[int, int]] = []
    mentions: list[dict[str, Any]] = []

    for txt, mtype, eid in unique_specs:
        for start, end in _find_all_occurrences(source, txt):
            if any(not (end <= s or start >= e) for s, e in occupied):
                continue
            occupied.append((start, end))
            mentions.append({
                "start": start,
                "end": end,
                "text": source[start:end],
                "type": mtype,
                "entity_id": eid,
            })

    if len(mentions) < 3:
        return None

    mentions.sort(key=lambda m: (m["start"], m["end"]))

    type_counts: dict[str, int] = {}
    entity_to_ph: dict[tuple[str, str], str] = {}
    vault: dict[str, dict[str, Any]] = {}
    aliases_by_ph: dict[str, list[str]] = {}

    for m in mentions:
        key = (m["type"], m["entity_id"])
        if key not in entity_to_ph:
            type_counts[m["type"]] = type_counts.get(m["type"], 0) + 1
            ph = f"[{m['type']}_{type_counts[m['type']]}]"
            entity_to_ph[key] = ph
            aliases_by_ph[ph] = []
        ph = entity_to_ph[key]
        if m["text"] not in aliases_by_ph[ph]:
            aliases_by_ph[ph].append(m["text"])

    for (mtype, _), ph in entity_to_ph.items():
        aliases = aliases_by_ph[ph]
        canonical = max(aliases, key=len)
        vault[ph] = {"canonical": canonical, "aliases": aliases, "type": mtype}

    parts: list[str] = []
    pos = 0
    for m in mentions:
        parts.append(source[pos : m["start"]])
        parts.append(entity_to_ph[(m["type"], m["entity_id"])])
        pos = m["end"]
    parts.append(source[pos:])
    anonymized = "".join(parts)
    gold_output = format_proxy_output(anonymized, vault)

    bd = score_proxy_output(source, gold_output, mentions, address_granularity="compound")
    if not bd.clean_proxy or not bd.roundtrip_clean:
        return None

    return {
        "id": row_id,
        "slice": slice_name,
        "template": scenario,
        "generator_model": generator_model,
        "source_text": source,
        "mentions": mentions,
        "vault": vault,
        "gold_output": gold_output,
    }


def _load_shingles_and_ids(paths: list[Path], k: int) -> tuple[set[tuple[str, ...]], set[str]]:
    shingles: set[tuple[str, ...]] = set()
    hard_ids: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for row in load_jsonl(p):
            txt = row.get("source_text") or ""
            if txt:
                shingles.update(word_shingles(txt, k))
            if row.get("vault"):
                hard_ids.update(_extract_row_entities(row)["hard_ids"])
    return shingles, hard_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("openrouter", "mistral"), required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--slice-name", type=str, required=True)
    parser.add_argument("--target", type=int, default=120)
    parser.add_argument("--max-attempts", type=int, default=200)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--append", action="store_true", help="Resume/append to existing --out JSONL")
    parser.add_argument("--out", type=Path, required=True)
    default_keys_env = Path(os.environ.get("HALO_KEYS_ENV", Path.home() / "halo-comp" / "agent-home" / "keys.env"))
    parser.add_argument("--keys-env", type=Path, default=default_keys_env)
    parser.add_argument("--prompt-price-per-m", type=float, default=0.0, help="Fallback prompt USD/1M if provider omits cost")
    parser.add_argument("--completion-price-per-m", type=float, default=0.0, help="Fallback completion USD/1M if provider omits cost")
    args = parser.parse_args()

    _load_env_file(args.keys_env)
    key_var = "OPENROUTER_API_KEY" if args.provider == "openrouter" else "MISTRAL_API_KEY"
    api_key = os.environ.get(key_var)
    if not api_key:
        raise SystemExit(f"{key_var} not set")

    print(f"[{args.slice_name}] Loading contamination indexes (k=8 pack/eval, k=8+hard_ids train)...", flush=True)
    pack_shingles, _ = _load_shingles_and_ids([PACK_PATH], 8)
    eval_shingles, _ = _load_shingles_and_ids(EVAL_PATHS, 8)
    train_shingles, train_hard_ids = _load_shingles_and_ids(TRAIN_PATHS, 8)
    print(
        f"[{args.slice_name}] Loaded {len(pack_shingles)} pack, {len(eval_shingles)} eval, "
        f"{len(train_shingles)} train shingles, {len(train_hard_ids)} train hard IDs.",
        flush=True,
    )

    valid_rows: list[dict[str, Any]] = []
    seen_shingles: set[tuple[str, ...]] = set()
    prior_cost_usd = 0.0
    if args.append and args.out.is_file():
        valid_rows = load_jsonl(args.out)
        for r in valid_rows:
            seen_shingles.update(word_shingles(r["source_text"], 13))
        sum_p = args.out.with_suffix(".summary.json")
        if sum_p.is_file():
            prior_cost_usd = float(json.loads(sum_p.read_text(encoding="utf-8")).get("api_cost_usd", 0.0))
        print(f"[{args.slice_name}] Resuming with {len(valid_rows)} existing rows (prior cost=${prior_cost_usd:.4f}).", flush=True)
    total_prompt_tok = 0
    total_comp_tok = 0
    reported_cost_usd = 0.0
    has_reported_cost = False
    rejected = {"api_err": 0, "validation": 0, "pack_contam": 0, "eval_contam": 0, "train_contam": 0, "hard_id_contam": 0, "self_dup": 0}

    next_idx = args.seed_offset
    total_attempts = 0

    while len(valid_rows) < args.target and total_attempts < args.max_attempts:
        needed = args.target - len(valid_rows)
        batch_size = min(max(int(needed * 1.25) + 4, args.workers), args.max_attempts - total_attempts)
        jobs = [
            (SCENARIOS[(next_idx + i) % len(SCENARIOS)][0], SCENARIOS[(next_idx + i) % len(SCENARIOS)][1], next_idx + i)
            for i in range(batch_size)
        ]
        next_idx += batch_size
        total_attempts += batch_size

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(_call_generator, args.provider, api_key, args.model, sc, desc, idx): (sc, idx)
                for sc, desc, idx in jobs
            }
            for fut in as_completed(futs):
                sc, idx = futs[fut]
                try:
                    raw, usage = fut.result()
                    total_prompt_tok += usage["prompt_tokens"]
                    total_comp_tok += usage["completion_tokens"]
                    if usage["cost_usd"] is not None:
                        reported_cost_usd += usage["cost_usd"]
                        has_reported_cost = True
                except Exception as exc:
                    rejected["api_err"] += 1
                    print(f"  [{args.slice_name} err {idx}] {exc}", flush=True)
                    continue

                row = _build_validated_row(raw, f"{args.slice_name}-{idx:04d}", args.slice_name, sc, args.model)
                if row is None:
                    rejected["validation"] += 1
                    continue
                sh8 = word_shingles(row["source_text"], 8)
                sh13 = word_shingles(row["source_text"], 13)
                if sh8 & pack_shingles:
                    rejected["pack_contam"] += 1
                    continue
                if sh8 & eval_shingles:
                    rejected["eval_contam"] += 1
                    continue
                if sh8 & train_shingles:
                    rejected["train_contam"] += 1
                    continue
                if _extract_row_entities(row)["hard_ids"] & train_hard_ids:
                    rejected["hard_id_contam"] += 1
                    continue
                if sh13 & seen_shingles:
                    rejected["self_dup"] += 1
                    continue
                seen_shingles.update(sh13)
                valid_rows.append(row)
                if len(valid_rows) % 20 == 0 or len(valid_rows) == args.target:
                    print(f"  [{args.slice_name}] validated {len(valid_rows)}/{args.target} (attempts={total_attempts})...", flush=True)

    valid_rows.sort(key=lambda r: r["id"])
    valid_rows = valid_rows[: args.target]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n", encoding="utf-8")

    est_cost = (
        reported_cost_usd
        if has_reported_cost
        else total_prompt_tok * args.prompt_price_per_m / 1_000_000
        + total_comp_tok * args.completion_price_per_m / 1_000_000
    )
    scenario_counts: dict[str, int] = {}
    for r in valid_rows:
        scenario_counts[r["template"]] = scenario_counts.get(r["template"], 0) + 1

    summary = {
        "slice": args.slice_name,
        "provider": args.provider,
        "model": args.model,
        "count": len(valid_rows),
        "target": args.target,
        "attempts": total_attempts,
        "rejected": rejected,
        "prompt_tokens": total_prompt_tok,
        "completion_tokens": total_comp_tok,
        "api_cost_usd": round(prior_cost_usd + est_cost, 4),
        "cost_source": "provider_usage" if has_reported_cost else "token_estimate",
        "scenario_counts": dict(sorted(scenario_counts.items())),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if len(valid_rows) < args.target:
        raise SystemExit(f"Only generated {len(valid_rows)}/{args.target} valid rows!")


if __name__ == "__main__":
    main()
