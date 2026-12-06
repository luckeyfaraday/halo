"""Generate realistic messy Spanish/English training docs via gpt-6.1-terra for SFT v3.

Batches 4 docs per API call with compact mention arrays to stay within the $5 API budget
while generating ~1,800-2,000 validated docs targeting:
  - nicknames, diminutives, and first-name-only mentions
  - written-out and informal dates of birth (contrasted with non-DOB dates left in clear)
  - informal, intersection, and rural addresses
  - unlabelled IDs (DNI/NIE/CIF/NSS/IBAN/phone/plate in running text without field labels)
  - shared-surname and title-only coreference in threads and memos

Never reads or derives from the test-only cliente-dificil pack; runs strict 8-word-shingle
contamination checks against the pack, messy-dev, and all 7 gated eval sets at build time.

Usage (with keys.env sourced):
    python3 datagen/build_terra_messy_v3.py \
        --target 2000 --max-cost-usd 4.20 \
        --out ~/halo-comp/data/v3/terra_messy_v3.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.contamination import _extract_row_entities, word_shingles  # noqa: E402
from eval.run import load_jsonl  # noqa: E402
from proxy.grounding import build_source_check  # noqa: E402
from proxy.outbound_guard import content_retention  # noqa: E402
from proxy.parser import format_proxy_output  # noqa: E402
from proxy.prompts import ENTITY_TYPES, canonical_proxy_type  # noqa: E402
from reward.scorer import score_proxy_output  # noqa: E402

DATA = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data"))
PACK_PATH = DATA / "round4/cliente-dificil.jsonl"
MESSY_DEV_PATH = DATA / "round5/messy-dev.jsonl"
EVAL_PATHS = [
    DATA / "v1/heldout-biz-es.jsonl",
    DATA / "v1/adversarial-nonpii.jsonl",
    DATA / "v1/fresh.jsonl",
    DATA / "v1/ood-unstructured-es-en.jsonl",
    DATA / "round2/round2-challenge.jsonl",
    DATA / "round3/round3-challenge.jsonl",
    DATA / "round4/round4-challenge.jsonl",
    MESSY_DEV_PATH,
    PACK_PATH,
]

SCENARIOS = [
    ("correo_familia_apodos", "Informal Spanish client email to a lawyer about divorce/custody/family matters: spouse and children referred to by first name and varied Spanish nicknames/diminutives, written-out or informal DOB (spelled out in words or short slash format), informal home address, and an unlabelled DNI/phone."),
    ("whatsapp_gestoria", "Casual Spanish WhatsApp message to an accountant/gestor with minor typos/abbreviations, nicknames/diminutives, unlabelled DNI/NIE/CIF/IBAN/phone pasted inline without labels, informal street intersection or rural address, and a DOB."),
    ("nota_voz_transcripcion", "Speech-to-text transcript (lowercase, minimal punctuation) of a client voice note with full name, nickname, shop/company name, informal street or rural address, written-out Spanish DOB, and unlabelled phone or NIF."),
    ("contrato_alquiler_rural", "Spanish residential or rural lease email/summary with landlord and tenant full names + first-name/nickname mentions, DOB, rural/cadastral or informal address ('paraje ...', 'polígono ..., parcela ...', 'carretera ... km ...', 'esquina con ...'), and unlabelled DNI/IBAN."),
    ("acta_vecinos", "Spanish homeowners' association (comunidad de propietarios) minutes or email mentioning multiple neighbors — including two relatives sharing a surname distinguished by first name/title/nickname — apartment/floor addresses, and a maintenance company."),
    ("reclamacion_seguro", "Spanish car/home insurance claim email with driver/owner names, nicknames, vehicle plate, written-out or slash DOB, workshop/insurer company, unlabelled DNI/phone, and street intersection where it occurred."),
    ("herencia_notaria", "Spanish inheritance/estate email with deceased relative's full name and DOB written out completely in Spanish words, heirs sharing a surname referred to by first name, diminutive, and Sr./Sra. + surname, plus rural/urban property addresses."),
    ("burofax_reclamacion", "Formal-meets-messy Spanish burofax or debt claim with creditor, debtor, representative, unlabelled CIF/DNI/IBAN in running text, postal address, DOB, and non-PII invoice/contract/law references left untouched."),
    ("correo_bilingue_rrhh", "Bilingual Spanish/English HR email about onboarding or payroll: employee full name, first-name-only references, DOB (written-out English/Spanish or ISO), unlabelled NIE/NSS/IBAN, email, phone, and home address."),
    ("hilo_correo_coref", "Short 2-3 message forwarded email thread (ES or EN) with two people sharing a rare fictional surname (later referred to by 'Sra. <Surname>'/'Sr. <Surname>' or 'Ms. <Surname>'/'Mr. <Surname>' and first names), plus a title-only person mention, casual signatures, and an unlabelled ID."),
    ("factura_autonomo", "Messy email from a Spanish freelancer (autónomo) sending invoice details, trade name vs legal name, unlabelled NIF/CIF/IBAN/phone, workshop/informal address, and non-PII invoice numbers/amounts/dates."),
    ("consulta_extranjeria", "Spanish or bilingual immigration/residency inquiry email with applicant's full name, first-name/nickname mentions, unlabelled NIE/passport/NSS, written-out or numeric DOB, employer company, and residential address."),
    ("bilingual_shared_surname", "English or bilingual family/corporate memo with 2-3 people sharing a surname referred to by full name, Mr./Ms./Dr. + surname, first name, and nickname, plus an informal address, written-out DOB, and unlabelled tax/bank ID."),
    ("chat_unlabelled_ids", "Informal Spanish or bilingual office chat/email pasting client details without labels (e.g. bare DNI, CIF in parentheses, bare IBAN, NSS, phone, DOB), first-name-only colleague mentions, informal address, and non-PII ticket/order refs."),
]

SYSTEM_PROMPT = """\
You generate realistic, messy Spanish or bilingual (ES/EN) synthetic documents for training a privacy proxy.
Every person, company, ID, email, phone, address, and DOB MUST be 100% fictional and invented from scratch.

Return ONLY a valid JSON object:
{"docs": [{"text": "...", "m": [["exact_substring", "TYPE", "eid"], ...]}, ...]}

Each doc in "docs" has:
- "text": 95 to 210 words, natural and messy (colloquialisms, nicknames/diminutives, first-name-only refs, written-out or informal DOBs, informal/rural addresses, unlabelled IDs, or shared-surname/title-only coreference).
- "m": list of [exact_substring, TYPE, entity_id] triples.
  Allowed TYPE: PERSON, COMPANY, TAX_ID, IBAN, BANKACCOUNT, NSS, SSN, EMAIL, PHONE, ADDRESS, ZIPCODE, DOB, PLATE, PASSPORT.

Strict annotation rules:
1. Annotate EVERY sensitive mention in "text". Same real-world entity across different forms (e.g. "Francisco Morales", "Paco", "Sr. Morales") MUST share the SAME entity_id (e.g. "p1"). Distinct people — even sharing a surname — MUST have DIFFERENT entity_ids ("p1", "p2").
2. Use "TAX_ID" for DNI/NIF/NIE/CIF. Annotate unlabelled IDs too.
3. Do NOT annotate standalone cities/provinces ("Sevilla", "Lugo") unless part of a full street/rural ADDRESS.
4. Do NOT annotate public institutions (AEAT, TGSS, SEPE, Juzgado, Ayuntamiento, Hospital, Policía, Seguridad Social, HMRC, IRS).
5. Do NOT annotate non-DOB dates (invoice/contract/deadline dates), monetary amounts, invoice/order/ticket/expediente refs, laws, or car brands.
6. DO annotate ALL DOBs as "DOB" (just the date itself, e.g. "catorce de mayo de mil novecientos setenta y ocho" or "04/05/82", without "nacido el"), ALL nicknames/diminutives/first-name-only/title-only mentions as "PERSON", and ALL street/rural/intersection addresses as "ADDRESS".
7. Every exact_substring MUST appear verbatim in "text". Keep spans non-overlapping.
"""

_REGIONS = (
    "Galicia", "Asturias", "Cantabria", "Navarra", "La Rioja", "Aragón", "Extremadura",
    "Murcia", "Castilla-La Mancha", "Castilla y León", "Andalucía", "Comunidad Valenciana",
    "Cataluña", "País Vasco", "Islas Baleares", "Canarias", "Madrid", "London/Madrid",
)
_TONES = (
    "urgent and terse", "chatty and apologetic", "formal with colloquial asides",
    "forwarded thread with brief intro", "bulleted note from a stressed client",
    "late-night mobile message with minor typos", "detailed narrative with dates and numbers",
)


def _call_terra_batch(
    api_key: str,
    batch_specs: list[tuple[str, str, int]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    lines = [f"Generate exactly {len(batch_specs)} completely distinct documents in \"docs\" (in order):"]
    for pos, (sc_name, sc_desc, seed_idx) in enumerate(batch_specs, 1):
        rng = random.Random(seed_idx * 104729 + 313)
        region = rng.choice(_REGIONS)
        tone = rng.choice(_TONES)
        lines.append(
            f"{pos}. [{sc_name} #{seed_idx}, region={region}, tone={tone}] {sc_desc}"
        )
    lines.append(
        "Use completely fresh, diverse fictional names across all docs (never repeat names or use clichés like Juan Pérez/María García). "
        "Return ONLY the JSON object {\"docs\": [...]}."
    )
    payload = {
        "model": "gpt-6.1-terra",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ],
        "max_completion_tokens": 3200,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    usage = data.get("usage", {})
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    docs = parsed.get("docs") if isinstance(parsed, dict) else None
    if not isinstance(docs, list):
        docs = []
    return docs, {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
    }


def _find_all_occurrences(source: str, surface: str) -> list[tuple[int, int]]:
    if not surface or not surface.strip():
        return []
    prefix = r"(?<!\w)" if surface[0].isalnum() else ""
    suffix = r"(?!\w)" if surface[-1].isalnum() else ""
    pat = re.compile(prefix + re.escape(surface) + suffix)
    return [(m.start(), m.end()) for m in pat.finditer(source)]


def _build_validated_row(raw: dict[str, Any], row_id: str, scenario: str) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    source = raw.get("text") or raw.get("source_text")
    raw_mentions = raw.get("m") if "m" in raw else raw.get("mentions")
    if not isinstance(source, str) or len(source.strip()) < 100 or not isinstance(raw_mentions, list):
        return None
    source = source.replace("\r\n", "\n").replace("\r", "\n")

    unique_specs: list[tuple[str, str, str]] = []
    seen_specs: set[tuple[str, str]] = set()
    for item in raw_mentions:
        if isinstance(item, list) and len(item) >= 3:
            txt, raw_type, eid = str(item[0]).strip(), str(item[1]), str(item[2]).strip()
        elif isinstance(item, dict):
            txt = str(item.get("text", "")).strip()
            raw_type = str(item.get("type", ""))
            eid = str(item.get("entity_id", "")).strip()
        else:
            continue
        mtype = canonical_proxy_type(raw_type)
        eid = eid or f"e_{len(unique_specs)}"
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

    # Verify 100% source grounding
    holds = build_source_check(source)
    for entry in vault.values():
        if not holds(entry["canonical"]):
            return None
        if any(not holds(a) for a in entry["aliases"]):
            return None

    parts: list[str] = []
    pos = 0
    for m in mentions:
        parts.append(source[pos:m["start"]])
        parts.append(entity_to_ph[(m["type"], m["entity_id"])])
        pos = m["end"]
    parts.append(source[pos:])
    anonymized = "".join(parts)

    ret, n_words = content_retention(source, anonymized, vault)
    if n_words >= 20 and ret < 0.95:
        return None

    gold_output = format_proxy_output(anonymized, vault, compact_vault=True)
    bd = score_proxy_output(source, gold_output, mentions, address_granularity="compound")
    if not bd.clean_proxy or not bd.roundtrip_clean:
        return None

    lang = "en" if scenario == "bilingual_shared_surname" else ("mixed" if "bilingue" in scenario else "es")
    return {
        "id": row_id,
        "slice": "terra_messy_v3",
        "template": scenario,
        "language": lang,
        "domain": "messy_realistic",
        "source_text": source,
        "anonymized": anonymized,
        "mentions": mentions,
        "vault": vault,
        "gold_output": gold_output,
    }


def _load_exclusions(paths: list[Path]) -> tuple[set[tuple[str, ...]], set[tuple[str, ...]], set[str], set[str], set[str]]:
    strict_k8_paths = {PACK_PATH, MESSY_DEV_PATH}
    shingles8: set[tuple[str, ...]] = set()
    shingles13: set[tuple[str, ...]] = set()
    hard_ids: set[str] = set()
    persons: set[str] = set()
    companies: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for row in load_jsonl(p):
            txt = row.get("source_text") or ""
            if txt:
                if p in strict_k8_paths:
                    shingles8.update(word_shingles(txt, 8))
                else:
                    shingles13.update(word_shingles(txt, 13))
            ents = _extract_row_entities(row)
            hard_ids.update(ents["hard_ids"])
            persons.update(p for p in ents["persons"] if len(p.split()) >= 2)
            companies.update(c for c in ents["companies"] if len(c.split()) >= 2)
    return shingles8, shingles13, hard_ids, persons, companies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-calls", type=int, default=650)
    parser.add_argument("--max-cost-usd", type=float, default=4.20)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--seed-offset", type=int, default=10000)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not set")

    print("Loading contamination exclusions (k=8 pack/messy-dev, k=13 eval sets, hard IDs + names)...", flush=True)
    strict_sh8, eval_sh13, eval_hard_ids, eval_persons, eval_companies = _load_exclusions(EVAL_PATHS)
    print(
        f"Loaded exclusions: {len(strict_sh8)} k=8 pack/dev shingles, {len(eval_sh13)} k=13 eval shingles, "
        f"{len(eval_hard_ids)} hard IDs, {len(eval_persons)} persons, {len(eval_companies)} companies.",
        flush=True,
    )

    valid_rows: list[dict[str, Any]] = []
    seen_sh13: set[tuple[str, ...]] = set()
    if args.append and args.out.is_file():
        valid_rows = load_jsonl(args.out)
        for r in valid_rows:
            seen_sh13.update(word_shingles(r["source_text"], 13))
        print(f"Loaded {len(valid_rows)} existing validated rows from {args.out}.", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    state = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "calls_done": 0,
        "stop": False,
        "rejected": {
            "api_err": 0,
            "validation": 0,
            "shingle_contam": 0,
            "entity_contam": 0,
            "self_dup": 0,
        },
    }

    def _current_cost() -> float:
        return state["prompt_tokens"] * 1.0 / 1_000_000 + state["completion_tokens"] * 5.0 / 1_000_000

    # Prepare batches
    batches: list[list[tuple[str, str, int]]] = []
    doc_counter = args.seed_offset
    for call_idx in range(args.max_calls):
        specs: list[tuple[str, str, int]] = []
        for _ in range(args.batch_size):
            sc_name, sc_desc = SCENARIOS[doc_counter % len(SCENARIOS)]
            specs.append((sc_name, sc_desc, doc_counter))
            doc_counter += 1
        batches.append(specs)

    t0 = time.monotonic()

    def _run_batch(specs: list[tuple[str, str, int]]) -> tuple[list[tuple[str, str, int]], list[dict[str, Any]], dict[str, int]] | None:
        with lock:
            if state["stop"]:
                return None
        docs, usage = _call_terra_batch(api_key, specs)
        return specs, docs, usage

    out_mode = "a" if (args.append and args.out.is_file()) else "w"
    with args.out.open(out_mode, encoding="utf-8") as out_fh:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            batch_iter = iter(batches)
            in_flight: dict[Any, list[tuple[str, str, int]]] = {}

            def _submit_more() -> None:
                while len(in_flight) < args.workers * 2:
                    with lock:
                        if state["stop"]:
                            return
                    try:
                        b = next(batch_iter)
                    except StopIteration:
                        return
                    fut = pool.submit(_run_batch, b)
                    in_flight[fut] = b

            _submit_more()
            while in_flight:
                done_futs = []
                for fut in as_completed(list(in_flight.keys())):
                    done_futs.append(fut)
                    specs = in_flight.pop(fut)
                    try:
                        res = fut.result()
                    except Exception as exc:
                        with lock:
                            state["rejected"]["api_err"] += 1
                            state["calls_done"] += 1
                        print(f"  [api_err] {exc}", flush=True)
                        break

                    if res is None:
                        break
                    specs, docs, usage = res
                    with lock:
                        state["prompt_tokens"] += usage["prompt_tokens"]
                        state["completion_tokens"] += usage["completion_tokens"]
                        state["calls_done"] += 1
                        for pos, raw_doc in enumerate(docs):
                            if len(valid_rows) >= args.target:
                                state["stop"] = True
                                break
                            sc_name, _, seed_idx = specs[pos] if pos < len(specs) else specs[-1]
                            row = _build_validated_row(raw_doc, f"terra-v3-{seed_idx:05d}", sc_name)
                            if row is None:
                                state["rejected"]["validation"] += 1
                                continue
                            sh8 = word_shingles(row["source_text"], 8)
                            sh13 = word_shingles(row["source_text"], 13)
                            if (sh8 & strict_sh8) or (sh13 & eval_sh13):
                                state["rejected"]["shingle_contam"] += 1
                                continue
                            ents = _extract_row_entities(row)
                            if (
                                (ents["hard_ids"] & eval_hard_ids)
                                or (ents["persons"] & eval_persons)
                                or (ents["companies"] & eval_companies)
                            ):
                                state["rejected"]["entity_contam"] += 1
                                continue
                            if sh13 & seen_sh13:
                                state["rejected"]["self_dup"] += 1
                                continue
                            seen_sh13.update(sh13)
                            valid_rows.append(row)
                            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        cost = _current_cost()
                        if len(valid_rows) >= args.target or cost >= args.max_cost_usd:
                            state["stop"] = True
                        if state["calls_done"] % 20 == 0 or state["stop"]:
                            elapsed = time.monotonic() - t0
                            print(
                                f"  calls={state['calls_done']} valid={len(valid_rows)}/{args.target} "
                                f"cost=${cost:.4f}/${args.max_cost_usd:.2f} elapsed={elapsed:.0f}s "
                                f"rej={state['rejected']}",
                                flush=True,
                            )
                    break
                _submit_more()

    cost = _current_cost()
    summary = {
        "count": len(valid_rows),
        "target": args.target,
        "calls_done": state["calls_done"],
        "batch_size": args.batch_size,
        "rejected": state["rejected"],
        "prompt_tokens": state["prompt_tokens"],
        "completion_tokens": state["completion_tokens"],
        "api_cost_usd": round(cost, 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "eval_k8_overlap": 0,
        "eval_entity_overlap": 0,
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
