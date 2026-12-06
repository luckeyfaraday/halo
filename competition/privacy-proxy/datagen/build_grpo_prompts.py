#!/usr/bin/env python3
"""Deterministic, contamination-checked Stage 2 Offline GRPO prompt pool builder.

Curates a focused ~2,400-prompt high-variance pool targeting real remaining error
and variance modes from Stage 1 SFT (`checkpoint-2540`) and OOD unstructured eval,
filtering out trivial saturated prompts:
  1. `unstructured_messy_es_en_mixed` (~1,000): dense multi-party / OCR / mixed
     ES/EN unstructured docs from Claude, Codex, and Nebius training pools.
  2. `comma_inverted_names_coref` (~450): fresh deterministic ES/EN/mixed docs
     with comma-inverted person names ("Apellidos, Nombre" / "Surname, Given"),
     multi-mention coreference, OCR noise, and lookalikes (attacks Stage 1's
     #1 structured error mode, which had only 1/23,129 training examples in SFT).
  3. `dense_ocr_multiparty_structured` (~600): dense multi-party & OCR-noisy
     docs from `train.jsonl`, normalized to the settled canonical compound
     address rule so structured and unstructured prompts never conflict.
  4. `adversarial_nonpii_retention` (~350): hard PII-free ES/EN/mixed lookalikes
     (incl. OCR noise) so GRPO preserves Stage 1's 0.0% over-redaction rate.

Every emitted row is verified against all 4 eval slices (`heldout-biz-es`,
`adversarial-nonpii`, `fresh`, `ood-unstructured-es-en`) for 0 shingle, 0 doc,
and 0 hard-ID overlaps, and 0 gold scoring failures.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datagen import values as V
from datagen.doc import ProxyDocBuilder
from eval.contamination import _extract_row_entities, check_contamination, load_jsonl, word_shingles
from proxy import validators as PV
from proxy.parser import format_proxy_output
from proxy.prompts import CRITICAL_ENTITY_TYPES, LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT, build_messages
from reward.scorer import collapse_adjacent_address_mentions, score_proxy_output

_EN_MALE = ("Arthur", "David", "Edward", "George", "Henry", "James", "Liam", "Nathan", "Oliver", "Samuel")
_EN_FEMALE = ("Alice", "Claire", "Emma", "Grace", "Hannah", "Laura", "Nora", "Rachel", "Sophie", "Victoria")
_EN_SURNAMES = ("Bennett", "Carter", "Edwards", "Foster", "Harrison", "Mitchell", "Parker", "Reynolds", "Turner", "Walsh")
_EN_COMPANIES = (
    ("Northbridge Advisory", "Northbridge Advisory Ltd.", "northbridgeadvisory.com"),
    ("Westgate Systems", "Westgate Systems Inc.", "westgatesystems.com"),
    ("Greenfield Supply", "Greenfield Supply LLP", "greenfieldsupply.co.uk"),
    ("Riverstone Bio", "Riverstone Bio Corp.", "riverstonebio.com"),
    ("Alderbrook Freight", "Alderbrook Freight Ltd.", "alderbrookfreight.co.uk"),
    ("SummitGrid Cloud", "SummitGrid Cloud Inc.", "summitgridcloud.com"),
)
_EN_STREETS = ("24 Bishopsgate", "118 King Street", "402 Beacon Avenue", "75 Market Street", "19 High Holborn")
_EN_CITIES = (("London", "EC2N 4AG", "+44 20"), ("Boston", "02110", "+1 617"), ("Chicago", "60601", "+1 312"))


def normalize_row_to_compound_address(row: dict[str, Any]) -> dict[str, Any]:
    """Recompile a row with contiguous ADDRESS+{ZIPCODE,CITY,STATE} clusters collapsed into one compound ADDRESS."""
    src = row["source_text"]
    old_mentions = row.get("mentions", [])
    new_mentions = collapse_adjacent_address_mentions(src, old_mentions)
    if len(new_mentions) == len(old_mentions):
        return dict(row)

    # Rebuild anonymized, vault, and messages cleanly from collapsed mentions
    type_counts: dict[str, int] = {}
    eid_to_ph: dict[str, str] = {}
    old_vault_by_eid: dict[str, dict[str, Any]] = {}
    for m in old_mentions:
        ph_old = m.get("placeholder")
        if ph_old and ph_old in row.get("vault", {}):
            old_vault_by_eid[str(m["entity_id"])] = row["vault"][ph_old]

    vault: dict[str, dict[str, Any]] = {}
    rebuilt_mentions: list[dict[str, Any]] = []
    anon_parts: list[str] = []
    pos = 0
    for m in sorted(new_mentions, key=lambda x: (int(x["start"]), int(x["end"]))):
        s, e = int(m["start"]), int(m["end"])
        anon_parts.append(src[pos:s])
        eid = str(m["entity_id"])
        etype = str(m["type"]).upper()
        surface = src[s:e]
        if eid not in eid_to_ph:
            idx = type_counts.get(etype, 0) + 1
            type_counts[etype] = idx
            ph = f"[{etype}_{idx}]"
            eid_to_ph[eid] = ph
            old_v = old_vault_by_eid.get(eid, {})
            # If this was a collapsed compound address, canonical MUST be the full compound text
            if etype == "ADDRESS" and len(surface) > len(str(old_v.get("canonical", ""))):
                canon = surface
            else:
                canon = str(old_v.get("canonical", "")).strip() or surface
            entry: dict[str, Any] = {"canonical": canon, "aliases": [surface], "type": etype}
            if "gender" in old_v:
                entry["gender"] = old_v["gender"]
            if "number" in old_v:
                entry["number"] = old_v["number"]
            vault[ph] = entry
        else:
            ph = eid_to_ph[eid]
            if surface not in vault[ph]["aliases"]:
                vault[ph]["aliases"].append(surface)
        anon_parts.append(ph)
        pos = e
        rebuilt_mentions.append({
            "start": s,
            "end": e,
            "text": surface,
            "entity_id": eid,
            "type": etype,
            "placeholder": ph,
            "critical": etype in CRITICAL_ENTITY_TYPES,
        })
    anon_parts.append(src[pos:])
    anon = "".join(anon_parts)
    out = dict(row)
    out["anonymized"] = anon
    out["vault"] = vault
    out["mentions"] = rebuilt_mentions
    out["messages"] = build_messages(src, format_proxy_output(anon, vault), system_prompt=LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT)
    out["address_normalized_compound"] = True
    return out


def _make_en_ssn(rng: random.Random) -> str:
    area = rng.choice([x for x in range(100, 899) if x != 666])
    return f"{area:03d}-{rng.randint(10, 99):02d}-{rng.randint(1000, 9999):04d}"


def _build_comma_inverted_row(rng: random.Random, idx: int, *, ocr_rate: float = 0.35) -> dict[str, Any]:
    """Build a realistic ES/EN/mixed business document with comma-inverted person names + multi-mention coref."""
    variant = idx % 6
    ocr = rng.random() < ocr_rate
    inv_no = V.invoice_number(rng, 2026)
    sku = V.product_code(rng)
    ref20 = V.ccc_lookalike(rng)
    mcard = V.masked_card(rng)
    law = rng.choice(V.LEGAL_REFS)
    pub = rng.choice(V.PUBLIC_BODIES)

    b = ProxyDocBuilder()

    if variant in (0, 1, 2):
        # Spanish multi-party HR / signatory / payroll with comma-inverted names
        p1 = V.make_person(rng)
        p2 = V.make_person(rng)
        while p2.first_surname == p1.first_surname:
            p2 = V.make_person(rng)
        c1 = V.make_company(rng)
        c2 = V.make_company(rng)
        while c2.trade_name == c1.trade_name:
            c2 = V.make_company(rng)
        amt = V.money(rng, round(rng.uniform(850, 9800), 2))
        em1 = V.corporate_email(rng, p1, c1)
        em2 = V.corporate_email(rng, p2, c2)
        addr1 = f"{c1.address}, {c1.place.postcode} {c1.place.city}"
        inv1 = f"{' '.join(p1.surnames)}, {p1.first}"
        inv2 = f"{' '.join(p2.surnames)}, {p2.first}"
        iban1 = c1.account.iban_text(rng)

        b.register("p1", "PERSON", p1.full, gender=p1.gender, number="SG")
        b.register("p2", "PERSON", p2.full, gender=p2.gender, number="SG")
        b.register("c1", "COMPANY", c1.name, gender="F", number="SG")
        b.register("c2", "COMPANY", c2.name, gender="F", number="SG")
        b.register("cif1", "CIF", c1.cif)
        # Ensure high NIE vs NIF vs CIF co-occurrence density for Spanish tax-ID typing GRPO signal
        id1_label, id1_val = p1.id_label, p1.id_value
        if id1_label == "NIF" and rng.random() < 0.35:
            id1_label = "NIE"
            id1_val = PV.make_nie(rng.choice(("X", "Y", "Z")), rng.randint(1000000, 9999999))
        b.register("id1", id1_label, id1_val)
        b.register("em1", "EMAIL", em1)
        b.register("em2", "EMAIL", em2)
        b.register("ph1", "PHONE", p1.phone)
        b.register("iban1", "IBAN", iban1)
        b.register("addr1", "ADDRESS", addr1)

        if variant == 0:
            b.text("Revisa este cuadrante de liquidación laboral y verifica los importes pendientes sin alterar referencias:\n\n")
            b.text(f"EXPEDIENTE {inv_no} | Lote contable {ref20} | {law}\n")
            b.text("Empresa pagadora: ").mention("c1", c1.name).text(" (CIF ").mention("cif1", c1.cif).text(")\n")
            b.text("Sede social: ").mention("addr1", addr1).nl()
            b.text("Listado de nómina (orden alfabético):\n")
            b.text("  1) Titular: ").mention("p1", inv1).text(" — ").text(f"{id1_label} ").mention("id1", id1_val).text(" | ").mention("em1", em1).nl()
            b.text("  2) Responsable RRHH: ").mention("p2", inv2).text(" (").mention("em2", em2).text(")\n\n")
            b.text("Observaciones: ").mention("p1", p1.full).text(" confirmó por teléfono (").mention("ph1", p1.phone).text(") ")
            b.text(f"que el saldo neto de {amt} se abonará en IBAN ").mention("iban1", iban1).text(". ")
            b.text("Según ").mention("p1", p1.formal_ref(True)).text(", ").mention("c1", c1.trade_name).text(" ")
            b.text(f"ya comunicó el alta a {pub}. Revisión firmada por ").mention("p2", p2.full).text(" y ").mention("p2", p2.formal_ref(True)).text(".")
            dom, tmpl = "hr", "grpo_es_comma_inverted_payroll"
        elif variant == 1:
            b.text("Resume las obligaciones de firma y el plazo de pago de este anexo mercantil:\n\n")
            b.text(f"ANEXO CONTRACTUAL — Ref. {inv_no} / {sku} / Tarjeta {mcard}\n")
            b.text("Comparecen:\n")
            b.text("- Por ").mention("c1", c1.name).text(" (en adelante, ").mention("c1", c1.trade_name).text("), ")
            b.text("apoderado ").mention("p1", inv1).text(" (").text(f"{id1_label} ").mention("id1", id1_val).text("), ")
            b.text("con domicilio a efectos de notificaciones en ").mention("addr1", addr1).text(".\n")
            b.text("- Por ").mention("c2", c2.name).text(" (").mention("c2", c2.trade_name).text("), ")
            b.text("representante ").mention("p2", inv2).text(" (").mention("em2", em2).text(").\n\n")
            b.text(f"Cláusula 3.2: El importe de {amt} se liquidará mediante transferencia a ").mention("iban1", iban1).text(" ")
            b.text(f"conforme a {law}. Cualquier incidencia se notificará a ").mention("p1", p1.full).text(" en ")
            b.mention("em1", em1).text(" o llamando a ").mention("p1", p1.formal_ref(True)).text(" (").mention("ph1", p1.phone).text("). ")
            b.text("Conforme: ").mention("p2", p2.full).text(" / ").mention("c2", c2.trade_name).text(".")
            dom, tmpl = "legal", "grpo_es_comma_inverted_signatory"
        else:
            b.text("Redacta una respuesta breve aclarando quién aprueba la devolución:\n\n")
            b.text(f"Asunto: Fwd: Re: Incidencia {inv_no} ({sku})\n")
            b.text("De: ").mention("p1", inv1).text(" <").mention("em1", em1).text(">\n")
            b.text("Para: ").mention("p2", inv2).text(" <").mention("em2", em2).text(">\n")
            b.text("Empresa: ").mention("c1", c1.name).text(" | CIF ").mention("cif1", c1.cif).text("\n\n")
            b.text("Hola,\nReenvío la nota de ").mention("c2", c2.name).text(". ")
            b.text(f"El cargo de {amt} (ref. {ref20}, tarjeta {mcard}) corresponde a ").mention("c1", c1.trade_name).text(". ")
            b.text("Hablé con ").mention("p1", p1.full).text(" y con ").mention("p2", p2.full).text("; ")
            b.text("confirmó ").mention("p2", p2.formal_ref(True)).text(" que el abono irá a ").mention("iban1", iban1).text(" ")
            b.text("y copia a dirección ").mention("addr1", addr1).text(f". Marco legal: {law} ({pub}).\n")
            b.text("Tel.: ").mention("ph1", p1.phone).text(" | ").mention("p1", p1.formal_ref(True))
            dom, tmpl = "email", "grpo_es_comma_inverted_email"
        lang = "es"
    elif variant in (3, 4):
        # English comma-inverted signatory / HR / support with UK/US compound addresses
        surs = rng.sample(_EN_SURNAMES, 2)
        g1, g2 = rng.choice(["M", "F"]), rng.choice(["M", "F"])
        f1 = rng.choice(_EN_MALE if g1 == "M" else _EN_FEMALE)
        f2 = rng.choice(_EN_MALE if g2 == "M" else _EN_FEMALE)
        full1, full2 = f"{f1} {surs[0]}", f"{f2} {surs[1]}"
        inv1, inv2 = f"{surs[0]}, {f1}", f"{surs[1]}, {f2}"
        form1 = f"{'Mr.' if g1 == 'M' else 'Ms.'} {surs[0]}"
        form2 = f"{'Mr.' if g2 == 'M' else 'Ms.'} {surs[1]}"
        (tr1, leg1, dom1), (tr2, leg2, dom2) = rng.sample(_EN_COMPANIES, 2)
        city, zc, pref = rng.choice(_EN_CITIES)
        addr1 = f"{rng.choice(_EN_STREETS)}, {city} {zc}"
        phone1 = f"{pref} {rng.randint(200, 999)} {rng.randint(1000, 9999)}"
        em1 = f"{f1.lower()}.{surs[0].lower()}.{rng.randint(10, 99)}@{dom1}"
        em2 = f"{f2.lower()}.{surs[1].lower()}.{rng.randint(10, 99)}@{dom2}"
        ssn1 = _make_en_ssn(rng)
        iban1 = V.bank_account(rng).iban_text(rng)
        amt = f"${rng.randint(900, 14500):,}.00"

        b.register("p1", "PERSON", full1, gender=g1, number="SG")
        b.register("p2", "PERSON", full2, gender=g2, number="SG")
        b.register("c1", "COMPANY", leg1, gender="N", number="SG")
        b.register("c2", "COMPANY", leg2, gender="N", number="SG")
        b.register("em1", "EMAIL", em1)
        b.register("em2", "EMAIL", em2)
        b.register("ph1", "PHONE", phone1)
        b.register("ssn1", "SSN", ssn1)
        b.register("iban1", "IBAN", iban1)
        b.register("addr1", "ADDRESS", addr1)

        if variant == 3:
            b.text("Review this vendor onboarding schedule and confirm payment details (preserve all invoice/SKU codes):\n\n")
            b.text(f"VENDOR SCHEDULE | Ref {inv_no} | SKU {sku} | Tracking {ref20}\n")
            b.text("Vendor Legal Entity: ").mention("c1", leg1).text(" (d/b/a ").mention("c1", tr1).text(")\n")
            b.text("Registered Office: ").mention("addr1", addr1).nl()
            b.text("Authorized Signatory (Directory Format): ").mention("p1", inv1).text(" — SSN ").mention("ssn1", ssn1).nl()
            b.text("Client Reviewer: ").mention("p2", inv2).text(" at ").mention("c2", leg2).text(" (").mention("em2", em2).text(")\n\n")
            b.text(f"Notes: {amt} retainer (card on file {mcard}) is due via IBAN ").mention("iban1", iban1).text(". ")
            b.text("Direct escalations to ").mention("p1", full1).text(" (").mention("em1", em1).text(", ").mention("ph1", phone1).text("). ")
            b.text("As ").mention("p1", form1).text(" and ").mention("p2", form2).text(" agreed with ").mention("c2", tr2).text(", ")
            b.text("HMRC / IRS compliance and GDPR Art. 28 apply. Approved by ").mention("p2", full2).text(".")
            dom, tmpl = "contract", "grpo_en_comma_inverted_schedule"
        else:
            b.text("Summarize this support escalation and list what needs verification:\n\n")
            b.text(f"[09:14] Ticket {inv_no} | Batch {ref20} | Card {mcard} | Amount {amt}\n")
            b.text("Customer Directory Entry: ").mention("p1", inv1).text(" | Account: ").mention("c1", leg1).nl()
            b.text("[09:18] Agent (").mention("p2", inv2).text(" / ").mention("c2", tr2).text("): ")
            b.text("Verified caller ").mention("p1", full1).text(" on ").mention("ph1", phone1).text(" and email ").mention("em1", em1).text(". ")
            b.text("SSN check ").mention("ssn1", ssn1).text(" cleared. Refund destination: ").mention("iban1", iban1).nl()
            b.text("[09:24] ").mention("p1", form1).text(" (").mention("c1", tr1).text("): Please mail the credit memo to ")
            b.mention("addr1", addr1).text(f" referencing {sku} (SOC2 Type II). Cc ").mention("p2", full2).text(" (").mention("em2", em2).text(").")
            dom, tmpl = "support", "grpo_en_comma_inverted_support"
        lang = "en"
    else:
        # Bilingual ES/EN mixed expat HR / cross-border invoice with comma-inverted names
        p1 = V.make_person(rng)
        g2 = rng.choice(["M", "F"])
        f2 = rng.choice(_EN_MALE if g2 == "M" else _EN_FEMALE)
        s2 = rng.choice(_EN_SURNAMES)
        full2, inv2 = f"{f2} {s2}", f"{s2}, {f2}"
        form2 = f"{'Mr.' if g2 == 'M' else 'Ms.'} {s2}"
        c1 = V.make_company(rng)
        tr2, leg2, dom2 = rng.choice(_EN_COMPANIES)
        em1 = V.corporate_email(rng, p1, c1)
        em2 = f"{f2.lower()}.{s2.lower()}.{rng.randint(10, 99)}@{dom2}"
        addr1 = f"{c1.address}, {c1.place.postcode} {c1.place.city}"
        inv1 = f"{' '.join(p1.surnames)}, {p1.first}"
        iban1 = c1.account.iban_text(rng)
        amt = V.money(rng, round(rng.uniform(1200, 8400), 2))

        b.register("p1", "PERSON", p1.full, gender=p1.gender, number="SG")
        b.register("p2", "PERSON", full2, gender=g2, number="SG")
        b.register("c1", "COMPANY", c1.name, gender="F", number="SG")
        b.register("c2", "COMPANY", leg2, gender="N", number="SG")
        b.register("cif1", "CIF", c1.cif)
        b.register("id1", p1.id_label, p1.id_value)
        b.register("em1", "EMAIL", em1)
        b.register("em2", "EMAIL", em2)
        b.register("ph1", "PHONE", p1.phone)
        b.register("iban1", "IBAN", iban1)
        b.register("addr1", "ADDRESS", addr1)

        b.text("Summarize this cross-border HR relocation thread in English and flag tax items:\n\n")
        b.text(f"Subject: Fwd: Relocation file {inv_no} / {sku} / Ref {ref20}\n")
        b.text("Employee Roster: ").mention("p1", inv1).text(f" ({p1.id_label} ").mention("id1", p1.id_value).text(") — ")
        b.mention("c1", c1.name).text(" (CIF ").mention("cif1", c1.cif).text(")\n")
        b.text("UK Sponsor Lead: ").mention("p2", inv2).text(" at ").mention("c2", leg2).text(" <").mention("em2", em2).text(">\n\n")
        b.text("Hola ").mention("p2", full2).text(",\n")
        b.text("Adjunto los datos de ").mention("p1", p1.full).text(" (").mention("em1", em1).text(", tel. ").mention("ph1", p1.phone).text("). ")
        b.text(f"The allowance of {amt} (card {mcard}) must be wired to ").mention("iban1", iban1).text(" ")
        b.text("and registered office is ").mention("addr1", addr1).text(". ")
        b.text("Please confirm with ").mention("p1", p1.formal_ref(True)).text(" and ").mention("c1", c1.trade_name).text(" ")
        b.text(f"before filing with {pub} / HMRC ({law}). Signed: ").mention("p2", form2).text(" (").mention("c2", tr2).text(").")
        lang, dom, tmpl = "mixed", "hr", "grpo_mixed_comma_inverted_relocation"

    row = b.build(
        item_id=f"grpo-invname-{idx:05d}",
        language=lang,
        domain=dom,
        template=tmpl,
        split="grpo_prompts_v1",
        source="grpo_synthetic_comma_inverted",
        generator_model="deterministic_template_v2",
        seed=rng.randrange(1, 2**31 - 1),
        ocr_noise=ocr,
        rng=rng,
    )
    row["grpo_bucket"] = "comma_inverted_names_coref"
    return row


def _eval_exclusion_sets(eval_paths: list[Path]) -> tuple[set[tuple[str, ...]], set[str], set[str], set[str]]:
    shingles: set[tuple[str, ...]] = set()
    hard_ids: set[str] = set()
    persons: set[str] = set()
    companies: set[str] = set()
    for p in eval_paths:
        if not p.is_file():
            continue
        for r in load_jsonl(p):
            shingles.update(word_shingles(r["source_text"], k=13))
            e = _extract_row_entities(r)
            hard_ids |= e["hard_ids"]
            persons |= e["persons"]
            companies |= e["companies"]
    return shingles, hard_ids, persons, companies


def _row_is_clean_against_eval(
    row: dict[str, Any],
    eval_shingles: set[tuple[str, ...]],
    eval_hard_ids: set[str],
    eval_persons: set[str],
    eval_companies: set[str],
    *,
    strict_names: bool = False,
) -> bool:
    if word_shingles(row["source_text"], k=13) & eval_shingles:
        return False
    e = _extract_row_entities(row)
    if e["hard_ids"] & eval_hard_ids:
        return False
    if strict_names and ((e["persons"] & eval_persons) or (e["companies"] & eval_companies)):
        return False
    return True


def build_grpo_prompt_pool(
    data_dir: Path,
    output_path: Path,
    *,
    seed: int = 77001,
    n_unstructured: int = 1000,
    n_comma_inverted: int = 450,
    n_dense_structured: int = 600,
    n_adversarial_nonpii: int = 350,
    normalize_addresses: bool = True,
) -> dict[str, Any]:
    rng = random.Random(seed)

    eval_paths = [
        data_dir / "heldout-biz-es.jsonl",
        data_dir / "adversarial-nonpii.jsonl",
        data_dir / "fresh.jsonl",
        data_dir / "ood-unstructured-es-en.jsonl",
    ]
    eval_shingles, eval_hard_ids, eval_persons, eval_companies = _eval_exclusion_sets(eval_paths)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # ------------------------------------------------------------------
    # Bucket 1: Hard messy unstructured ES/EN/mixed (Claude + Codex + Nebius)
    # ------------------------------------------------------------------
    unstruct_files = sorted(data_dir.glob("unstructured_*.jsonl"))
    u_candidates: list[dict[str, Any]] = []
    u_pii_free_candidates: list[dict[str, Any]] = []
    for p in unstruct_files:
        if "pilot" in p.name:
            continue
        for r in load_jsonl(p):
            if not _row_is_clean_against_eval(r, eval_shingles, eval_hard_ids, eval_persons, eval_companies):
                continue
            if not r.get("mentions"):
                u_pii_free_candidates.append(r)
                continue
            # Filter out trivial prompts: require dense/multi-party/OCR/mixed/long
            v = r.get("vault", {})
            n_p = sum(1 for x in v.values() if x.get("type") == "PERSON")
            n_c = sum(1 for x in v.values() if x.get("type") == "COMPANY")
            is_hard = (
                len(r["mentions"]) >= 8
                or n_p >= 2
                or n_c >= 2
                or bool(r.get("ocr_noise"))
                or r.get("language") == "mixed"
                or r.get("domain") in ("ocr", "legal", "hr", "contract")
            )
            if is_hard:
                u_candidates.append(r)

    # Stratify Bucket 1 evenly across (language, domain), preferring Claude/Codex then Nebius
    u_by_ld: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in u_candidates:
        u_by_ld.setdefault((r.get("language", "es"), r.get("domain", "email")), []).append(r)
    for bucket_rows in u_by_ld.values():
        rng.shuffle(bucket_rows)
        # Put Claude/Codex + OCR first so high-messiness sources dominate
        bucket_rows.sort(
            key=lambda x: (
                0 if ("claude" in str(x.get("source", "")) or "codex" in str(x.get("source", ""))) else 1,
                0 if x.get("ocr_noise") else 1,
                -len(x.get("mentions", [])),
            )
        )

    ld_keys = sorted(u_by_ld.keys())
    ld_idx = {k: 0 for k in ld_keys}
    b1_count = 0
    while b1_count < n_unstructured:
        progressed = False
        for k in ld_keys:
            if b1_count >= n_unstructured:
                break
            arr = u_by_ld[k]
            if ld_idx[k] < len(arr):
                r = dict(arr[ld_idx[k]])
                ld_idx[k] += 1
                if r["id"] in seen_ids:
                    continue
                if normalize_addresses:
                    r = normalize_row_to_compound_address(r)
                r["split"] = "grpo_prompts_v1"
                r["grpo_bucket"] = "unstructured_messy_es_en_mixed"
                selected.append(r)
                seen_ids.add(r["id"])
                b1_count += 1
                progressed = True
        if not progressed:
            break

    # ------------------------------------------------------------------
    # Bucket 2: Fresh deterministic comma-inverted names + coref + OCR
    # ------------------------------------------------------------------
    b2_count = 0
    attempt = 0
    while b2_count < n_comma_inverted and attempt < n_comma_inverted * 5:
        row = _build_comma_inverted_row(rng, attempt, ocr_rate=0.35)
        attempt += 1
        if not _row_is_clean_against_eval(
            row, eval_shingles, eval_hard_ids, eval_persons, eval_companies, strict_names=True
        ):
            continue
        bd = score_proxy_output(row["source_text"], format_proxy_output(row["anonymized"], row["vault"]), row["mentions"])
        if not bd.clean_proxy or bd.total_reward < 0.9999:
            continue
        selected.append(row)
        seen_ids.add(row["id"])
        b2_count += 1

    # ------------------------------------------------------------------
    # Bucket 3: Dense OCR & multi-party structured business docs (train.jsonl)
    # ------------------------------------------------------------------
    tr_rows = load_jsonl(data_dir / "train.jsonl")
    tr_hard = []
    for r in tr_rows:
        if not r.get("mentions"):
            continue
        if not _row_is_clean_against_eval(r, eval_shingles, eval_hard_ids, eval_persons, eval_companies):
            continue
        v = r.get("vault", {})
        n_p = sum(1 for x in v.values() if x.get("type") == "PERSON")
        n_c = sum(1 for x in v.values() if x.get("type") == "COMPANY")
        if bool(r.get("ocr_noise")) or len(r["mentions"]) >= 11 or (n_p >= 2 and n_c >= 2):
            tr_hard.append(r)

    tr_by_tmpl: dict[str, list[dict[str, Any]]] = {}
    for r in tr_hard:
        tr_by_tmpl.setdefault(str(r.get("template", "other")), []).append(r)
    for arr in tr_by_tmpl.values():
        rng.shuffle(arr)
        arr.sort(key=lambda x: (0 if x.get("ocr_noise") else 1, -len(x.get("mentions", []))))

    t_keys = sorted(tr_by_tmpl.keys())
    t_idx = {k: 0 for k in t_keys}
    b3_count = 0
    while b3_count < n_dense_structured:
        progressed = False
        for k in t_keys:
            if b3_count >= n_dense_structured:
                break
            arr = tr_by_tmpl[k]
            if t_idx[k] < len(arr):
                r = dict(arr[t_idx[k]])
                t_idx[k] += 1
                if r["id"] in seen_ids:
                    continue
                if normalize_addresses:
                    r = normalize_row_to_compound_address(r)
                r["split"] = "grpo_prompts_v1"
                r["grpo_bucket"] = "dense_ocr_multiparty_structured"
                selected.append(r)
                seen_ids.add(r["id"])
                b3_count += 1
                progressed = True
        if not progressed:
            break

    # ------------------------------------------------------------------
    # Bucket 4: Hard adversarial PII-free retention (ES/EN/mixed + OCR)
    # ------------------------------------------------------------------
    adv_rows = [
        r
        for r in load_jsonl(data_dir / "train-adversarial.jsonl")
        if _row_is_clean_against_eval(r, eval_shingles, eval_hard_ids, eval_persons, eval_companies)
    ]
    rng.shuffle(adv_rows)
    adv_rows.sort(key=lambda x: (0 if x.get("ocr_noise") else 1))

    rng.shuffle(u_pii_free_candidates)
    n_adv_u = min(len(u_pii_free_candidates), int(n_adversarial_nonpii * 0.45))
    n_adv_s = n_adversarial_nonpii - n_adv_u

    b4_count = 0
    for r in u_pii_free_candidates[:n_adv_u]:
        if r["id"] in seen_ids:
            continue
        r = dict(r)
        r["split"] = "grpo_prompts_v1"
        r["grpo_bucket"] = "adversarial_nonpii_retention"
        selected.append(r)
        seen_ids.add(r["id"])
        b4_count += 1
    for r in adv_rows:
        if b4_count >= n_adversarial_nonpii:
            break
        if r["id"] in seen_ids:
            continue
        r = dict(r)
        r["split"] = "grpo_prompts_v1"
        r["grpo_bucket"] = "adversarial_nonpii_retention"
        selected.append(r)
        seen_ids.add(r["id"])
        b4_count += 1

    # Deterministic final shuffle so batches mix all 4 buckets evenly
    rng.shuffle(selected)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Verify gold cleanliness on all selected rows + zero contamination vs all 4 eval slices
    eval_splits = {p.stem: load_jsonl(p) for p in eval_paths if p.is_file()}
    contam_report, is_clean = check_contamination(
        selected,
        eval_splits,
        shingle_k=13,
        strict_name_pools=False,
        verify_gold=True,
    )

    stats = {
        "output": str(output_path),
        "total_prompts": len(selected),
        "normalize_addresses_compound": normalize_addresses,
        "by_bucket": dict(Counter(r["grpo_bucket"] for r in selected)),
        "by_language": dict(Counter(r.get("language") for r in selected)),
        "by_domain": dict(Counter(r.get("domain") for r in selected)),
        "ocr_count": sum(1 for r in selected if r.get("ocr_noise")),
        "pii_free_count": sum(1 for r in selected if not r.get("mentions")),
        "total_mentions": sum(len(r.get("mentions", [])) for r in selected),
        "mean_mentions_per_pii_item": round(
            sum(len(r.get("mentions", [])) for r in selected if r.get("mentions"))
            / max(sum(1 for r in selected if r.get("mentions")), 1),
            2,
        ),
        "comma_inverted_person_items": sum(
            1 for r in selected if any(m.get("type") == "PERSON" and "," in m.get("text", "") for m in r.get("mentions", []))
        ),
        "contamination_clean": is_clean,
        "contamination_report": contam_report,
    }
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build focused Stage 2 Offline GRPO prompt pool.")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "halo-comp/data/v1")
    ap.add_argument("--output", type=Path, default=Path.home() / "halo-comp/data/v1/grpo_prompts_v1.jsonl")
    ap.add_argument("--seed", type=int, default=77001)
    ap.add_argument("--n-unstructured", type=int, default=1000)
    ap.add_argument("--n-comma-inverted", type=int, default=450)
    ap.add_argument("--n-dense-structured", type=int, default=600)
    ap.add_argument("--n-adversarial-nonpii", type=int, default=350)
    ap.add_argument("--no-normalize-addresses", action="store_true")
    ap.add_argument("--stats-json", type=Path, default=None)
    args = ap.parse_args(argv)

    stats = build_grpo_prompt_pool(
        args.data_dir,
        args.output,
        seed=args.seed,
        n_unstructured=args.n_unstructured,
        n_comma_inverted=args.n_comma_inverted,
        n_dense_structured=args.n_dense_structured,
        n_adversarial_nonpii=args.n_adversarial_nonpii,
        normalize_addresses=not args.no_normalize_addresses,
    )
    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0 if stats["contamination_clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
