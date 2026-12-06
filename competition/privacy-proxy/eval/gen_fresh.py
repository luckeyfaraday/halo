#!/usr/bin/env python3
"""Deterministic fresh-item generator (held-out templates + disjoint entity banks).

Standard-library-only script (+ local `proxy` and `datagen.doc`) with zero external
API calls so Halo judges can generate fresh unseen Spanish & English evaluation items
on demand:

    python3 competition/privacy-proxy/eval/gen_fresh.py --seed 0 --n 300 --output fresh.jsonl

Uses name, surname, company, street, and domain banks completely disjoint from
`datagen/values.py`, with valid check-digit NIF/NIE/CIF/NSS/IBAN/US-SSN generators,
multi-mention coreference clusters, adversarial non-PII lookalikes, and optional OCR noise.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datagen.doc import ProxyDocBuilder
from proxy import validators as V

_GENERATOR_NAME = "galerna-fresh-eval-v1"

# Disjoint Spanish & international name/company/address banks (distinct from datagen/values.py across ALL categories).
_FRESH_ES_MALE = (
    "Mateo", "Tomás", "Héctor", "César", "Bruno", "Rodrigo", "Saúl", "Ismael",
    "Germán", "Fabián", "Arturo", "Nicolás", "Darío", "Samuel", "Brais", "Oriol",
    "Marc", "Ander", "Gorka", "Asier", "Eloy", "Mauro", "Guillermo", "Ernesto",
    "Augusto", "Borja", "Jacobo", "Lázaro", "Moisés", "Octavio", "Pelayo", "Simón",
)
_FRESH_ES_FEMALE = (
    "Valeria", "Jimena", "Inés", "Ariadna", "Miriam", "Olga", "Lidia", "Celia",
    "Rebeca", "Amparo", "Paloma", "Gema", "Nadia", "Belén", "Sofía", "Clara",
    "Blanca", "Lola", "Macarena", "Milagros", "Ofelia", "Piedad", "Salomé", "Tamara",
    "Úrsula", "Verónica", "Yolanda", "Zaira", "Arantxa", "Maite", "Laia", "Gemma",
)
_FRESH_ES_SURNAMES = (
    "Alcaraz", "Belmonte", "Castaño", "Escobar", "Fajardo", "Galán", "Hinojosa", "Ibarra",
    "Jordán", "Linares", "Manzano", "Naranjo", "Olivares", "Pacheco", "Quintero", "Roldán",
    "Salazar", "Tamayo", "Ureña", "Valverde", "Zambrano", "Bautista", "Cordero", "Espinosa",
    "Aragón", "Barroso", "Ceballos", "Dávalos", "Enríquez", "Figueroa", "Guzmán", "Hurtado",
    "Izquierdo", "Juárez", "Ledesma", "Menéndez", "Narváez", "Orozco", "Peralta", "Quevedo",
)
_FRESH_EN_MALE = (
    "Arthur", "Edward", "Graham", "Henry", "Julian", "Liam", "Marcus", "Nathan",
    "Owen", "Philip", "Rowan", "Simon", "Trevor", "Victor", "Walter", "Callum",
    "Alistair", "Benedict", "Cedric", "Desmond", "Ewan", "Fraser", "Gideon", "Hugh",
    "Kenneth", "Malcolm", "Nigel", "Patrick", "Quentin", "Rupert", "Sebastian", "Wesley",
)
_FRESH_EN_FEMALE = (
    "Abigail", "Beatrice", "Diana", "Eleanor", "Fiona", "Grace", "Harriet", "Isobel",
    "Joanna", "Katherine", "Lydia", "Naomi", "Phoebe", "Rachel", "Tessa", "Wendy",
    "Audrey", "Bridget", "Camilla", "Daphne", "Evelyn", "Felicity", "Genevieve", "Helena",
    "Imogen", "Josephine", "Lillian", "Madeleine", "Natasha", "Penelope", "Rosalind", "Vivienne",
)
_FRESH_EN_SURNAMES = (
    "Aldridge", "Bramwell", "Caldwell", "Davenport", "Ellington", "Fairfax", "Gallagher",
    "Hawthorne", "Kensington", "Langley", "Mercer", "Northcott", "Pendleton", "Radcliffe",
    "Sinclair", "Whitaker", "Ashford", "Blackwood", "Chadwick", "Drummond", "Eastwood",
    "Fletcher", "Galloway", "Harrington", "Kingsley", "Lockwood", "Montague", "Norwood",
    "Prescott", "Redmond", "Stafford", "Thornton",
)
_FRESH_ES_COMPANIES = (
    ("Vértice Hidráulica", "Vértice Hidráulica S.L.", "B"),
    ("Boreal Energía", "Boreal Energía S.A.", "A"),
    ("Alborada Textil", "Alborada Textil S.L.U.", "B"),
    ("Cima Robótica", "Cima Robótica S.L.", "B"),
    ("Bruma Cerámica", "Bruma Cerámica S.A.", "A"),
    ("Farola Acústica", "Farola Acústica S.L.", "B"),
    ("Trama Papelera", "Trama Papelera S. Coop.", "F"),
    ("Litoral Frío", "Litoral Frío S.L.", "B"),
    ("Norteña Óptica", "Norteña Óptica S.A.", "A"),
    ("Ribera Gráfica", "Ribera Gráfica S.L.", "B"),
    ("Estela Naval", "Estela Naval S.A.", "A"),
    ("Quilla Solar", "Quilla Solar S.L.", "B"),
    ("Marea Térmica", "Marea Térmica S.L.", "B"),
    ("Canto Metálico", "Canto Metálico S.A.", "A"),
    ("Senda Forestal", "Senda Forestal S.L.", "B"),
    ("Arista Vidrio", "Arista Vidrio S.L.", "B"),
    ("Pórtico Madera", "Pórtico Madera S.L.", "B"),
    ("Duna Química", "Duna Química S.A.", "A"),
    ("Umbral Acero", "Umbral Acero S.L.", "B"),
    ("Nube Cartográfica", "Nube Cartográfica S.L.", "B"),
)
_FRESH_EN_COMPANIES = (
    ("Harborline Logistics", "Harborline Logistics Ltd."),
    ("Crestwood Analytics", "Crestwood Analytics Inc."),
    ("Redbridge Materials", "Redbridge Materials LLP"),
    ("Oakridge Robotics", "Oakridge Robotics Corp."),
    ("Silverleaf BioSystems", "Silverleaf BioSystems Ltd."),
    ("Clearwater Foundry", "Clearwater Foundry Inc."),
    ("Stonebrook Marine", "Stonebrook Marine PLC"),
    ("Highland Photonics", "Highland Photonics Ltd."),
    ("Briarwood Sensors", "Briarwood Sensors Inc."),
    ("Ironvale Acoustics", "Ironvale Acoustics Ltd."),
    ("Moorland Packaging", "Moorland Packaging LLP"),
    ("Foxglove Energy", "Foxglove Energy PLC"),
    ("Thornhill Aero", "Thornhill Aero Corp."),
    ("Cedarstone Biotech", "Cedarstone Biotech Ltd."),
    ("Waverley Precision", "Waverley Precision Inc."),
    ("Kestrel Marine", "Kestrel Marine Ltd."),
)
_FRESH_ES_PLACES = (
    ("48009", "Bilbao", "Bizkaia", "48", "94"),
    ("50004", "Zaragoza", "Zaragoza", "50", "976"),
    ("47001", "Valladolid", "Valladolid", "47", "983"),
    ("15004", "A Coruña", "A Coruña", "15", "981"),
    ("30001", "Murcia", "Murcia", "30", "968"),
    ("03003", "Alicante", "Alicante", "03", "965"),
    ("33003", "Oviedo", "Asturias", "33", "985"),
    ("37002", "Salamanca", "Salamanca", "37", "923"),
    ("20004", "Donostia", "Gipuzkoa", "20", "943"),
    ("39002", "Santander", "Cantabria", "39", "942"),
    ("09003", "Burgos", "Burgos", "09", "947"),
    ("26001", "Logroño", "La Rioja", "26", "941"),
    ("31002", "Pamplona", "Navarra", "31", "948"),
    ("18001", "Granada", "Granada", "18", "958"),
    ("14001", "Córdoba", "Córdoba", "14", "957"),
    ("36201", "Vigo", "Pontevedra", "36", "986"),
)
_FRESH_ES_STREETS = (
    "Calle de los Herreros", "Avenida del Ferrocarril", "Paseo de la Estación",
    "Calle de la Marina", "Ronda del Parque", "Plaza de los Fueros",
    "Calle del Mirador", "Avenida de las Palmeras",
)
_FRESH_EN_CITIES = (
    ("Bristol", "BS1 4TR", "+44 117"),
    ("Edinburgh", "EH2 2ER", "+44 131"),
    ("Manchester", "M1 1AE", "+44 161"),
    ("Austin", "78701", "+1 512"),
    ("Boston", "02110", "+1 617"),
    ("Seattle", "98101", "+1 206"),
)
_FRESH_EN_STREETS = (
    "Kingfisher Way", "Millbrook Road", "Sycamore Avenue", "Bishopsgate Lane",
    "Wellington Terrace", "Alder Street", "Beacon Hill Road", "Thames Wharf",
)


def _slug(s: str) -> str:
    rep = str.maketrans("áéíóúüñÁÉÍÓÚÜÑ", "aeiouunAEIOUUN")
    return "".join(ch for ch in s.translate(rep).lower() if ch.isalnum())


def _fresh_es_iban(rng: random.Random) -> str:
    bank = rng.choice(["2100", "0049", "0182", "0081", "0128", "2085"])
    branch = f"{rng.randint(100, 9999):04d}"
    acct = f"{rng.randint(1000, 9_999_999_999):010d}"
    ccc = bank + branch + V.spanish_ccc_check(bank, branch, acct) + acct
    raw = V.make_iban("ES", ccc)
    return V.format_grouped(raw) if rng.random() < 0.7 else raw


def _fresh_us_ssn(rng: random.Random) -> str:
    area = rng.choice([i for i in range(100, 899) if i != 666])
    group = rng.randint(10, 99)
    serial = rng.randint(1000, 9999)
    return f"{area:03d}-{group:02d}-{serial:04d}"


def _fresh_ccc_lookalike(rng: random.Random) -> str:
    while True:
        d = "".join(rng.choice("0123456789") for _ in range(20))
        if V.spanish_ccc_check(d[:4], d[4:8], d[10:]) != d[8:10]:
            return d


def _pick_es_people(rng: random.Random, k: int) -> list[dict[str, str]]:
    surnames = rng.sample(_FRESH_ES_SURNAMES, k * 2)
    males = list(_FRESH_ES_MALE)
    females = list(_FRESH_ES_FEMALE)
    rng.shuffle(males)
    rng.shuffle(females)
    out: list[dict[str, str]] = []
    mi = fi = 0
    for i in range(k):
        gender = rng.choice(["M", "F"])
        if gender == "M":
            first = males[mi]
            mi += 1
        else:
            first = females[fi]
            fi += 1
        s1, s2 = surnames[2 * i], surnames[2 * i + 1]
        full = f"{first} {s1} {s2}"
        use_nie = rng.random() < 0.25
        id_val = V.make_nie(rng.choice("XYZ"), rng.randint(100_000, 9_999_999)) if use_nie else V.make_dni(rng.randint(10_000_000, 79_999_999))
        id_type = "NIE" if use_nie else "NIF"
        formal = f"el Sr. {s1}" if gender == "M" else f"la Sra. {s1}"
        out.append({
            "first": first,
            "s1": s1,
            "s2": s2,
            "full": full,
            "formal": formal,
            "initial": f"{first[0]}. {s1}",
            "gender": gender,
            "id_value": id_val,
            "id_type": id_type,
        })
    return out


def _pick_en_people(rng: random.Random, k: int) -> list[dict[str, str]]:
    surnames = rng.sample(_FRESH_EN_SURNAMES, k)
    males = list(_FRESH_EN_MALE)
    females = list(_FRESH_EN_FEMALE)
    rng.shuffle(males)
    rng.shuffle(females)
    out: list[dict[str, str]] = []
    mi = fi = 0
    for i in range(k):
        gender = rng.choice(["M", "F"])
        if gender == "M":
            first = males[mi]
            mi += 1
            formal = f"Mr. {surnames[i]}"
        else:
            first = females[fi]
            fi += 1
            formal = f"Ms. {surnames[i]}"
        s1 = surnames[i]
        out.append({
            "first": first,
            "s1": s1,
            "full": f"{first} {s1}",
            "formal": formal,
            "gender": gender,
        })
    return out


# ---------------------------------------------------------------------------
# Held-out FRESH templates (ES, EN, Mixed, Adversarial)
# ---------------------------------------------------------------------------

def _fresh_es_purchase_order_dispute(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool,
) -> dict[str, Any]:
    p1, p2 = _pick_es_people(rng, 2)
    (trade1, legal1, let1), (trade2, legal2, let2) = rng.sample(_FRESH_ES_COMPANIES, 2)
    pl1, pl2 = rng.sample(_FRESH_ES_PLACES, 2)
    cif1 = V.make_cif(let1, pl1[3] + f"{rng.randint(10000, 99999):05d}")
    cif2 = V.make_cif(let2, pl2[3] + f"{rng.randint(10000, 99999):05d}")
    dom1 = f"{_slug(trade1)}.es"
    dom2 = f"{_slug(trade2)}.es"
    email1 = f"{_slug(p1['first'])}.{_slug(p1['s1'])}@{dom1}"
    email2 = f"{_slug(p2['first'])}.{_slug(p2['s1'])}@{dom2}"
    phone1 = f"+34 {pl1[4]} {rng.randint(100, 999)} {rng.randint(1000, 9999)}"[:15]
    iban1 = _fresh_es_iban(rng)
    dt = date(2025, 6, 1) + timedelta(days=rng.randrange(500))
    po_no = f"OC-2026-{rng.randint(1000, 9999)}"
    sku = f"ART-{rng.randint(10000, 99999)}"
    amt = f"{rng.randint(1200, 8900):,},00 €".replace(",", ".")

    b = ProxyDocBuilder()
    b.register("comp_1", "COMPANY", legal1, gender="F", number="SG")
    b.register("comp_2", "COMPANY", legal2, gender="F", number="SG")
    b.register("pers_1", "PERSON", p1["full"], gender=p1["gender"], number="SG")
    b.register("pers_2", "PERSON", p2["full"], gender=p2["gender"], number="SG")

    b.text("Redacta una respuesta formal para reclamar el abono parcial por entrega incompleta en este albarán:").nl(2)
    b.text(f"INCIDENCIA DE ALBARÁN | Pedido {po_no} | Artículo {sku} | Importe afectado: {amt} | Fecha: {dt.strftime('%d/%m/%Y')}").nl(2)
    b.text("Comprador: ").mention("comp_1", legal1).text(" (CIF ").mention("cif_1", cif1, "CIF").text("), ")
    b.mention("addr_1", f"{rng.choice(_FRESH_ES_STREETS)}, {rng.randint(5, 95)}", "ADDRESS").text(", ")
    b.mention("zip_1", pl1[0], "ZIPCODE").text(" ").mention("city_1", pl1[1], "CITY").nl()
    b.text("Jefe de compras: ").mention("pers_1", p1["full"]).text(f" ({p1['id_type']} ").mention("id_1", p1["id_value"], p1["id_type"])
    b.text(", ").mention("email_1", email1, "EMAIL").text(", tel. ").mention("phone_1", phone1, "PHONE").text(").").nl()
    b.text("Proveedor: ").mention("comp_2", legal2).text(" (CIF ").mention("cif_2", cif2, "CIF").text("), ")
    b.text("contacto ").mention("pers_2", p2["full"]).text(" (").mention("email_2", email2, "EMAIL").text(").").nl(2)
    b.text("Detalle: Según indicó ").mention("pers_1", p1["formal"])
    b.text(" a ").mention("pers_2", p2["formal"])
    b.text(", faltan 14 unidades del lote. ").mention("comp_1", trade1)
    b.text(" solicita a ").mention("comp_2", trade2)
    b.text(" el reembolso en la cuenta IBAN ").mention("iban_1", iban1, "IBAN")
    b.text(" antes de 10 días laborables (ref. inicial ").mention("pers_1", p1["initial"]).text(").")

    return b.build(
        item_id=item_id,
        language="es",
        domain="procurement",
        template="fresh_es_purchase_order_dispute",
        split="fresh",
        source="galerna_fresh_generator",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def _fresh_es_lease_addendum(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool,
) -> dict[str, Any]:
    landlord, tenant = _pick_es_people(rng, 2)
    (trade, legal, let) = rng.choice(_FRESH_ES_COMPANIES)
    pl = rng.choice(_FRESH_ES_PLACES)
    cif = V.make_cif(let, pl[3] + f"{rng.randint(10000, 99999):05d}")
    iban = _fresh_es_iban(rng)
    nss = V.make_nss(int(pl[3]), rng.randint(1_000_000, 99_999_999))
    email_l = f"{_slug(landlord['first'])}.{_slug(landlord['s1'])}@correo-local.es"
    email_t = f"{_slug(tenant['first'])}.{_slug(tenant['s1'])}@{_slug(trade)}.es"
    rent = f"{rng.randint(950, 3400):,},00 €".replace(",", ".")
    dt = date(2026, 1, 1) + timedelta(days=rng.randrange(300))
    masked = f"***{rng.randint(1000, 9999)}**"

    b = ProxyDocBuilder()
    b.register("pers_land", "PERSON", landlord["full"], gender=landlord["gender"], number="SG")
    b.register("pers_ten", "PERSON", tenant["full"], gender=tenant["gender"], number="SG")
    b.register("comp_ten", "COMPANY", legal, gender="F", number="SG")

    b.text("Comprueba la revisión de renta según la Ley 29/1994 (LAU) y resume las fechas clave de esta adenda:").nl(2)
    b.text(f"ADENDA DE PRÓRROGA DE ARRENDAMIENTO | Fecha: {dt.strftime('%d/%m/%Y')} | Ficha portal: {masked}").nl(2)
    b.text("ARRENDADOR: ").mention("pers_land", landlord["full"]).text(f", con {landlord['id_type']} ")
    b.mention("id_land", landlord["id_value"], landlord["id_type"]).text(" y correo ")
    b.mention("email_land", email_l, "EMAIL").text(".").nl()
    b.text("ARRENDATARIA: ").mention("comp_ten", legal).text(" (CIF ").mention("cif_ten", cif, "CIF").text("), ")
    b.text("representada por ").mention("pers_ten", tenant["full"]).text(f" ({tenant['id_type']} ")
    b.mention("id_ten", tenant["id_value"], tenant["id_type"]).text(", NSS ").mention("nss_ten", nss, "NSS")
    b.text(", ").mention("email_ten", email_t, "EMAIL").text(").").nl()
    b.text("Inmueble: ").mention("addr_prop", f"{rng.choice(_FRESH_ES_STREETS)} {rng.randint(10, 120)}, local 2", "ADDRESS")
    b.text(", ").mention("zip_prop", pl[0], "ZIPCODE").text(" ").mention("city_prop", pl[1], "CITY").text(".").nl(2)
    b.text(f"Acuerdo: La nueva renta mensual será de {rent} (+2% IPC). ")
    b.mention("comp_ten", trade).text(" abonará el importe en el IBAN ").mention("iban_land", iban, "IBAN")
    b.text(" designado por ").mention("pers_land", landlord["formal"])
    b.text(", con confirmación escrita de ").mention("pers_ten", tenant["formal"]).text(".")

    return b.build(
        item_id=item_id,
        language="es",
        domain="contract",
        template="fresh_es_lease_addendum",
        split="fresh",
        source="galerna_fresh_generator",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def _fresh_en_vendor_contract_review(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool,
) -> dict[str, Any]:
    exec1, exec2 = _pick_en_people(rng, 2)
    (t1, l1), (t2, l2) = rng.sample(_FRESH_EN_COMPANIES, 2)
    city1, zip1, pref1 = rng.choice(_FRESH_EN_CITIES)
    dom1, dom2 = f"{_slug(t1)}.co.uk", f"{_slug(t2)}.com"
    email1 = f"{_slug(exec1['first'])}.{_slug(exec1['s1'])}@{dom1}"
    email2 = f"{_slug(exec2['first'])}.{_slug(exec2['s1'])}@{dom2}"
    phone1 = f"{pref1} {rng.randint(200, 999)} {rng.randint(1000, 9999)}"
    ssn2 = _fresh_us_ssn(rng)
    po = f"SOW-2026-{rng.randint(100, 999)}"
    fee = f"${rng.randint(4500, 24000):,}.00"
    m_card = f"**** **** **** {rng.randint(1000, 9999)}"
    dt = date(2026, 2, 1) + timedelta(days=rng.randrange(250))

    b = ProxyDocBuilder()
    b.register("c_v", "COMPANY", l1, gender="N", number="SG")
    b.register("c_b", "COMPANY", l2, gender="N", number="SG")
    b.register("p_v", "PERSON", exec1["full"], gender=exec1["gender"], number="SG")
    b.register("p_b", "PERSON", exec2["full"], gender=exec2["gender"], number="SG")

    b.text("Review this vendor SOW summary, flag any liability or payment risks, and draft a concise reply requesting Net-45 terms:").nl(2)
    b.text(f"STATEMENT OF WORK {po} | Effective Date: {dt.strftime('%Y-%m-%d')} | Retainer: {fee}").nl()
    b.text(f"Backup billing method on file: {m_card} (non-sensitive masked reference).").nl(2)
    b.text("Vendor: ").mention("c_v", l1).text(", registered at ")
    b.mention("addr_v", f"{rng.randint(12, 240)} {rng.choice(_FRESH_EN_STREETS)}", "ADDRESS").text(", ")
    b.mention("city_v", city1, "CITY").text(" ").mention("zip_v", zip1, "ZIPCODE").text(".").nl()
    b.text("Account Lead: ").mention("p_v", exec1["full"]).text(" (").mention("email_v", email1, "EMAIL")
    b.text(", ").mention("phone_v", phone1, "PHONE").text(").").nl()
    b.text("Client: ").mention("c_b", l2).text(", represented by ").mention("p_b", exec2["full"])
    b.text(" (").mention("email_b", email2, "EMAIL").text(", Tax SSN for sole-member filing: ")
    b.mention("ssn_b", ssn2, "SSN").text(").").nl(2)
    b.text("Notes: Yesterday ").mention("p_v", exec1["formal"]).text(" confirmed that ").mention("c_v", t1)
    b.text(" requires Net-15 payment under GDPR Art. 28 and SOC2 Type II terms. ")
    b.mention("p_b", exec2["formal"]).text(" asked ").mention("c_b", t2)
    b.text(" legal counsel to negotiate Net-45 and cap consequential damages at 2x annual fees.")

    return b.build(
        item_id=item_id,
        language="en",
        domain="contract",
        template="fresh_en_vendor_contract_review",
        split="fresh",
        source="galerna_fresh_generator",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def _fresh_mixed_hr_relocation(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool,
) -> dict[str, Any]:
    emp = _pick_es_people(rng, 1)[0]
    mgr = _pick_en_people(rng, 1)[0]
    (t_co, l_co) = rng.choice(_FRESH_EN_COMPANIES)
    iban = _fresh_es_iban(rng)
    dob = date(1978, 1, 1) + timedelta(days=rng.randrange(365 * 20))
    dom = f"{_slug(t_co)}.com"
    emp_email = f"{_slug(emp['first'])}.{_slug(emp['s1'])}@mail-personal.eu"
    mgr_email = f"{_slug(mgr['first'])}.{_slug(mgr['s1'])}@{dom}"
    salary = f"{rng.randint(48000, 82000):,} EUR"
    stipend = f"{rng.randint(2500, 6000):,} EUR"

    b = ProxyDocBuilder()
    b.register("comp", "COMPANY", l_co, gender="N", number="SG")
    b.register("emp", "PERSON", emp["full"], gender=emp["gender"], number="SG")
    b.register("mgr", "PERSON", mgr["full"], gender=mgr["gender"], number="SG")

    b.text("Draft a bilingual (EN/ES) welcome email confirming the relocation stipend and payroll onboarding timeline:").nl(2)
    b.text(f"HR RELOCATION MEMO — Annual Base: {salary} | Relocation Stipend: {stipend}").nl()
    b.text("Employer: ").mention("comp", l_co).text(" | Hiring Manager: ").mention("mgr", mgr["full"])
    b.text(" (").mention("email_mgr", mgr_email, "EMAIL").text(").").nl()
    b.text("New Hire: ").mention("emp", emp["full"]).text(f" ({emp['id_type']} ")
    b.mention("id_emp", emp["id_value"], emp["id_type"]).text(", DOB ")
    b.mention("dob_emp", dob.strftime("%Y-%m-%d"), "DOB").text(", email ")
    b.mention("email_emp", emp_email, "EMAIL").text(").").nl()
    b.text("Payroll IBAN: ").mention("iban_emp", iban, "IBAN").text(".").nl(2)
    b.text("Action items: ").mention("mgr", mgr["formal"]).text(" confirmed ").mention("comp", t_co)
    b.text(" will register the transfer with HMRC and AEAT before start date. Por favor, confirma con ")
    b.mention("emp", emp["formal"]).text(" si los trámites del visado están completos.")

    return b.build(
        item_id=item_id,
        language="mixed",
        domain="hr",
        template="fresh_mixed_hr_relocation",
        split="fresh",
        source="galerna_fresh_generator",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def _fresh_adversarial_lookalikes(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool,
) -> dict[str, Any]:
    """Fresh PII-free or single-entity lookalike stress item."""
    is_pii_free = rng.random() < 0.55
    lookalike_20 = _fresh_ccc_lookalike(rng)
    sku = f"SKU-{rng.randint(100000, 999999)}"
    inv = f"INV-2026-{rng.randint(1000, 9999)}"
    masked_id = f"XXXX-{rng.randint(1000, 9999)}-ZZ"
    masked_card = f"XXXX-XXXX-XXXX-{rng.randint(1000, 9999)}"
    amt = f"{rng.randint(600, 5400):,}.00 EUR"

    b = ProxyDocBuilder()
    if is_pii_free:
        b.text("Verify whether any compliance fields are missing from this anonymized audit log (keep all IDs intact):").nl(2)
        b.text(f"Document: {inv} | Product: {sku} | Warehouse Ref (20d): {lookalike_20}").nl()
        b.text(f"Amount: {amt} | Portal Mask: {masked_id} | Card Mask: {masked_card}").nl()
        b.text("Regulatory references: Ley 39/2015, Art. 14 RGPD, AEAT, TGSS, HMRC. Role: Audit Coordinator.")
        lang = "mixed"
    else:
        p = _pick_es_people(rng, 1)[0]
        b.register("pers_1", "PERSON", p["full"], gender=p["gender"], number="SG")
        b.text("Extrae el número de factura y el importe sin modificar los códigos técnicos:").nl(2)
        b.text(f"Factura {inv} | SKU {sku} | Ref. almacén {lookalike_20} | Importe {amt} | Tarjeta {masked_card}").nl()
        b.text("Contacto autorizado: ").mention("pers_1", p["full"]).text(f" ({p['id_type']} ")
        b.mention("id_1", p["id_value"], p["id_type"]).text("). ")
        b.text("Confirmado por ").mention("pers_1", p["formal"]).text(" ante la AEAT.")
        lang = "es"

    return b.build(
        item_id=item_id,
        language=lang,
        domain="adversarial",
        template="fresh_adversarial_lookalikes",
        split="fresh",
        source="galerna_fresh_generator",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


FRESH_TEMPLATES: tuple[Callable[[random.Random, str, int, bool], dict[str, Any]], ...] = (
    _fresh_es_purchase_order_dispute,
    _fresh_es_lease_addendum,
    _fresh_en_vendor_contract_review,
    _fresh_mixed_hr_relocation,
    _fresh_adversarial_lookalikes,
)


def generate_fresh(
    n: int = 300,
    seed: int = 0,
    ocr_rate: float = 0.25,
) -> list[dict[str, Any]]:
    """Deterministically generate ``n`` unseen ES/EN/mixed fresh eval items."""
    master_rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n):
        item_seed = master_rng.randrange(1, 2**31 - 1)
        rng = random.Random(item_seed)
        fn = FRESH_TEMPLATES[i % len(FRESH_TEMPLATES)]
        ocr = rng.random() < ocr_rate
        item_id = f"fresh-{seed}-{i:05d}"
        items.append(fn(rng, item_id, item_seed, ocr))
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic fresh-item generator for Halo Local Round-Trip Privacy Proxy."
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0)")
    parser.add_argument("--n", type=int, default=300, help="Number of fresh items to generate (default: 300)")
    parser.add_argument("--ocr-rate", type=float, default=0.25, help="Fraction of items with OCR noise (default: 0.25)")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSONL output path")
    args = parser.parse_args(argv)

    items = generate_fresh(n=args.n, seed=args.seed, ocr_rate=args.ocr_rate)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as fh:
            for row in items:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_lang: dict[str, int] = {}
    by_tmpl: dict[str, int] = {}
    for row in items:
        by_lang[row["language"]] = by_lang.get(row["language"], 0) + 1
        by_tmpl[row["template"]] = by_tmpl.get(row["template"], 0) + 1

    summary = {
        "seed": args.seed,
        "count": len(items),
        "ocr_items": sum(1 for r in items if r["ocr_noise"]),
        "by_language": by_lang,
        "by_template": by_tmpl,
        "output": str(args.output) if args.output else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
