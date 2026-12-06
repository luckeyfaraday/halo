"""Generate Round 5 GRPO prompts: targeted pack-failure types + fixed replay mix.

Targets four failure families observed on realistic messy documents (never derived
from the test-only cliente-dificil pack):
  - nicknames_diminutives: Spanish nicknames/diminutives (coreferenced & standalone)
  - first_name_only: children, spouses, colleagues named only by first name
  - dob_varied: ES/EN DOBs (ISO, slash, short, written-out Spanish, contextual)
    contrasted with non-DOB dates left in clear
  - informal_rural_address: rural parcels, intersections, colloquial street addresses

Paired with a fixed "don't break this" replay mix covering all entity types, long
documents, DOBs, addresses, tax IDs, and PII-free templates.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datagen import values as V
from datagen.build_grpo_prompts import _eval_exclusion_sets, _row_is_clean_against_eval
from datagen.build_round2 import _current_prompt, _verify_row
from datagen.build_round2 import build_case as build_round2_case
from datagen.build_round3 import _LINE_ENDINGS, _body_language, _Doc, _instruction, _Values
from datagen.build_round3 import build_case as build_round3_case
from datagen.build_round4 import build_case as build_round4_case
from eval.contamination import word_shingles
from eval.run import load_jsonl
from proxy.grounding import prepare_proxy_output
from proxy.parser import format_proxy_output, parse_proxy_output

NEW_BUCKETS = (
    "nicknames_diminutives",
    "first_name_only",
    "dob_varied",
    "informal_rural_address",
)
ROUND4_REPLAY = ("tax_ids_long", "cif_parenthesized", "dummy_fields", "single_line_escaped", "mixed_language", "chat_signature")
ROUND3_REPLAY = ("us_ids", "comma_inverted_long", "tax_long", "title_then_full")
ROUND2_REPLAY = ("title_only", "shared_surname")

EVAL_FILES = (
    "v1/heldout-biz-es.jsonl",
    "v1/adversarial-nonpii.jsonl",
    "v1/fresh.jsonl",
    "v1/ood-unstructured-es-en.jsonl",
    "round2/round2-challenge.jsonl",
    "round3/round3-challenge.jsonl",
    "round4/round4-challenge.jsonl",
    "round4/cliente-dificil.jsonl",
)
OPTIONAL_DEV_FILE = "round5/messy-dev.jsonl"
PACK_FILE = "round4/cliente-dificil.jsonl"
PACK_SHINGLE_K = 8

TRAIN_MIX = {
    # Targeted new buckets (1,000)
    "nicknames_diminutives": 250,
    "first_name_only": 250,
    "dob_varied": 250,
    "informal_rural_address": 250,
    # Fixed replay mix (1,300)
    "structured_retention": 400,
    "tax_ids_long": 150,
    "tax_long": 100,
    "cif_parenthesized": 100,
    "dummy_fields": 100,
    "single_line_escaped": 100,
    "mixed_language": 100,
    "chat_signature": 100,
    "title_then_full": 50,
    "comma_inverted_long": 50,
    "us_ids": 50,
    "title_only": 50,
    "shared_surname": 50,
}

# Fresh seed offsets past Rounds 2, 3, and 4 so replay docs are brand new.
ROUND4_SEED_OFFSET = 12000
ROUND3_SEED_OFFSET = 16000
ROUND2_SEED_OFFSET = 20000

_NICKNAME_PAIRS = (
    ("Francisco", "Paco", "M"),
    ("José", "Pepe", "M"),
    ("Dolores", "Lola", "F"),
    ("Ignacio", "Nacho", "M"),
    ("Rosario", "Charo", "F"),
    ("José María", "Chema", "M"),
    ("María Soledad", "Marisol", "F"),
    ("Enrique", "Quique", "M"),
    ("Patricia", "Patri", "F"),
    ("Daniel", "Dani", "M"),
    ("Beatriz", "Bea", "F"),
    ("Antonio", "Toni", "M"),
    ("Santiago", "Santi", "M"),
    ("Luis Miguel", "Luismi", "M"),
    ("María Teresa", "Maite", "F"),
    ("Manuel", "Lolo", "M"),
    ("Pilar", "Piluca", "F"),
    ("María del Carmen", "Mamen", "F"),
    ("Fernando", "Fer", "M"),
    ("Javier", "Javi", "M"),
    ("Cristina", "Cris", "F"),
    ("Eduardo", "Edu", "M"),
    ("Teresa", "Tere", "F"),
    ("Concepción", "Concha", "F"),
    ("Mercedes", "Merche", "F"),
    ("Isabel", "Isa", "F"),
    ("Rafael", "Rafa", "M"),
    ("Guillermo", "Guille", "M"),
)

_FIRST_NAMES_POOL = (
    ("Hugo", "M"), ("Sofía", "F"), ("Mateo", "M"), ("Lucía", "F"), ("Álvaro", "M"),
    ("Valeria", "F"), ("Adrián", "M"), ("Noa", "F"), ("Gonzalo", "M"), ("Clara", "F"),
    ("Iker", "M"), ("Aitana", "F"), ("Bruno", "M"), ("Vega", "F"), ("Nicolás", "M"),
    ("Inés", "F"), ("Rodrigo", "M"), ("Celia", "F"), ("Samuel", "M"), ("Nerea", "F"),
    ("Gael", "M"), ("Alba", "F"), ("Darío", "M"), ("Jimena", "F"),
)

_SURNAMES = (
    "Garrido", "Pacheco", "Salcedo", "Cárdenas", "Mendoza", "Valdivia", "Escobar",
    "Lozano", "Roldán", "Bautista", "Herrero", "Ceballos", "Montoya", "Arias",
    "Castaño", "Serrano", "Molina", "Paredes", "Fuentes", "Velasco", "Ochoa",
    "Barrios", "Tejada", "Benítez", "Solís", "Medina", "Cano", "Rivas",
)

_ES_DAYS_WORDS = {
    1: "primero", 2: "dos", 3: "tres", 4: "cuatro", 5: "cinco", 6: "seis", 7: "siete",
    8: "ocho", 9: "nueve", 10: "diez", 11: "once", 12: "doce", 13: "trece", 14: "catorce",
    15: "quince", 16: "dieciséis", 17: "diecisiete", 18: "dieciocho", 19: "diecinueve",
    20: "veinte", 21: "veintiuno", 22: "veintidós", 23: "veintitrés", 24: "veinticuatro",
    25: "veinticinco", 26: "veintiséis", 27: "veintisiete", 28: "veintiocho",
}
_ES_MONTHS = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)
_EN_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
_ES_TENS = {
    40: "cuarenta", 50: "cincuenta", 60: "sesenta", 70: "setenta", 80: "ochenta", 90: "noventa",
}
_ES_UNITS = {
    1: "uno", 2: "dos", 3: "tres", 4: "cuatro", 5: "cinco", 6: "seis", 7: "siete", 8: "ocho", 9: "nueve",
}

_RURAL_PARAJES = (
    "El Mirador", "La Solana", "Los Almendros", "Fuente Vieja", "El Encinar",
    "Las Lomas", "Valdepeñas Baja", "El Robledal", "Prado Alto", "La Dehesilla",
    "Cerro del Aire", "Los Chopos", "El Majuelo", "La Vega Chica",
)
_STREETS = (
    "calle Mayor", "calle del Carmen", "calle Santa Clara", "calle Real", "calle Nueva",
    "calle de la Estación", "calle San Antón", "avenida del Parque", "paseo de la Ronda",
    "calle de los Tilos", "calle de la Fuente", "travesía del Molino",
)
_TOWNS = (
    "Soria", "Teruel", "Zamora", "Huesca", "Cuenca", "Ávila", "Segovia", "Palencia",
    "Lugo", "Ourense", "Cáceres", "Jaén", "Albacete", "Ciudad Real",
)


def _year_words_es(year: int) -> str:
    if year >= 2000:
        rem = year - 2000
        return "dos mil" if rem == 0 else f"dos mil {_ES_UNITS[rem]}"
    rem = year - 1900
    ten = (rem // 10) * 10
    unit = rem % 10
    if unit == 0:
        return f"mil novecientos {_ES_TENS[ten]}"
    return f"mil novecientos {_ES_TENS[ten]} y {_ES_UNITS[unit]}"


def _sample_dob_formats(rng: random.Random) -> tuple[str, str]:
    day = rng.randint(1, 28)
    month_idx = rng.randint(1, 12)
    year = rng.randint(1945, 2003)
    kind = rng.choice(("iso", "slash", "dash", "es_short", "es_words", "en_long"))
    if kind == "iso":
        return f"{year:04d}-{month_idx:02d}-{day:02d}", kind
    if kind == "slash":
        return f"{day:02d}/{month_idx:02d}/{year:04d}", kind
    if kind == "dash":
        return f"{day:02d}-{month_idx:02d}-{year:04d}", kind
    if kind == "es_short":
        return f"{day} de {_ES_MONTHS[month_idx - 1]} del {str(year)[2:]}", kind
    if kind == "es_words":
        return f"{_ES_DAYS_WORDS[day]} de {_ES_MONTHS[month_idx - 1]} de {_year_words_es(year)}", kind
    return f"{_EN_MONTHS[month_idx - 1]} {day}, {year}", kind


def _nicknames_diminutives(d: _Doc, v: _Values, language: str, index: int) -> None:
    rng = v.rng
    pair1, pair2 = rng.sample(_NICKNAME_PAIRS, 2)
    s1, s2, s3, s4 = rng.sample(_SURNAMES, 4)
    full1 = f"{pair1[0]} {s1} {s2}"
    nick1 = pair1[1]
    full2 = f"{pair2[0]} {s3} {s4}"
    nick2 = pair2[1]
    dni1 = V.dni(rng)
    phone1 = V.phone(rng)
    email1 = f"{nick1.lower()}.{s1.lower()}@correo-ejemplo.es"
    (c1, t1, cif1) = v.company()
    town = rng.choice(_TOWNS)
    amount = v.amount()

    d.t(_instruction(language, "es",
                     "Resume este mensaje de cliente e indica qué documentos hay que pedir:\n\n",
                     "Summarize this client message and list the missing documents:\n\n"))
    if index % 2 == 0:
        d.t(f"Hola, te escribo de parte de ").m("p1", nick1, "PERSON", gender=pair1[2], canonical=full1)
        d.t(" (en el DNI pone ").m("p1", full1).t(", NIF ").m("dni1", dni1, "TAX_ID")
        d.t(f") porque quiere arreglar lo de la factura {v.ref('FAC')} con ").m("c1", c1, "COMPANY")
        d.t(" (CIF ").m("cif1", cif1, "TAX_ID").t("). Ayer habló con ").m("p2", nick2, "PERSON", gender=pair2[2], canonical=full2)
        d.t(" y ").m("p2", nick2).t(" le dijo que el importe de ").t(f"{amount} vence el 15 de noviembre.\n\n")
        d.t("Si necesitas confirmar algo, llama a ").m("p1", nick1).t(" al ").m("tel1", phone1, "PHONE")
        d.t(" o escríbele a ").m("mail1", email1, "EMAIL").t(f". La gestoría está en {town} y ")
        d.m("p2", full2).t(" ya tiene la copia del contrato de ").m("c1", t1).t(".\n")
    else:
        d.t("Asunto: Consulta laboral — ").m("p1", nick1, "PERSON", gender=pair1[2], canonical=full1).t("\n\n")
        d.t("Buenas tardes,\nMe comenta ").m("p2", nick2, "PERSON", gender=pair2[2], canonical=full2)
        d.t(" que ").m("p1", full1).t(" (todos le llaman ").m("p1", nick1).t(") todavía no ha recibido ")
        d.t("la liquidación de ").m("c1", c1, "COMPANY").t(f". En la nómina figura su DNI ")
        d.m("dni1", dni1, "TAX_ID").t(f" y una retención de {amount}. ").m("p2", nick2)
        d.t(" puede acercar los papeles mañana a la oficina de la AEAT o enviarlos desde ")
        d.m("mail1", email1, "EMAIL").t(".\nUn saludo,\n").m("p2", full2).t("\n")


def _first_name_only(d: _Doc, v: _Values, language: str, index: int) -> None:
    rng = v.rng
    p_adult = v.person()
    (k1, g1), (k2, g2), (col, gc) = rng.sample(_FIRST_NAMES_POOL, 3)
    dni1 = V.dni(rng)
    iban = v.iban()
    town = rng.choice(_TOWNS)
    amount = v.amount()
    dob1 = f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{rng.randint(2012,2022)}"
    dob2 = f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{rng.randint(2012,2022)}"

    d.t(_instruction(language, "es",
                     "Extrae los puntos clave de este correo para preparar el convenio:\n\n",
                     "Extract the key points from this email to draft the agreement:\n\n"))
    if index % 2 == 0:
        d.t("Hola, soy ").person("adult", p_adult.full, p_adult).t(" (DNI ").m("dni1", dni1, "TAX_ID")
        d.t("). Te paso los datos de mis dos hijos: ").m("k1", k1, "PERSON", gender=g1)
        d.t(", que nació el ").m("dob1", dob1, "DOB").t(", y ").m("k2", k2, "PERSON", gender=g2)
        d.t(", nacida el " if g2 == "F" else ", nacido el ").m("dob2", dob2, "DOB")
        d.t(f". Los dos van al colegio público de {town}. La pensión acordada es de {amount} al mes, ")
        d.t("ingresada en ").m("iban", iban, "IBAN").t(".\n\n")
        d.t("Ayer hablé con ").m("col", col, "PERSON", gender=gc)
        d.t(" sobre el calendario de visitas y ").m("col", col).t(" me confirmó que ")
        d.m("k1", k1).t(" y ").m("k2", k2).t(" pasarán julio en el pueblo.\n")
    else:
        d.t("Buenos días,\nTe reenvío lo que me comentó ").m("col", col, "PERSON", gender=gc)
        d.t(" del despacho sobre el caso de ").person("adult", p_adult.full, p_adult).t(".\n")
        d.t("1. ").m("k1", k1, "PERSON", gender=g1).t(" y ").m("k2", k2, "PERSON", gender=g2)
        d.t(" figuran como beneficiarios.\n2. El titular aporta NIF ").m("dni1", dni1, "TAX_ID")
        d.t(" y cuenta ").m("iban", iban, "IBAN").t(f" para la devolución de {amount}.\n")
        d.t("3. Pregunta a ").m("col", col).t(" antes del 20 de octubre si hace falta presentar algo en el Juzgado.\n")


def _dob_varied(d: _Doc, v: _Values, language: str, index: int) -> None:
    rng = v.rng
    p1, p2 = v.person(), v.person()
    dob1, kind1 = _sample_dob_formats(rng)
    dob2, _ = _sample_dob_formats(rng)
    dni1, nie2 = V.dni(rng), V.nie(rng)
    email1 = f"contacto.{index}@ejemplo-fiscal.es"
    body = "en" if kind1 == "en_long" or (language == "en" and index % 2 == 1) else "es"

    if body == "es":
        d.t(_instruction(language, "es",
                         "Revisa esta ficha de alta y comprueba si faltan datos obligatorios:\n\n",
                         "Review this onboarding sheet and check whether mandatory fields are missing:\n\n"))
        d.t(f"FICHA DE CLIENTE — Fecha de emisión: 18/03/2026 | Vencimiento: 30/06/2026\n")
        d.t("Titular: ").person("p1", p1.full, p1).t(" (DNI ").m("dni1", dni1, "TAX_ID").t(")\n")
        if kind1 == "es_words":
            d.t("Datos personales: mayor de edad, nacido el día ").m("dob1", dob1, "DOB")
        elif kind1 == "es_short":
            d.t("Nota del cliente: nací el ").m("dob1", dob1, "DOB")
        else:
            d.t("Fecha de nacimiento: ").m("dob1", dob1, "DOB")
        d.t(" | Correo: ").m("mail1", email1, "EMAIL").t("\n")
        d.t("Cotitular: ").person("p2", p2.full, p2).t(", NIE ").m("nie2", nie2, "TAX_ID")
        d.t(", fecha nac.: ").m("dob2", dob2, "DOB").t(".\n")
        d.t("El contrato se firmó el 05/01/2025 y la revisión anual está prevista para el 12 de septiembre de 2026.\n")
    else:
        d.t(_instruction(language, "en",
                         "Comprueba esta ficha de RRHH y señala los campos pendientes:\n\n",
                         "Check this HR onboarding record and flag any missing fields:\n\n"))
        d.t("HR RECORD — Effective date: 2026-04-01 | Review date: October 15, 2026\n")
        d.t("Employee: ").person("p1", p1.full, p1).t(" (NIE ").m("nie2", nie2, "TAX_ID")
        d.t(", DOB ").m("dob1", dob1, "DOB").t(", email ").m("mail1", email1, "EMAIL").t(")\n")
        d.t("Emergency contact: ").person("p2", p2.full, p2).t(" (born on ").m("dob2", dob2, "DOB")
        d.t(", DNI ").m("dni1", dni1, "TAX_ID").t(").\n")
        d.t("Please confirm with ").person("p1", p1.title("en"), p1).t(" before 2026-05-10.\n")


def _informal_rural_address(d: _Doc, v: _Values, language: str, index: int) -> None:
    rng = v.rng
    p1, p2 = v.person(), v.person()
    dni1 = V.dni(rng)
    phone1 = V.phone(rng)
    paraje = rng.choice(_RURAL_PARAJES)
    st1, st2 = rng.sample(_STREETS, 2)
    town = rng.choice(_TOWNS)
    poly = rng.randint(1, 25)
    parcel = rng.randint(12, 340)
    num = rng.randint(4, 148)
    floor = rng.randint(1, 6)
    side = rng.choice(("izq.", "dcha.", "A", "B"))
    amount = v.amount()

    variant = index % 3
    if variant == 0:
        addr1 = f"paraje «{paraje}», polígono {poly}, parcela {parcel}"
        addr2 = f"C/ {st1.replace('calle ', '').title()} {num}, {floor}º {side}"
    elif variant == 1:
        addr1 = f"{st1} esquina con {st2}"
        addr2 = f"finca rústica en el camino de {paraje}, km {rng.randint(2, 9)}"
    else:
        addr1 = f"vivienda en {st1} número {num}, {floor}º {side}"
        addr2 = f"parcela {parcel} del polígono {poly} ({paraje})"

    d.t(_instruction(language, "es",
                     "Resume los bienes y datos de contacto de esta consulta:\n\n",
                     "Summarize the assets and contact details in this inquiry:\n\n"))
    d.t("Hola, te escribo por la herencia de mi tío ").person("p1", p1.full, p1)
    d.t(" (DNI ").m("dni1", dni1, "TAX_ID").t(f"). En {town} tenía dos propiedades:\n")
    d.t("- Una tierra en el ").m("addr1", addr1, "ADDRESS").t(f", valorada en unos {amount}.\n")
    d.t("- Y el piso de ").m("addr2", addr2, "ADDRESS").t(f", donde vive ahora ").person("p2", p2.full, p2)
    d.t(".\n\nSi necesitas las escrituras, llámame al ").m("tel1", phone1, "PHONE")
    d.t(f". En el Registro de la Propiedad de {town} nos dijeron que tardan quince días.\n")


def build_case(bucket: str, index: int) -> dict:
    rng = random.Random(hash(("round5", bucket, index)) & 0xFFFFFFFF)
    language = "es" if index % 4 != 3 else "en"
    newline = "\r\n" if index % 10 == 9 else "\n"
    d = _Doc(newline=newline)
    v = _Values(rng, "train")
    {
        "nicknames_diminutives": _nicknames_diminutives,
        "first_name_only": _first_name_only,
        "dob_varied": _dob_varied,
        "informal_rural_address": _informal_rural_address,
    }[bucket](d, v, language, index)
    row = d.builder.build(
        item_id=f"r5-train-{bucket}-{index:04d}",
        language=language,
        domain="business",
        template=f"r5_{bucket}",
        split="train",
        source="deterministic_round5_targeted",
        generator_model="template",
        seed=index,
    )
    for entry in row["vault"].values():
        if entry["type"] == "COMPANY" or (entry["type"] == "PERSON" and entry["canonical"] not in entry["aliases"]):
            entry["canonical"] = max(entry["aliases"], key=len)
    row["grpo_bucket"] = bucket
    row["line_endings"] = _LINE_ENDINGS[newline]
    return _current_prompt(row)


def _replay_case(bucket: str, index: int) -> dict:
    if bucket in ROUND4_REPLAY:
        row = build_round4_case(bucket, ROUND4_SEED_OFFSET + index, "train")
        return {**row, "id": row["id"].replace("r4-train-", "r5-replay-r4-")}
    if bucket in ROUND3_REPLAY:
        row = build_round3_case(bucket, ROUND3_SEED_OFFSET + index, "train")
        return {**row, "id": row["id"].replace("r3-train-", "r5-replay-r3-")}
    row = _current_prompt(build_round2_case(bucket, ROUND2_SEED_OFFSET + index, "train"))
    return {**row, "id": row["id"].replace("r2-train-", "r5-replay-r2-")}


def build(data_root: Path, output_dir: Path, *, mix: dict[str, int] | None = None) -> dict:
    mix = mix or TRAIN_MIX
    eval_paths = [data_root / name for name in EVAL_FILES]
    dev_path = data_root / OPTIONAL_DEV_FILE
    if dev_path.is_file():
        eval_paths.append(dev_path)
    if any(not path.is_file() for path in eval_paths):
        raise FileNotFoundError("Missing required evaluation/pack files for contamination checks")

    exclusions = _eval_exclusion_sets(eval_paths)
    pack_shingles = set().union(
        *(word_shingles(row["source_text"], k=PACK_SHINGLE_K) for row in load_jsonl(data_root / PACK_FILE))
    )
    dev_shingles = (
        set().union(*(word_shingles(row["source_text"], k=PACK_SHINGLE_K) for row in load_jsonl(dev_path)))
        if dev_path.is_file()
        else set()
    )

    def clean(row: dict) -> bool:
        sh8 = word_shingles(row["source_text"], k=PACK_SHINGLE_K)
        return (
            _row_is_clean_against_eval(row, *exclusions, strict_names=True)
            and not (sh8 & pack_shingles)
            and not (sh8 & dev_shingles)
        )

    selected: list[dict] = []
    for bucket, target in mix.items():
        if bucket == "structured_retention":
            continue
        accepted = 0
        for index in range(target * 12):
            row = build_case(bucket, index) if bucket in NEW_BUCKETS else _replay_case(bucket, index)
            if not clean(row):
                continue
            try:
                _verify_row(row)
            except ValueError:
                continue
            selected.append(row)
            accepted += 1
            if accepted == target:
                break
        if accepted != target:
            raise ValueError(f"{bucket}: found {accepted}/{target} clean training prompts")

    retention = mix.get("structured_retention", 0)
    if retention:
        allowed = {"galerna_synthetic_biz_es", "galerna_synthetic_biz_en", "galerna_synthetic_nonpii_train"}
        candidates = [r for r in load_jsonl(data_root / "v1" / "grpo_prompts_v1.jsonl") if r.get("source") in allowed]
        random.Random(85505).shuffle(candidates)
        accepted = 0
        for row in candidates:
            if not clean(row):
                continue
            raw = format_proxy_output(row["anonymized"], row["vault"], compact_vault=True)
            parsed = parse_proxy_output(prepare_proxy_output(row["source_text"], raw))
            if not parsed.is_valid:
                continue
            row = _current_prompt({
                **row,
                "anonymized": parsed.anonymized,
                "vault": parsed.vault,
                "grpo_bucket": "structured_retention",
            })
            try:
                _verify_row(row)
            except ValueError:
                continue
            selected.append(row)
            accepted += 1
            if accepted == retention:
                break
        if accepted != retention:
            raise ValueError(f"structured_retention: found {accepted}/{retention} clean training prompts")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "grpo_prompts_v5.jsonl"
    if len({r["id"] for r in selected}) != len(selected) or len({r["source_text"] for r in selected}) != len(selected):
        raise ValueError("grpo_prompts_v5.jsonl: duplicate IDs or documents")
    with out_path.open("w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "total": len(selected),
        "by_bucket": dict(collections.Counter(r["grpo_bucket"] for r in selected)),
        "dev_excluded": dev_path.is_file(),
        "pack_k8_overlap": 0,
        "dev_k8_overlap": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.data_root, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
