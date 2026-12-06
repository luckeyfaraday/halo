#!/usr/bin/env python3
"""Unstructured ES/EN synthetic privacy-proxy data generator (OpenAI-compatible APIs).

Supports Nebius Token Factory (`https://api.tokenfactory.nebius.com/v1/`, permissive
open-weight models: Qwen, DeepSeek, gpt-oss; never Llama), Mistral API, OpenRouter,
and OpenAI via a unified OpenAI-compatible client.

Hardening (post-audit C3 / H1):
- Never trusts LLM character offsets or LLM-written `<anonymized>`/`<vault>`: asks for
  inline markup `{{entity_id|surface_text}}` (and also deterministically re-locates
  substrings when validating legacy `source_text` + `mentions` responses) then builds
  exact spans, `<anonymized>`, and `<vault>` via `ProxyDocBuilder`.
- Independent anti-circular leak verification: rejects any row where ANY grounded roster
  entity (names/surnames, compacted IDs, 6+ digit ID runs, phone 9 digits, email or
  local-part, IBAN tail) remains unannotated in `anonymized` or `scan_structured_ids`
  finds any structured ID.
- Incremental per-row JSONL append + retry with exponential backoff + `--resume`.
- Provenance guard: refuses `openai`/`openrouter` for `split="train"` unless `--eval-only`.
- Coverage: 2-6 variable entities per doc, English native rosters for `language="en"`,
  ~11% PII-free / adversarial lookalike rows, and real OCR noise for `domain="ocr"`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datagen import values as V
from datagen.doc import ProxyDocBuilder
from proxy import validators as PV
from proxy.parser import format_proxy_output, parse_proxy_output
from proxy.prompts import ENTITY_TYPES, LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT, build_messages, normalize_entity_type
from reward.scorer import score_proxy_output


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    env_var: str
    default_model: str
    train_permitted: bool
    notes: str


PROVIDERS: dict[str, ProviderConfig] = {
    "nebius": ProviderConfig(
        name="nebius",
        base_url="https://api.tokenfactory.nebius.com/v1/",
        env_var="NEBIUS_API_KEY",
        default_model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        train_permitted=True,
        notes="Nebius Token Factory open-weight models (Qwen, DeepSeek, gpt-oss; no Llama).",
    ),
    "mistral": ProviderConfig(
        name="mistral",
        base_url="https://api.mistral.ai/v1",
        env_var="MISTRAL_API_KEY",
        default_model="mistral-large-latest",
        train_permitted=True,
        notes="Permitted for training Mistral-family fine-tunes under Mistral terms.",
    ),
    "openrouter": ProviderConfig(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        env_var="OPENROUTER_API_KEY",
        default_model="anthropic/claude-opus-5.5",
        train_permitted=False,
        notes="Eval / frontier utility judge / audit only (not for training text).",
    ),
    "openai": ProviderConfig(
        name="openai",
        base_url="https://api.openai.com/v1",
        env_var="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
        train_permitted=False,
        notes="Eval / frontier utility judge only (not for training text).",
    ),
}

DOMAINS = ("email", "contract", "hr", "legal", "support", "ocr")
LANGUAGES = ("es", "en", "mixed")

_EN_MALE = ("Arthur", "David", "Edward", "George", "Henry", "James", "Liam", "Nathan", "Oliver", "Samuel")
_EN_FEMALE = ("Alice", "Claire", "Emma", "Grace", "Hannah", "Laura", "Nora", "Rachel", "Sophie", "Victoria")
_EN_SURNAMES = ("Bennett", "Carter", "Edwards", "Foster", "Harrison", "Mitchell", "Parker", "Reynolds", "Turner", "Walsh")
_EN_COMPANIES = (
    ("Northbridge Advisory", "Northbridge Advisory Ltd."),
    ("Westgate Systems", "Westgate Systems Inc."),
    ("Greenfield Supply", "Greenfield Supply LLP"),
    ("Riverstone Bio", "Riverstone Bio Corp."),
    ("Alderbrook Freight", "Alderbrook Freight Ltd."),
    ("SummitGrid Cloud", "SummitGrid Cloud Inc."),
)
_EN_STREETS = ("24 Bishopsgate", "118 King Street", "402 Beacon Avenue", "75 Market Street", "19 High Holborn")
_EN_CITIES = (("London", "EC2N 4AG", "+44 20"), ("Boston", "02110", "+1 617"), ("Chicago", "60601", "+1 312"))

# ---------------------------------------------------------------------------
# Disjoint fictional OOD entity banks (zero overlap with values.py / gen_fresh.py / train)
# ---------------------------------------------------------------------------
_OOD_ES_MALE = (
    "Aitor", "Braulio", "Cipriano", "Damián", "Evaristo", "Fermín", "Genaro", "Hipólito",
    "Isidro", "Jacinto", "Leandro", "Mariano", "Néstor", "Quintín", "Ramiro", "Saturnino",
    "Teodoro", "Ulises", "Valerio", "Wenceslao", "Zacarías", "Eusebio", "Aníbal", "Basilio",
    "Cándido", "Elías", "Fausto", "Guzmán", "Higinio", "Pascual",
)
_OOD_ES_FEMALE = (
    "Adelaida", "Cayetana", "Dorotea", "Estefanía", "Felisa", "Genoveva", "Hortensia",
    "Josefina", "Leocadia", "Natividad", "Palmira", "Remedios", "Soledad", "Trinidad",
    "Zulema", "Araceli", "Candelaria", "Dionisia", "Encarna", "Fabiola", "Herminia", "Iria",
    "Lourdes", "Nieves", "Olimpia", "Purificación", "Rufina", "Vanesa", "Azucena", "Carlota",
)
_OOD_ES_SURNAMES = (
    "Ballesteros", "Cañizares", "Domenech", "Escudero", "Fontanals", "Heredero", "Ibarrola",
    "Larrinaga", "Manzanero", "Oyarzábal", "Peñalver", "Recalde", "Santamaría", "Torregrosa",
    "Urrutia", "Valderrama", "Yagüe", "Zabaleta", "Aramburu", "Berenguer", "Carvajal",
    "Delicado", "Echeverría", "Fuster", "Galdós", "Hinojal", "Izaguirre", "Mendoza",
    "Olmedo", "Paniagua", "Riquelme", "Solano", "Albaladejo", "Bocanegra", "Cifuentes",
    "Escalona", "Fuenteseca", "Hontoria", "Irureta", "Villalobos",
)
_OOD_ES_COMPANIES = (
    ("Astillero Cantábrico", "Astillero Cantábrico S.A.", "astillerocantabrico.es"),
    ("Bodegas Somontano Sur", "Bodegas Somontano Sur S.L.", "somontanosur.es"),
    ("Cerámicas Turia", "Cerámicas Turia S.L.U.", "ceramicasturia.es"),
    ("Destilerías Guadiana", "Destilerías Guadiana S.A.", "destileriasguadiana.es"),
    ("Embalajes Ebro", "Embalajes Ebro S. Coop.", "embalajesebro.es"),
    ("Ferretería Miño", "Ferretería Miño S.L.", "ferreteriamino.es"),
    ("Gráficas Duero", "Gráficas Duero S.L.", "graficasduero.es"),
    ("Hidráulica Segura", "Hidráulica Segura S.A.", "hidraulicasegura.es"),
    ("Ingeniería Pisuerga", "Ingeniería Pisuerga S.L.", "ingpisuerga.es"),
    ("Joyería Tajo", "Joyería Tajo S.L.", "joyeriatajo.es"),
    ("Laboratorios Sil", "Laboratorios Sil S.A.", "labssil.es"),
    ("Maderas Nalón", "Maderas Nalón S.L.", "maderasnalon.es"),
    ("Naviera Alborán", "Naviera Alborán S.A.", "navieraalboran.es"),
    ("Óptica Genil", "Óptica Genil S.L.", "opticagenil.es"),
    ("Papelera Ter", "Papelera Ter S.A.", "papelerater.es"),
    ("Química Júcar", "Química Júcar S.L.", "quimicajucar.es"),
    ("Reciclajes Nervión", "Reciclajes Nervión S.L.", "reciclajesnervion.es"),
    ("Siderurgia Arga", "Siderurgia Arga S.A.", "siderurgiaarga.es"),
    ("Textiles Llobregat", "Textiles Llobregat S.L.", "textilesllobregat.es"),
    ("Viveros Guadalete", "Viveros Guadalete S. Coop.", "viverosguadalete.es"),
)
_OOD_ES_STREETS = (
    "C/ de la Albufera, 18, 2º B",
    "Avda. de los Tilares, 74, nave 4",
    "Paseo de la Estación, 9, entreplanta",
    "Ronda del Ferrocarril, 52, local 3",
    "Plaza de los Fueros, 11, 4º izq.",
    "C/ del Mirador, 27, bajo",
    "Camino de las Huertas, 63, módulo 7",
    "Travesía del Puerto, 15, 1º C",
)
_OOD_ES_CITIES = (
    ("Logroño", "26003"),
    ("Burgos", "09004"),
    ("Pamplona", "31002"),
    ("Vitoria-Gasteiz", "01008"),
    ("Albacete", "02005"),
    ("Tarragona", "43001"),
    ("Lugo", "27002"),
    ("Huelva", "21004"),
    ("Badajoz", "06005"),
    ("Castellón", "12003"),
)
_OOD_EN_MALE = (
    "Albert", "Bernard", "Declan", "Elliott", "Fletcher", "Garrett", "Harvey", "Ian",
    "Jasper", "Keegan", "Lachlan", "Niall", "Oswald", "Raymond", "Stanley", "Tobias",
    "Vincent", "Conrad", "Gilbert", "Hector", "Leonard", "Norman", "Percival", "Wallace",
)
_OOD_EN_FEMALE = (
    "Agnes", "Beryl", "Delilah", "Edith", "Florence", "Gladys", "Iris", "Judith",
    "Kirsten", "Lucille", "Margaret", "Nadine", "Ophelia", "Regina", "Sylvia", "Una",
    "Valerie", "Winifred", "Cecilia", "Matilda", "Audrey", "Constance", "Mabel", "Prudence",
)
_OOD_EN_SURNAMES = (
    "Ashworth", "Barton", "Dalton", "Everett", "Finch", "Granger", "Hargreaves", "Ingram",
    "Jarvis", "Kerrigan", "Langford", "MacAllister", "Northcote", "Ogilvy", "Pemberton", "Quigley",
    "Sutton", "Underwood", "Vaughan", "Yardley", "Cromwell", "Dunlop", "Lovelace", "Maddox",
    "Newell", "Pritchard", "Rowland", "Tanner", "Wainwright", "Beresford", "Drummond", "Kavanagh",
)
_OOD_EN_COMPANIES = (
    ("Brampton Acoustics", "Brampton Acoustics Ltd.", "bramptonacoustics.co.uk"),
    ("Cairnstone Marine", "Cairnstone Marine LLC", "cairnstonemarine.com"),
    ("Dunmore Photonics", "Dunmore Photonics Inc.", "dunmorephotonics.com"),
    ("Elmwood Packaging", "Elmwood Packaging LLP", "elmwoodpack.co.uk"),
    ("Fallowfield Biotech", "Fallowfield Biotech Ltd.", "fallowfieldbio.co.uk"),
    ("Garrick Precision", "Garrick Precision Corp.", "garrickprecision.com"),
    ("Hawksley Logistics", "Hawksley Logistics Ltd.", "hawksleylogistics.co.uk"),
    ("Ironbark Robotics", "Ironbark Robotics Inc.", "ironbarkrobotics.com"),
    ("Kelso Instrumentation", "Kelso Instrumentation Ltd.", "kelsoinstruments.co.uk"),
    ("Larkspur Textiles", "Larkspur Textiles LLC", "larkspurtextiles.com"),
    ("Moorland Energy", "Moorland Energy PLC", "moorlandenergy.co.uk"),
    ("Newhaven Materials", "Newhaven Materials Inc.", "newhavenmaterials.com"),
    ("Oakhaven Analytics", "Oakhaven Analytics Ltd.", "oakhavenanalytics.co.uk"),
    ("Pennine Hydraulics", "Pennine Hydraulics Ltd.", "penninehydraulics.co.uk"),
    ("Redbridge Avionics", "Redbridge Avionics Corp.", "redbridgeavionics.com"),
    ("Silverdale Foundry", "Silverdale Foundry LLC", "silverdalefoundry.com"),
)
_OOD_EN_STREETS = (
    "83 Cornhill, Suite 4B",
    "142 Portland Street, Floor 3",
    "59 Harborview Way",
    "310 St Vincent Street",
    "27 Broad Quay, Unit 6",
    "615 Wabash Avenue, Ste 900",
)
_OOD_EN_CITIES = (
    ("Manchester", "M1 4BE", "+44 161"),
    ("Edinburgh", "EH2 4DR", "+44 131"),
    ("Bristol", "BS1 4DJ", "+44 117"),
    ("Seattle", "98104", "+1 206"),
    ("Denver", "80202", "+1 303"),
    ("Dublin", "D02 X285", "+353 1"),
)

_MESSY_OOD_STYLE_HINTS: dict[str, tuple[str, ...]] = {
    "email": (
        "Forwarded multi-reply email thread (`Re: Fwd:`) with quoted history, abrupt mobile sign-off, and mixed inline Cc/To headers. Repeat at least one person via formal honorific or surname and at least one company via trade name.",
        "Hasty reply-all billing escalation sent from a phone with minor punctuation shortcuts, bulleted invoice breakdown, and a comma-inverted contact directory line (`Surname, Given`).",
        "Informal email thread forwarding an external vendor dispute with pasted quote lines (`> ...`), multiple mentioned parties, and non-PII invoice/SKU/20-digit tracking codes that MUST remain untagged.",
    ),
    "contract": (
        "Dense pasted MSA/SOW addendum excerpt with numbered clauses (`4.2(b)`), parenthetical party definitions, signatory block using comma-inverted name (`Surname, Given`), and statutory citations kept untagged.",
        "Redlined commercial supply clause with bracketed reviewer notes (`[CHECK NET-45]`), cross-references to both legal and trade company names, and payment bank instructions.",
    ),
    "hr": (
        "Messy internal HR payroll / grievance escalation note containing an employee roster line in `Surname, Given` format, tax/social IDs, bank account for salary adjustment, and statutory labor references kept untagged.",
        "Cross-border onboarding/relocation HR thread mixing English and Spanish operational notes, manager sign-off, and personal contact/address details alongside non-PII policy/ticket codes.",
    ),
    "legal": (
        "Draft extrajudicial demand / GDPR DPA compliance notice citing public legislation (`Ley 39/2015`, `Art. 14 RGPD`, or `GDPR Art. 28`) and public agencies (AEAT/TGSS/HMRC/IRS) untagged, while referencing parties multiple times with formal honorifics (`D.`, `el Sr.`, `la Sra.`, `Mr.`, `Ms.`).",
        "Dense pasted notary/compliance review memo with multiple parties, cross-referenced tax IDs, registered address, and non-PII docket/expediente codes.",
    ),
    "support": (
        "Chaotic multi-turn customer support / Slack-style incident log with `[09:14]` timestamps, quick agent follow-ups, billing refund check with masked card + 20-digit reference + SKU untagged, and repeated customer/account mentions.",
        "Messy tier-2 billing ticket pasted from a CRM with raw key-value fields (`Customer:`, `Ref:`, `Amount:`), shorthand notes, and phone/email/IBAN verification.",
    ),
    "ocr": (
        "Noisy OCR-scanned document excerpt with broken page header (`--- SCAN PAG 1/2 ---`), irregular double spaces, broken colons (`NIF :`, `IBAN :`), occasional awkward line wraps, and spaced-out digits inside tagged IDs/IBANs while keeping every sensitive span cleanly wrapped in `{{entity_id|surface}}`.",
        "Imperfectly OCR'd remittance advice / scanned commercial notice with ALL-CAPS noisy section headers, slightly mangled spacing around punctuation, and OCR-split numbers inside tagged spans.",
    ),
}

_INLINE_TAG_RE = re.compile(r"\{\{([a-zA-Z0-9_\-]+)\|([^}]+?)\}\}")

_GEN_SYSTEM_PROMPT = """\
You are a synthetic data author creating realistic Spanish, English, or mixed ES/EN
business documents + user task prompts for training a local round-trip privacy proxy.
Use ONLY the synthetic entities provided in the brief (never invent real PII or extra
unlisted personal names, sign-off names, colleagues, phone numbers, emails, or IDs).
Wrap EVERY sensitive mention in inline markup:
  {{entity_id|exact surface text}}
Example:
  {{person_1|Juan García López}} ({{id_1|12345678Z}}) de {{company_1|Talleres Norte S.L.}}
  ... Como dijo {{person_1|el Sr. García}}, la factura #2026-418 por 4.250 € sigue pendiente.

If the brief specifies pii_free=true, include NO personal/client identifiers and NO {{...}} tags.
Keep non-PII business details (invoice numbers, SKUs, amounts, dates, legal citations,
public agencies like AEAT/TGSS/HMRC/IRS, masked cards) untagged and intact.

Return STRICT JSON with a single key:
  {"tagged_text": "..."}
"""


def _build_name_banks() -> tuple[frozenset[str], frozenset[str]]:
    """Build folded first-name and surname banks for detecting invented untagged names."""
    firsts: set[str] = set()
    surnames: set[str] = set()
    for bank in (V.COMMON_MALE, V.COMMON_FEMALE, _EN_MALE, _EN_FEMALE, _OOD_ES_MALE, _OOD_ES_FEMALE, _OOD_EN_MALE, _OOD_EN_FEMALE):
        for entry in bank:
            for tok in re.findall(r"[a-z]{3,}", _fold(entry)):
                if tok not in {"del", "los", "las"}:
                    firsts.add(tok)
    for bank in (V.COMMON_SURNAMES, _EN_SURNAMES, _OOD_ES_SURNAMES, _OOD_EN_SURNAMES):
        for entry in bank:
            for tok in re.findall(r"[a-z]{3,}", _fold(entry)):
                if tok not in {"del", "los", "las"}:
                    surnames.add(tok)
    for males, females, surs, _ in V.FOREIGN_NAMES.values():
        for entry in (*males, *females):
            for tok in re.findall(r"[a-z]{3,}", _fold(entry)):
                if tok not in {"del", "los", "las"}:
                    firsts.add(tok)
        for entry in surs:
            for tok in re.findall(r"[a-z]{3,}", _fold(entry)):
                if tok not in {"del", "los", "las"}:
                    surnames.add(tok)
    return frozenset(firsts), frozenset(surnames)


_BANK_FIRST_NAMES: frozenset[str] = frozenset()
_BANK_SURNAMES: frozenset[str] = frozenset()
_BANK_ALL_NAMES: frozenset[str] = frozenset()

_NAME_PARTICLE = r"(?:de(?:l|\s+la|\s+los|\s+las)?\s+|van\s+|von\s+|el\s+)"
_CAP_WORD = r"[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{1,24}"
_CAP_NAME_SPAN_2PLUS = rf"({_CAP_WORD}(?:\s+{_NAME_PARTICLE}?{_CAP_WORD}){{1,3}})"
_CAP_NAME_SPAN_1PLUS = rf"({_CAP_WORD}(?:\s+{_NAME_PARTICLE}?{_CAP_WORD}){{0,3}})"

# Case-insensitive cues, case-sensitive capitalized name capture.
_SIGNOFF_NAME_RE = re.compile(
    r"(?:^|[\n\r.;:])[ \t]*(?i:"
    r"(?:un\s+)?saludos?(?:\s+cordiales?)?|"
    r"atentamente|atte\.?|cordialmente|recibe\s+un\s+saludo|"
    r"firmado(?:\s+por)?|fdo\.?|"
    r"(?:best|kind|warm)\s+regards|regards|sincerely|"
    r"yours\s+(?:sincerely|faithfully|truly)|best|cheers"
    r")[ \t]*[,:\-–—]?[ \t]*(?:\r?\n[ \t]*|[ \t]+)"
    + _CAP_NAME_SPAN_1PLUS
)

_SALUTATION_HEADER_NAME_RE = re.compile(
    r"(?:^|[\n\r.;:])[ \t]*(?i:"
    r"estimad[oa]s?|querid[oa]s?|hola|buenos\s+d[ií]as|buenas\s+tardes|"
    r"dear|hello|hi|"
    r"from|to|cc|bcc|remitente|destinatario|contacto|att\.?|attn\.?|"
    r"sr\.?|sra\.?|srta\.?|d\.|d[ñn]a\.?|mr\.?|ms\.?|mrs\.?|dr\.?"
    r")[ \t]*[,:\-–—]?[ \t]+"
    + _CAP_NAME_SPAN_1PLUS
)

_ANY_CAP_NAME_SPAN_RE = re.compile(rf"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ]){_CAP_NAME_SPAN_2PLUS}(?![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])")

# Non-person capitalized organizational/department/boilerplate phrases allowed after cues.
_GENERIC_SIGNOFF_TOKENS: frozenset[str] = frozenset({
    "equipo", "departamento", "direccion", "administracion", "contabilidad", "facturacion",
    "soporte", "servicio", "tecnico", "recursos", "humanos", "gerencia", "atencion", "cliente",
    "clientes", "proveedor", "proveedores", "secretaria", "asesoria", "juridico", "legal",
    "fiscal", "financiero", "comercial", "operaciones", "compras", "ventas", "calidad",
    "team", "department", "support", "operations", "service", "services", "billing", "accounts",
    "payable", "receivable", "finance", "human", "resources", "management", "compliance",
    "customer", "client", "clients", "vendor", "staff", "office", "desk", "group", "division",
    "sir", "madam", "all", "everyone", "todos", "todas", "gracias", "thanks", "nota", "note",
    "referencias", "references", "detalle", "notes", "factura", "invoice", "contrato", "contract",
    "anexo", "articulo", "ley", "real", "decreto", "agencia", "tributaria", "seguridad", "social",
    "tesoreria", "general", "hacienda", "ministerio", "ayuntamiento", "comision", "europea",
    "reglamento", "estatuto", "trabajadores", "codigo", "comercio", "proteccion", "datos",
    "type", "soc2", "gdpr", "rgpd", "hmrc", "aeat", "tgss", "sepe", "boe", "borme", "irs",
})


def _fold(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


_BANK_FIRST_NAMES, _BANK_SURNAMES = _build_name_banks()
_BANK_ALL_NAMES = _BANK_FIRST_NAMES | _BANK_SURNAMES


def check_api_keys() -> dict[str, dict[str, Any]]:
    """Report presence of provider & partner API keys in environment (never prints values)."""
    all_vars = {
        "nebius": "NEBIUS_API_KEY",
        "mistral": "MISTRAL_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "openai": "OPENAI_API_KEY",
        "firecrawl": "FIRECRAWL_API_KEY",
    }
    report: dict[str, dict[str, Any]] = {}
    for name, env_var in all_vars.items():
        val = os.environ.get(env_var, "")
        report[name] = {
            "env_var": env_var,
            "exported": bool(val.strip()),
            "length": len(val.strip()) if val.strip() else 0,
        }
    return report


def _make_en_ssn(rng: random.Random) -> str:
    area = rng.choice([x for x in range(100, 899) if x != 666])
    return f"{area:03d}-{rng.randint(10, 99):02d}-{rng.randint(1000, 9999):04d}"


def build_scenario_spec(
    rng: random.Random,
    idx: int,
    language: str,
    domain: str,
    *,
    pii_free_rate: float = 0.11,
    messy_ood: bool = False,
) -> dict[str, Any]:
    """Deterministically build a grounded synthetic entity roster (2-6 entities or PII-free)."""
    pii_free = rng.random() < pii_free_rate
    ocr_style = domain == "ocr"
    inv_no = V.invoice_number(rng, 2026)
    sku = V.product_code(rng)
    lookalike_20 = V.ccc_lookalike(rng)
    masked_card = V.masked_card(rng)
    amount = (
        f"${rng.randint(450, 9500):,}.00"
        if language == "en"
        else V.money(rng, round(rng.uniform(450, 7200), 2))
    )

    _OOD_EN_LAWS = (
        "ISO/IEC 27001:2022",
        "UK DPA 2018 s.45",
        "CCPA §1798.100",
        "NIS2 Directive Art. 21",
        "PCI-DSS v4.0 Req. 3",
    )
    _OOD_ES_LAWS = (
        "RD 1619/2012 (Facturación)",
        "LO 3/2018 (LOPDGDD)",
        "LSSI-CE Art. 21",
        "Art. 28 RGPD / ENS Alto",
        "ISO/IEC 27701:2019",
    )
    non_pii = {
        "invoice_number": inv_no,
        "sku": sku,
        "lookalike_20d_ref": lookalike_20,
        "masked_card": masked_card,
        "amount": amount,
        "law_ref": (
            rng.choice(_OOD_EN_LAWS) if language == "en" else rng.choice(_OOD_ES_LAWS)
        ) if messy_ood else (
            "GDPR Art. 28 / SOC2 Type II" if language == "en" else rng.choice(V.LEGAL_REFS)
        ),
        "public_body": "HMRC / IRS" if language == "en" else rng.choice(V.PUBLIC_BODIES),
    }

    entities: dict[str, dict[str, Any]] = {}
    if not pii_free:
        n_people = rng.choice([1, 2, 2, 3])
        n_companies = rng.choice([1, 1, 2])

        if messy_ood:
            if language == "en":
                surnames = rng.sample(_OOD_EN_SURNAMES, n_people)
                comps = rng.sample(_OOD_EN_COMPANIES, n_companies)
                for ci, (trade, legal, dom) in enumerate(comps, start=1):
                    city, zc, pref = rng.choice(_OOD_EN_CITIES)
                    entities[f"company_{ci}"] = {
                        "type": "COMPANY",
                        "canonical": legal,
                        "trade_name": trade,
                        "gender": "N",
                        "number": "SG",
                        "domain": dom,
                    }
                    entities[f"addr_{ci}"] = {
                        "type": "ADDRESS",
                        "canonical": f"{rng.choice(_OOD_EN_STREETS)}, {city} {zc}",
                    }
                    entities[f"phone_{ci}"] = {
                        "type": "PHONE",
                        "canonical": f"{pref} {rng.randint(200, 999)} {rng.randint(1000, 9999)}",
                    }
                dom1 = entities["company_1"]["domain"]
                for pi in range(1, n_people + 1):
                    gender = rng.choice(["M", "F"])
                    first = rng.choice(_OOD_EN_MALE if gender == "M" else _OOD_EN_FEMALE)
                    sur = surnames[pi - 1]
                    full = f"{first} {sur}"
                    entities[f"person_{pi}"] = {
                        "type": "PERSON",
                        "canonical": full,
                        "formal_ref": f"{'Mr.' if gender == 'M' else 'Ms.'} {sur}",
                        "inverted_ref": f"{sur}, {first}",
                        "gender": gender,
                        "number": "SG",
                    }
                    entities[f"email_{pi}"] = {
                        "type": "EMAIL",
                        "canonical": f"{first.lower()}.{sur.lower()}.{rng.randint(10, 99)}@{dom1}",
                    }
                entities["ssn_1"] = {"type": "SSN", "canonical": _make_en_ssn(rng)}
                entities["iban_1"] = {"type": "IBAN", "canonical": V.bank_account(rng).iban_text(rng)}
            else:
                surnames_pool = rng.sample(_OOD_ES_SURNAMES, n_people * 2)
                comps = rng.sample(_OOD_ES_COMPANIES, n_companies)
                for ci, (trade, legal, dom) in enumerate(comps, start=1):
                    city, zc = rng.choice(_OOD_ES_CITIES)
                    cif_letter = rng.choice(("B", "A", "F", "B", "B"))
                    cif_body = f"{rng.randint(1000000, 9999999)}"
                    cif_val = PV.make_cif(cif_letter, cif_body)
                    entities[f"company_{ci}"] = {
                        "type": "COMPANY",
                        "canonical": legal,
                        "trade_name": trade,
                        "gender": "F",
                        "number": "SG",
                        "domain": dom,
                    }
                    entities[f"cif_{ci}"] = {"type": "CIF", "canonical": cif_val}
                    if ci == 1:
                        entities["iban_1"] = {"type": "IBAN", "canonical": V.bank_account(rng).iban_text(rng)}
                        entities["addr_1"] = {
                            "type": "ADDRESS",
                            "canonical": f"{rng.choice(_OOD_ES_STREETS)}, {zc} {city}",
                        }
                dom1 = entities["company_1"]["domain"]
                for pi in range(1, n_people + 1):
                    gender = rng.choice(["M", "F"])
                    first = rng.choice(_OOD_ES_MALE if gender == "M" else _OOD_ES_FEMALE)
                    sur1 = surnames_pool[(pi - 1) * 2]
                    sur2 = surnames_pool[(pi - 1) * 2 + 1]
                    full = f"{first} {sur1} {sur2}"
                    formal = f"{'el Sr.' if gender == 'M' else 'la Sra.'} {sur1}"
                    entities[f"person_{pi}"] = {
                        "type": "PERSON",
                        "canonical": full,
                        "formal_ref": formal,
                        "inverted_ref": f"{sur1} {sur2}, {first}",
                        "gender": gender,
                        "number": "SG",
                    }
                    slug_f = V.slug(first)
                    slug_s = V.slug(sur1)
                    email_dom = dom1 if pi == 1 else f"correo-{slug_s}.es"
                    entities[f"email_{pi}"] = {
                        "type": "EMAIL",
                        "canonical": f"{slug_f[0]}.{slug_s}{rng.randint(10, 99)}@{email_dom}",
                    }
                    if pi == 1:
                        if rng.random() < 0.28:
                            id_label = "NIE"
                            id_val = PV.make_nie(rng.choice(("X", "Y", "Z")), rng.randint(1000000, 9999999))
                        else:
                            id_label = "NIF"
                            id_val = PV.make_dni(rng.randint(10000000, 99999999))
                        entities["id_1"] = {"type": id_label, "canonical": id_val}
                        entities["phone_1"] = {
                            "type": "PHONE",
                            "canonical": f"+34 {rng.choice((6, 7))}{rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(100, 999)}",
                        }
        elif language == "en":
            surnames = rng.sample(_EN_SURNAMES, n_people)
            comps = rng.sample(_EN_COMPANIES, n_companies)
            for ci, (trade, legal) in enumerate(comps, start=1):
                city, zc, pref = rng.choice(_EN_CITIES)
                dom = f"{V.slug(trade)}.com"
                entities[f"company_{ci}"] = {
                    "type": "COMPANY",
                    "canonical": legal,
                    "trade_name": trade,
                    "gender": "N",
                    "number": "SG",
                    "domain": dom,
                }
                entities[f"addr_{ci}"] = {
                    "type": "ADDRESS",
                    "canonical": f"{rng.choice(_EN_STREETS)}, {city} {zc}",
                }
                entities[f"phone_{ci}"] = {
                    "type": "PHONE",
                    "canonical": f"{pref} {rng.randint(200, 999)} {rng.randint(1000, 9999)}",
                }
            dom1 = entities["company_1"]["domain"]
            for pi in range(1, n_people + 1):
                gender = rng.choice(["M", "F"])
                first = rng.choice(_EN_MALE if gender == "M" else _EN_FEMALE)
                sur = surnames[pi - 1]
                full = f"{first} {sur}"
                entities[f"person_{pi}"] = {
                    "type": "PERSON",
                    "canonical": full,
                    "formal_ref": f"{'Mr.' if gender == 'M' else 'Ms.'} {sur}",
                    "gender": gender,
                    "number": "SG",
                }
                entities[f"email_{pi}"] = {
                    "type": "EMAIL",
                    "canonical": f"{first.lower()}.{sur.lower()}@{dom1}",
                }
            entities["ssn_1"] = {"type": "SSN", "canonical": _make_en_ssn(rng)}
            entities["iban_1"] = {"type": "IBAN", "canonical": V.bank_account(rng).iban_text(rng)}
        else:
            used_surnames: set[str] = set()
            people_objs: list[V.Person] = []
            for _ in range(n_people):
                p = V.make_person(rng)
                while p.first_surname in used_surnames:
                    p = V.make_person(rng)
                used_surnames.add(p.first_surname)
                people_objs.append(p)
            comp_objs = [V.make_company(rng) for _ in range(n_companies)]
            for ci, comp in enumerate(comp_objs, start=1):
                entities[f"company_{ci}"] = {
                    "type": "COMPANY",
                    "canonical": comp.name,
                    "trade_name": comp.trade_name,
                    "gender": "F",
                    "number": "SG",
                }
                entities[f"cif_{ci}"] = {"type": "CIF", "canonical": comp.cif}
                if ci == 1:
                    entities["iban_1"] = {"type": "IBAN", "canonical": comp.account.iban_text(rng)}
                    entities["addr_1"] = {
                        "type": "ADDRESS",
                        "canonical": f"{comp.address}, {comp.place.postcode} {comp.place.city}",
                    }
            for pi, p in enumerate(people_objs, start=1):
                entities[f"person_{pi}"] = {
                    "type": "PERSON",
                    "canonical": p.full,
                    "formal_ref": p.formal_ref(True),
                    "gender": p.gender,
                    "number": "SG",
                }
                entities[f"email_{pi}"] = {
                    "type": "EMAIL",
                    "canonical": V.corporate_email(rng, p, comp_objs[0]) if pi == 1 else p.email,
                }
                if pi == 1:
                    entities["id_1"] = {"type": p.id_label, "canonical": p.id_value}
                    entities["phone_1"] = {"type": "PHONE", "canonical": p.phone}

    brief: dict[str, Any] = {
        "idx": idx,
        "language": language,
        "domain": domain,
        "pii_free": pii_free,
        "ocr_noise": ocr_style,
        "entities": entities,
        "non_pii_preserve": list(non_pii.values()) if messy_ood else non_pii,
    }
    style_extra = ""
    if messy_ood:
        hints = _MESSY_OOD_STYLE_HINTS.get(domain, ())
        chosen_hint = hints[idx % len(hints)] if hints else ""
        if pii_free:
            style_extra = (
                f"Style: {chosen_hint}\n"
                f"CRITICAL (pii_free=true): Include ALL strings from non_pii_preserve verbatim as plain text (NO curly braces!), "
                f"use generic departments/roles only (e.g. 'Accounts Payable', 'Departamento de Facturación'), and emit ZERO personal names, "
                f"ZERO emails, ZERO phones, and ZERO {{{{...}}}} tags.\n"
            )
        else:
            style_extra = (
                f"Style: {chosen_hint}\n"
                f"STRICT RULES:\n"
                f"1. Keep the opening 1-sentence user task instruction GENERIC with NO entity names/IDs/companies (e.g., 'Resume este hilo y revisa los importes.' or 'Summarize this messy ticket and list action items.').\n"
                f"2. Include at least 3 strings from non_pii_preserve verbatim as PLAIN TEXT with NO curly braces.\n"
                f"3. ONLY keys listed in \"entities\" ({', '.join(entities.keys())}) may appear inside {{{{entity_id|surface}}}}. NEVER invent extra emails (e.g. contacto@...), extra people, extra companies, or extra addresses.\n"
                f"4. For each entity you use, include its EXACT \"canonical\" value at least once inside {{{{entity_id|canonical}}}}, AND mention person_1 and company_1 a second time via formal_ref/inverted_ref/trade_name wrapped in {{{{person_1|...}}}} / {{{{company_1|...}}}}.\n"
                f"5. EVERY SINGLE appearance of ANY entity name, surname, trade name, email, phone, address, or ID anywhere in the text (Subject, From, To, Cc, body, quotes, sign-off) MUST be wrapped in {{{{entity_id|surface}}}}.\n"
                f"6. Keep the whole document dense and concise (~120–200 words).\n"
            )
    user_prompt = (
        f"Create item #{idx} (language={language}, domain={domain}, pii_free={pii_free}).\n"
        f"Write a natural user instruction followed by a realistic {domain} document using ONLY "
        f"the brief below. Tag every sensitive mention as {{{{entity_id|surface_text}}}}.\n"
        f"{style_extra}"
        f"{json.dumps(brief, ensure_ascii=False, indent=2)}"
    )
    return {
        "idx": idx,
        "language": language,
        "domain": domain,
        "pii_free": pii_free,
        "ocr_noise": ocr_style,
        "entities": entities,
        "non_pii_preserve": non_pii,
        "messages": [
            {"role": "system", "content": _GEN_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }


def _build_from_tagged_text(
    tagged_text: str,
    entities: dict[str, dict[str, Any]],
    *,
    item_id: str,
    spec: dict[str, Any],
    provider: str,
    model: str,
    seed: int,
    split: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Deterministically compile `{{entity_id|surface}}` markup via `ProxyDocBuilder`."""
    if "{{" in tagged_text or "}}" in tagged_text:
        # Check for leftover broken braces outside valid tags
        stripped_tags = _INLINE_TAG_RE.sub("", tagged_text)
        if "{{" in stripped_tags or "}}" in stripped_tags or "trade_name|" in stripped_tags or "formal_ref|" in stripped_tags or "inverted_ref|" in stripped_tags:
            return None, "malformed_leftover_markup"
    elif "trade_name|" in tagged_text or "formal_ref|" in tagged_text or "inverted_ref|" in tagged_text:
        return None, "malformed_leftover_markup"

    b = ProxyDocBuilder()
    for eid, meta in entities.items():
        b.register(
            eid,
            meta["type"],
            meta["canonical"],
            gender=meta.get("gender"),
            number=meta.get("number"),
        )

    pos = 0
    for m in _INLINE_TAG_RE.finditer(tagged_text):
        if m.start() > pos:
            b.text(tagged_text[pos : m.start()])
        eid = m.group(1).strip()
        surface = m.group(2)
        if eid not in entities:
            return None, f"unknown_entity_id_in_markup:{eid}"
        b.mention(eid, surface)
        pos = m.end()
    if pos < len(tagged_text):
        b.text(tagged_text[pos:])

    row = b.build(
        item_id=item_id,
        language=spec["language"],
        domain=spec["domain"],
        template=f"unstructured_{spec['domain']}_{spec['language']}",
        split=split,
        source=f"{provider}_unstructured",
        generator_model=f"{provider}:{model}",
        seed=seed,
        ocr_noise=bool(spec.get("ocr_noise")),
    )
    return row, None


def _build_by_relocating_mentions(
    source_text: str,
    raw_mentions: list[dict[str, Any]],
    entities: dict[str, dict[str, Any]],
    *,
    item_id: str,
    spec: dict[str, Any],
    provider: str,
    model: str,
    seed: int,
    split: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Re-locate mention substrings deterministically in Python (never trusting LLM offsets)."""
    spans: list[tuple[int, int, str, str, str]] = []
    # Deduplicate (text, entity_id, type) and locate every occurrence in source_text longest-first.
    unique_specs: list[tuple[str, str, str]] = []
    seen_u: set[tuple[str, str]] = set()
    for m in raw_mentions:
        txt = str(m.get("text", "")).strip()
        eid = str(m.get("entity_id", "")).strip()
        etype = normalize_entity_type(str(m.get("type", entities.get(eid, {}).get("type", ""))))
        if not txt or not eid or etype not in ENTITY_TYPES:
            continue
        if (txt, eid) not in seen_u:
            seen_u.add((txt, eid))
            unique_specs.append((txt, eid, etype))

    unique_specs.sort(key=lambda x: len(x[0]), reverse=True)
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    for txt, eid, etype in unique_specs:
        start_search = 0
        while True:
            idx = source_text.find(txt, start_search)
            if idx == -1:
                break
            end = idx + len(txt)
            if not _overlaps(idx, end):
                spans.append((idx, end, txt, eid, etype))
                occupied.append((idx, end))
            start_search = end

    spans.sort(key=lambda x: x[0])
    b = ProxyDocBuilder()
    for eid, meta in entities.items():
        b.register(
            eid,
            meta["type"],
            meta["canonical"],
            gender=meta.get("gender"),
            number=meta.get("number"),
        )

    pos = 0
    for s, e, txt, eid, etype in spans:
        if s > pos:
            b.text(source_text[pos:s])
        if eid not in entities:
            b.mention(eid, txt, entity_type=etype, canonical=txt)
        else:
            b.mention(eid, txt)
        pos = e
    if pos < len(source_text):
        b.text(source_text[pos:])

    row = b.build(
        item_id=item_id,
        language=spec["language"],
        domain=spec["domain"],
        template=f"unstructured_{spec['domain']}_{spec['language']}",
        split=split,
        source=f"{provider}_unstructured",
        generator_model=f"{provider}:{model}",
        seed=seed,
        ocr_noise=bool(spec.get("ocr_noise")),
    )
    return row, None


def _is_generic_non_person_phrase(span: str) -> bool:
    """Return True if a capitalized span is a generic department/role/boilerplate phrase."""
    toks = [t for t in re.findall(r"[a-z]{2,}", _fold(span)) if t not in {"de", "del", "la", "el", "los", "las", "of", "the", "and", "y", "a", "en", "por", "para"}]
    if not toks:
        return True
    return all(t in _GENERIC_SIGNOFF_TOKENS for t in toks)


def _independent_roster_leak_check(
    anonymized: str,
    entities: dict[str, dict[str, Any]],
) -> list[str]:
    """Anti-circular check: verify ZERO roster values, check-digit IDs, or invented PII remain in `anonymized`.

    Catches both:
    - Untagged roster values (IDs, phones, emails, names, companies from the brief).
    - Invented non-roster PII hallucinated by the generator LLM (check-digit IDs,
      emails, phone numbers, sign-off/salutation names, or unlisted multi-token names
      from the ES/EN name banks).
    """
    leaks: list[str] = []

    # 1. Independent check-digit structured ID scan on anonymized text.
    hits = PV.scan_structured_ids(anonymized)
    for h in hits:
        leaks.append(f"unannotated_structured_id:{h.id_type}:{h.value}")

    # 2. Strip valid placeholders and check every roster value directly.
    plain = re.sub(r"\[[A-Z0-9_]+_[1-9]\d{0,2}\]", " ", anonymized)
    plain_folded = _fold(plain)
    plain_compact = PV.compact(plain)
    plain_digits = re.sub(r"\D", "", plain)

    stop = {"del", "las", "los", "sra", "srta", "don", "dona", "ltd", "inc", "llp", "corp", "group", "sociedad", "limitada", "anonima"}

    for eid, meta in entities.items():
        etype = normalize_entity_type(str(meta.get("type", "")))
        canon = str(meta.get("canonical", "")).strip()
        if not canon:
            continue

        if etype in ("NIF", "NIE", "CIF", "NSS", "SSN", "IBAN", "BANKACCOUNT"):
            c = PV.compact(canon)
            if len(c) >= 6 and c in plain_compact:
                leaks.append(f"unannotated_roster_{etype}:{eid}")
                continue
            d = re.sub(r"\D", "", canon)
            if etype in ("IBAN", "BANKACCOUNT") and len(d) >= 8 and d[-8:] in plain_digits:
                leaks.append(f"unannotated_roster_tail_{etype}:{eid}")
            elif len(d) >= 6 and d in plain_digits:
                leaks.append(f"unannotated_roster_digits_{etype}:{eid}")
        elif etype == "PHONE":
            d = re.sub(r"\D", "", canon)
            sub = d[-9:] if len(d) >= 9 else d
            if len(sub) >= 7 and sub in plain_digits:
                leaks.append(f"unannotated_roster_PHONE:{eid}")
        elif etype == "EMAIL":
            if _fold(canon) in plain_folded:
                leaks.append(f"unannotated_roster_EMAIL:{eid}")
            elif "@" in canon:
                local = _fold(canon.split("@", 1)[0])
                if len(local) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(local)}(?![a-z0-9])", plain_folded):
                    leaks.append(f"unannotated_roster_EMAIL_local:{eid}")
        elif etype == "PERSON":
            for tok in re.findall(r"[a-z]{3,}", _fold(canon)):
                if tok not in stop and re.search(rf"(?<![a-z]){re.escape(tok)}(?![a-z])", plain_folded):
                    leaks.append(f"unannotated_roster_PERSON_tok:{eid}:{tok}")
                    break
        elif etype == "COMPANY":
            for cand in (canon, str(meta.get("trade_name", ""))):
                cf = _fold(cand).strip()
                if cf and len(cf) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(cf)}(?![a-z0-9])", plain_folded):
                    leaks.append(f"unannotated_roster_COMPANY:{eid}")
                    break

    # 3. Invented (non-roster) contact channels: emails and phone numbers anywhere in `plain`.
    for m in PV.EMAIL_RE.finditer(plain):
        leaks.append(f"unannotated_email:{m.group(0)}")

    for m in PV.PHONE_RE.finditer(plain):
        raw_phone = m.group(0).strip()
        if len(re.sub(r"\D", "", raw_phone)) >= 9:
            leaks.append(f"unannotated_phone:{raw_phone}")

    # 4. Invented sign-off / salutation / header names (e.g. "Saludos,\nLaura Méndez Ortiz", "Best regards, John Smith").
    for m in _SIGNOFF_NAME_RE.finditer(plain):
        cand = m.group(1).strip()
        if _is_generic_non_person_phrase(cand):
            continue
        words = [w for w in re.findall(r"[a-z]{2,}", _fold(cand)) if w not in {"de", "del", "la", "el", "los", "las"}]
        # Multi-word capitalized name after sign-off is always rejected; single word rejected if in name bank.
        if len(words) >= 2 or (len(words) == 1 and words[0] in _BANK_ALL_NAMES):
            leaks.append(f"invented_signoff_name:{cand}")

    for m in _SALUTATION_HEADER_NAME_RE.finditer(plain):
        cand = m.group(1).strip()
        if _is_generic_non_person_phrase(cand):
            continue
        words = [w for w in re.findall(r"[a-z]{2,}", _fold(cand)) if w not in {"de", "del", "la", "el", "los", "las"}]
        if len(words) >= 2 or (len(words) == 1 and words[0] in _BANK_ALL_NAMES):
            leaks.append(f"invented_salutation_name:{cand}")

    # 5. Invented full person names anywhere in `plain` matching ES/EN name banks.
    for m in _ANY_CAP_NAME_SPAN_RE.finditer(plain):
        cand = m.group(1).strip()
        if _is_generic_non_person_phrase(cand):
            continue
        words = [w for w in re.findall(r"[a-z]{3,}", _fold(cand)) if w not in {"del", "los", "las"}]
        if len(words) < 2:
            continue
        has_first = any(w in _BANK_FIRST_NAMES for w in words)
        has_surname = any(w in _BANK_SURNAMES for w in words)
        bank_hits = sum(1 for w in words if w in _BANK_ALL_NAMES)
        if (has_first and has_surname) or bank_hits >= 2:
            leaks.append(f"invented_person_name:{cand}")

    return leaks


def validate_and_wrap_response(
    raw_json_str: str,
    *,
    item_id: str,
    spec: dict[str, Any],
    provider: str,
    model: str,
    seed: int,
    split: str = "train",
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse LLM JSON output, deterministically compute spans, and run independent leak + reward checks."""
    try:
        obj = json.loads(raw_json_str)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc}"

    if not isinstance(obj, dict):
        return None, "json_root_not_object"

    entities = spec.get("entities", {})
    if isinstance(obj.get("tagged_text"), str) and obj["tagged_text"].strip():
        row, err = _build_from_tagged_text(
            obj["tagged_text"],
            entities,
            item_id=item_id,
            spec=spec,
            provider=provider,
            model=model,
            seed=seed,
            split=split,
        )
    elif isinstance(obj.get("source_text"), str) and isinstance(obj.get("mentions"), list):
        row, err = _build_by_relocating_mentions(
            obj["source_text"],
            obj["mentions"],
            entities,
            item_id=item_id,
            spec=spec,
            provider=provider,
            model=model,
            seed=seed,
            split=split,
        )
    else:
        return None, "missing_tagged_text_or_source_mentions"

    if err or row is None:
        return None, err

    # Independent anti-circular leak check against the grounded roster + structured ID scanner.
    roster_leaks = _independent_roster_leak_check(row["anonymized"], entities)
    if roster_leaks:
        return None, f"independent_roster_leak:{','.join(roster_leaks[:4])}"

    assistant_output = format_proxy_output(row["anonymized"], row["vault"])
    parsed = parse_proxy_output(assistant_output)
    if not parsed.is_valid:
        return None, f"invalid_proxy_output:{parsed.errors + parsed.schema_errors}"

    bd = score_proxy_output(row["source_text"], assistant_output, row["mentions"])
    if not bd.clean_proxy:
        return None, f"failed_clean_proxy:reward={bd.total_reward}:gates={bd.hard_gate_reasons}"

    row["messages"] = build_messages(
        row["source_text"], assistant_output, system_prompt=LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT
    )
    return row, None


def _synthesize_dry_run_response(spec: dict[str, Any]) -> str:
    """Produce a locally built `{"tagged_text": ...}` payload for `--dry-run` verification."""
    np = spec["non_pii_preserve"]
    if spec["pii_free"]:
        if spec["language"] == "en":
            tagged = (
                f"Review this operations note and confirm compliance codes (keep all numbers unchanged):\n\n"
                f"Invoice {np['invoice_number']} | SKU {np['sku']} | Batch {np['lookalike_20d_ref']}\n"
                f"Amount {np['amount']} | Card {np['masked_card']} | Ref: {np['law_ref']} ({np['public_body']})."
            )
        else:
            tagged = (
                f"Comprueba estas referencias contables sin alterar códigos ni importes:\n\n"
                f"Factura {np['invoice_number']} | Artículo {np['sku']} | Lote {np['lookalike_20d_ref']}\n"
                f"Importe {np['amount']} | Tarjeta {np['masked_card']} | Marco: {np['law_ref']} ({np['public_body']})."
            )
        return json.dumps({"tagged_text": tagged}, ensure_ascii=False)

    ents = spec["entities"]
    p1 = ents["person_1"]
    co1 = ents["company_1"]
    parts: list[str] = []
    if spec["language"] == "en":
        parts.append(f"Draft a brief {spec['domain']} reply confirming invoice {np['invoice_number']} ({np['amount']}):\n\n")
        parts.append(f"From: {{{{person_1|{p1['canonical']}}}}} at {{{{company_1|{co1['canonical']}}}}} ")
        parts.append(f"({{{{email_1|{ents['email_1']['canonical']}}}}}, {{{{phone_1|{ents['phone_1']['canonical']}}}}}, ")
        parts.append(f"SSN {{{{ssn_1|{ents['ssn_1']['canonical']}}}}}).\n")
        parts.append(f"Office: {{{{addr_1|{ents['addr_1']['canonical']}}}}}.\n")
        parts.append(f"References: {np['sku']} | Batch {np['lookalike_20d_ref']} | Card {np['masked_card']} | {np['public_body']}.\n")
        parts.append(f"Notes: As {{{{person_1|{p1['formal_ref']}}}}} confirmed for {{{{company_1|{co1['trade_name']}}}}}, ")
        parts.append(f"please remit to IBAN {{{{iban_1|{ents['iban_1']['canonical']}}}}}.")
        if "person_2" in ents:
            p2 = ents["person_2"]
            parts.append(f" Copy {{{{person_2|{p2['canonical']}}}}} ({{{{email_2|{ents['email_2']['canonical']}}}}}) and {{{{person_2|{p2['formal_ref']}}}}}.")
    else:
        parts.append(f"Revisa este mensaje ({spec['domain']}) y confirma el pago de {np['invoice_number']} por {np['amount']}:\n\n")
        parts.append(f"Remitente: {{{{person_1|{p1['canonical']}}}}} ({ents['id_1']['type']} {{{{id_1|{ents['id_1']['canonical']}}}}}) ")
        parts.append(f"de {{{{company_1|{co1['canonical']}}}}} (CIF {{{{cif_1|{ents['cif_1']['canonical']}}}}}, ")
        parts.append(f"{{{{email_1|{ents['email_1']['canonical']}}}}}, tel. {{{{phone_1|{ents['phone_1']['canonical']}}}}}).\n")
        parts.append(f"Dirección: {{{{addr_1|{ents['addr_1']['canonical']}}}}}.\n")
        parts.append(f"Referencias: {np['sku']} | Lote {np['lookalike_20d_ref']} | Tarjeta {np['masked_card']} | {np['law_ref']} ({np['public_body']}).\n")
        parts.append(f"Detalle: Como indicó {{{{person_1|{p1['formal_ref']}}}}}, {{{{company_1|{co1['trade_name']}}}}} ")
        parts.append(f"solicita ingreso en IBAN {{{{iban_1|{ents['iban_1']['canonical']}}}}}.")
        if "person_2" in ents:
            p2 = ents["person_2"]
            parts.append(f" Avisa a {{{{person_2|{p2['canonical']}}}}} ({{{{email_2|{ents['email_2']['canonical']}}}}}) o a {{{{person_2|{p2['formal_ref']}}}}}.")
    return json.dumps({"tagged_text": "".join(parts)}, ensure_ascii=False)


class LiveSpendGuard:
    """Thread-safe upfront + live USD and call-count circuit breaker."""

    def __init__(
        self,
        *,
        max_spend_usd: float,
        max_calls: int,
        input_usd_per_1m: float,
        output_usd_per_1m: float,
        max_tokens: int,
    ) -> None:
        self.max_spend_usd = float(max_spend_usd)
        self.max_calls = int(max_calls)
        self.input_usd_per_1m = float(input_usd_per_1m)
        self.output_usd_per_1m = float(output_usd_per_1m)
        self.max_tokens = int(max_tokens)
        self._lock = threading.Lock()
        self.calls_started = 0
        self.calls_completed = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.actual_spend_usd = 0.0
        self.reserved_usd = 0.0
        self.tripped_reason: str | None = None

    def _estimate_worst_case_call_usd(self, messages: list[dict[str, str]]) -> float:
        # Conservative char/2.5 input token upper bound + 128 framing tokens + full max_tokens output.
        chars = sum(len(str(m.get("content", ""))) for m in messages)
        est_in = int(chars / 2.5) + 128
        return (est_in * self.input_usd_per_1m + self.max_tokens * self.output_usd_per_1m) / 1_000_000.0

    def reserve(self, messages: list[dict[str, str]]) -> float | None:
        est = self._estimate_worst_case_call_usd(messages)
        with self._lock:
            if self.tripped_reason is not None:
                return None
            if self.max_calls > 0 and self.calls_started >= self.max_calls:
                self.tripped_reason = f"max_calls_reached:{self.max_calls}"
                return None
            if self.max_spend_usd > 0 and (self.actual_spend_usd + self.reserved_usd + est) > self.max_spend_usd:
                self.tripped_reason = (
                    f"max_spend_usd_reached:actual=${self.actual_spend_usd:.4f}"
                    f"+reserved=${self.reserved_usd:.4f}+next=${est:.4f}>${self.max_spend_usd:.4f}"
                )
                return None
            self.calls_started += 1
            self.reserved_usd += est
            return est

    def commit(self, reservation: float, prompt_tokens: int, completion_tokens: int) -> float:
        call_usd = (
            prompt_tokens * self.input_usd_per_1m + completion_tokens * self.output_usd_per_1m
        ) / 1_000_000.0
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - reservation)
            self.calls_completed += 1
            self.prompt_tokens += int(prompt_tokens)
            self.completion_tokens += int(completion_tokens)
            self.actual_spend_usd += call_usd
        return call_usd

    def release(self, reservation: float) -> None:
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - reservation)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_spend_usd": self.max_spend_usd,
                "max_calls": self.max_calls,
                "input_usd_per_1m": self.input_usd_per_1m,
                "output_usd_per_1m": self.output_usd_per_1m,
                "calls_started": self.calls_started,
                "calls_completed": self.calls_completed,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "actual_spend_usd": round(self.actual_spend_usd, 6),
                "tripped_reason": self.tripped_reason,
            }


def call_openai_compatible_with_usage(
    *,
    provider: ProviderConfig,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 4096,
    timeout: float = 90.0,
    json_mode: bool = True,
    max_retries: int = 3,
    backoff_base: float = 1.5,
    extra_body: dict[str, Any] | None = None,
) -> tuple[str, int, int]:
    """Call an OpenAI-compatible endpoint and return `(content, prompt_tokens, completion_tokens)`."""
    extra_headers: dict[str, str] = {}
    if provider.name == "openrouter":
        extra_headers["HTTP-Referer"] = "https://galerna.si"
        extra_headers["X-Title"] = "Galerna Privacy Proxy"

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            try:
                from openai import OpenAI

                client = OpenAI(
                    api_key=api_key,
                    base_url=provider.base_url,
                    default_headers=extra_headers or None,
                    timeout=timeout,
                )
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                if extra_body:
                    kwargs["extra_body"] = extra_body
                resp = client.chat.completions.create(**kwargs)
                usage = getattr(resp, "usage", None)
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)
                return (resp.choices[0].message.content or ""), pt, ct
            except ImportError:
                url = provider.base_url.rstrip("/") + "/chat/completions"
                body: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if json_mode:
                    body["response_format"] = {"type": "json_object"}
                if extra_body:
                    body.update(extra_body)
                payload = json.dumps(body).encode("utf-8")
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    **extra_headers,
                }
                req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens", 0) or 0)
                ct = int(usage.get("completion_tokens", 0) or 0)
                return data["choices"][0]["message"]["content"], pt, ct
        except Exception as exc:
            last_err = exc
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            retryable = status in (429, 500, 502, 503, 504) or isinstance(
                exc, (TimeoutError, ConnectionError, urllib.error.URLError)
            )
            if not retryable or attempt + 1 >= max_retries:
                raise
            if backoff_base > 0:
                time.sleep(backoff_base * (2 ** attempt))

    assert last_err is not None
    raise last_err


def call_openai_compatible(
    *,
    provider: ProviderConfig,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 4096,
    timeout: float = 90.0,
    json_mode: bool = True,
    max_retries: int = 3,
    backoff_base: float = 1.5,
    extra_body: dict[str, Any] | None = None,
    usage_out: dict[str, int] | None = None,
) -> str:
    """Call an OpenAI-compatible chat completions endpoint with retries and optional JSON mode.

    Pass ``json_mode=False`` for plain-text frontier replies (prevents OpenAI HTTP 400).
    """
    content, pt, ct = call_openai_compatible_with_usage(
        provider=provider,
        model=model,
        api_key=api_key,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        json_mode=json_mode,
        max_retries=max_retries,
        backoff_base=backoff_base,
        extra_body=extra_body,
    )
    if usage_out is not None:
        usage_out["prompt_tokens"] = pt
        usage_out["completion_tokens"] = ct
    return content


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate unstructured ES/EN synthetic privacy-proxy rows via OpenAI-compatible APIs."
    )
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="nebius", help="API provider (default: nebius)")
    parser.add_argument("--model", type=str, default=None, help="Override model ID")
    parser.add_argument("--n", type=int, default=10, help="Max items to attempt (default: 10)")
    parser.add_argument("--target-accepted", type=int, default=0, help="Stop early once this many rows are accepted (0 = run all --n)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--languages", type=str, default="es,en,mixed", help="Comma-separated languages")
    parser.add_argument("--domains", type=str, default=",".join(DOMAINS), help="Comma-separated domains")
    parser.add_argument("--pii-free-rate", type=float, default=0.11, help="Target fraction of PII-free negative items (default: 0.11)")
    parser.add_argument("--messy-ood", action="store_true", help="Use disjoint OOD fictional banks and messier business-doc style briefs")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max completion tokens (default: 4096)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7)")
    parser.add_argument("--reasoning-effort", type=str, default="", help="Optional reasoning_effort passed in extra_body (e.g. 'none')")
    parser.add_argument("--max-spend-usd", type=float, default=0.0, help="Hard live USD circuit breaker (0 = disabled)")
    parser.add_argument("--max-calls", type=int, default=0, help="Hard max live API calls (0 = unlimited up to --n)")
    parser.add_argument("--input-usd-per-1m", type=float, default=0.0, help="Input USD per 1M tokens for live spend guard")
    parser.add_argument("--output-usd-per-1m", type=float, default=0.0, help="Output USD per 1M tokens for live spend guard")
    parser.add_argument("--concurrency", type=int, default=1, help="Parallel worker threads for live calls (default: 1)")
    parser.add_argument("--output", type=Path, default=None, help="JSONL output path (appended incrementally per row)")
    parser.add_argument("--resume", action="store_true", help="Skip item IDs already written to --output")
    parser.add_argument("--eval-only", action="store_true", help="Mark rows as split='ood-unstructured-es-en' (required for openai/openrouter)")
    parser.add_argument("--dry-run", action="store_true", help="Zero network calls: validate full pipeline locally")
    parser.add_argument("--check-keys", action="store_true", help="Print API key export status (no secrets) and exit")
    args = parser.parse_args(argv)

    key_status = check_api_keys()
    if args.check_keys:
        print(json.dumps(key_status, indent=2))
        return 0

    prov = PROVIDERS[args.provider]
    split = "ood-unstructured-es-en" if args.eval_only else "train"
    if not prov.train_permitted and not args.eval_only and not args.dry_run:
        print(
            f"ERROR: Provider '{prov.name}' is not permitted for training rows (PLAN §4). "
            f"Use 'nebius' or 'mistral', or pass --eval-only.",
            file=sys.stderr,
        )
        return 2

    if not args.dry_run:
        api_key = os.environ.get(prov.env_var, "").strip()
        if not api_key:
            print(
                f"ERROR: {prov.env_var} is not set for provider '{prov.name}'. "
                f"Export {prov.env_var} or pass --dry-run.",
                file=sys.stderr,
            )
            return 2

    model = args.model or prov.default_model
    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    doms = [x.strip() for x in args.domains.split(",") if x.strip()]
    extra_body = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None

    existing_ids: set[str] = set()
    if args.resume and args.output is not None and args.output.is_file():
        with args.output.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        existing_ids.add(str(json.loads(line)["id"]))
                    except Exception:
                        pass

    out_fh = None
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out_fh = args.output.open("a" if args.resume else "w", encoding="utf-8")

    spend_guard = (
        LiveSpendGuard(
            max_spend_usd=args.max_spend_usd,
            max_calls=args.max_calls,
            input_usd_per_1m=args.input_usd_per_1m,
            output_usd_per_1m=args.output_usd_per_1m,
            max_tokens=args.max_tokens,
        )
        if (not args.dry_run and (args.max_spend_usd > 0 or args.max_calls > 0 or args.input_usd_per_1m > 0 or args.output_usd_per_1m > 0))
        else None
    )

    master_rng = random.Random(args.seed)
    tasks: list[tuple[int, int, str, dict[str, Any]]] = []
    skipped_count = 0
    for i in range(args.n):
        item_seed = master_rng.randrange(1, 2**31 - 1)
        rng = random.Random(item_seed)
        lang = langs[i % len(langs)]
        dom = doms[i % len(doms)]
        item_id = (
            f"unstructured-dryrun-{args.seed}-{i:05d}"
            if args.dry_run
            else f"unstructured-{prov.name}-{args.seed}-{i:05d}"
        )
        if item_id in existing_ids:
            skipped_count += 1
            continue
        spec = build_scenario_spec(
            rng, i, lang, dom, pii_free_rate=args.pii_free_rate, messy_ood=args.messy_ood
        )
        tasks.append((i, item_seed, item_id, spec))

    accepted_count = len(existing_ids) if (args.resume and args.target_accepted > 0) else 0
    new_accepted = 0
    rejected: list[dict[str, Any]] = []
    write_lock = threading.Lock()
    stop_event = threading.Event()

    def _run_one(item: tuple[int, int, str, dict[str, Any]]) -> None:
        nonlocal accepted_count, new_accepted
        i, item_seed, item_id, spec = item
        if stop_event.is_set():
            return
        with write_lock:
            if args.target_accepted > 0 and accepted_count >= args.target_accepted:
                stop_event.set()
                return

        reservation = 0.0
        if spend_guard is not None:
            res = spend_guard.reserve(spec["messages"])
            if res is None:
                stop_event.set()
                return
            reservation = res

        try:
            if args.dry_run:
                raw_resp = _synthesize_dry_run_response(spec)
            else:
                usage_box: dict[str, int] = {}
                call_kwargs: dict[str, Any] = {
                    "provider": prov,
                    "model": model,
                    "api_key": os.environ[prov.env_var].strip(),
                    "messages": spec["messages"],
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "json_mode": True,
                }
                if extra_body:
                    call_kwargs["extra_body"] = extra_body
                if spend_guard is not None:
                    call_kwargs["usage_out"] = usage_box
                raw_resp = call_openai_compatible(**call_kwargs)
                if spend_guard is not None:
                    spend_guard.commit(
                        reservation,
                        usage_box.get("prompt_tokens", 0),
                        usage_box.get("completion_tokens", 0),
                    )
        except Exception as exc:
            if spend_guard is not None:
                spend_guard.release(reservation)
            with write_lock:
                rejected.append({"idx": i, "id": item_id, "reason": f"api_error:{type(exc).__name__}:{exc}"})
            return

        row, err = validate_and_wrap_response(
            raw_resp,
            item_id=item_id,
            spec=spec,
            provider=prov.name,
            model=f"{model} (dry-run)" if args.dry_run else model,
            seed=item_seed,
            split=split,
        )
        with write_lock:
            if args.target_accepted > 0 and accepted_count >= args.target_accepted:
                stop_event.set()
                return
            if row is not None:
                accepted_count += 1
                new_accepted += 1
                if out_fh is not None:
                    out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fh.flush()
                if args.target_accepted > 0 and accepted_count >= args.target_accepted:
                    stop_event.set()
            else:
                rejected.append({"idx": i, "id": item_id, "reason": err})

    try:
        workers = max(1, int(args.concurrency))
        if workers == 1 or args.dry_run:
            for item in tasks:
                if stop_event.is_set():
                    break
                _run_one(item)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs: list[concurrent.futures.Future[None]] = []
                for item in tasks:
                    if stop_event.is_set():
                        break
                    futs.append(ex.submit(_run_one, item))
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
    finally:
        if out_fh is not None:
            out_fh.close()

    summary: dict[str, Any] = {
        "mode": "dry-run" if args.dry_run else "live",
        "provider": prov.name,
        "base_url": prov.base_url,
        "model": model,
        "split": split,
        "messy_ood": args.messy_ood,
        "env_var": prov.env_var,
        "api_key_exported": key_status[prov.name]["exported"],
        "requested": args.n,
        "target_accepted": args.target_accepted,
        "accepted": new_accepted,
        "total_accepted_incl_resume": accepted_count,
        "skipped_resume": skipped_count,
        "rejected": len(rejected),
        "rejected_sample": rejected[:5],
        "spend": spend_guard.summary() if spend_guard is not None else None,
        "all_partner_keys": key_status,
        "output": str(args.output) if args.output else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if (not rejected or (args.target_accepted > 0 and accepted_count >= args.target_accepted)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
