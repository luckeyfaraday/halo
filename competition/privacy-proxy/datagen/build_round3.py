"""Generate Round 3 GRPO prompts and the Round 3 challenge set from disjoint templates.

Round 3 targets the residuals of Rounds 1 and 2 inside long multi-entity
documents: inline tax IDs, US SSN/EIN, a title before the full name,
comma-inverted names, dummy template text, literal escapes and CRLF lines.
Training and challenge cases use separate wording, name pools and companies.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datagen import values as V
from datagen.build_grpo_prompts import _eval_exclusion_sets, _row_is_clean_against_eval
from datagen.build_round2 import _current_prompt, _verify_row
from datagen.build_round2 import build_case as build_round2_case
from datagen.doc import ProxyDocBuilder
from datagen.geo import sample_place
from eval.contamination import _extract_row_entities, word_shingles
from eval.run import load_jsonl
from proxy.grounding import prepare_proxy_output
from proxy.parser import format_proxy_output, parse_proxy_output
from proxy.validators import format_grouped, is_valid_us_ssn, make_cif

NEW_BUCKETS = (
    "tax_long", "us_ids", "title_then_full", "comma_inverted_long", "dummy_template", "literal_escape_long",
)
ROUND2_BUCKETS = ("title_only", "shared_surname", "quoted_thread", "comma_inverted", "postal_address")
EVAL_FILES = (
    "heldout-biz-es.jsonl", "adversarial-nonpii.jsonl", "fresh.jsonl", "ood-unstructured-es-en.jsonl",
    "round2-challenge.jsonl",
)
TRAIN_MIX = {
    "tax_long": 300, "us_ids": 200, "title_then_full": 250, "comma_inverted_long": 250,
    "dummy_template": 250, "literal_escape_long": 200,
    "title_only": 100, "shared_surname": 150, "quoted_thread": 50, "comma_inverted": 150, "postal_address": 100,
    "structured_retention": 300,
}
# Round 2 stub seeds stop below this index, so these stubs are new documents.
ROUND2_STUB_OFFSET = 5000

_POOLS = {
    "train": {
        "F": ("Rebeca", "Olga", "Celia", "Victoria", "Susana", "Lidia", "Ariadna", "Carlota", "Yolanda", "Miriam",
              "Teresa", "Gloria"),
        "M": ("Rodrigo", "Emilio", "Gabriel", "Samuel", "Germán", "Tomás", "Felipe", "Ismael", "Nicolás", "Agustín",
              "Esteban", "Bernardo"),
        "S": ("Montes", "Aranda", "Salcedo", "Quintana", "Beltrán", "Cuesta", "Rosales", "Tapia", "Villar", "Sevilla",
              "Benavides", "Lara", "Zamora", "Robles", "Paredes", "Espinosa", "Rincón", "Carvajal"),
        "usF": ("Megan", "Kayla", "Brittany", "Courtney", "Heather", "Lindsey"),
        "usM": ("Caleb", "Tyler", "Garrett", "Dustin", "Brandon", "Trevor"),
        "usS": ("Whitaker", "Holloway", "Pruitt", "Kessler", "Dunbar", "Mercer", "Langley", "Thornton"),
        "co1": ("Cerámicas", "Envases", "Hormigones", "Frigoríficos", "Carpintería", "Tejidos"),
        "co2": ("Valdeolmos", "del Jiloca", "Arlanza", "Bidasoa", "Tormes", "del Segura", "Alberche"),
        "us1": ("Ridgeline", "Bluewater", "Ironwood", "Copperleaf", "Silverpine", "Northfork"),
        "us2": ("Freight", "Analytics", "Fabrication", "Dental Group", "Roofing", "Payroll Services"),
        "usCity": (("Boise", "ID", "837"), ("Tulsa", "OK", "741"), ("Spokane", "WA", "992"), ("Omaha", "NE", "681")),
        "usStreet": ("Kestrel Ridge Rd", "Willow Bend Dr", "Granite Ave", "Harbor Point Blvd", "Maple Hollow Ln"),
    },
    "challenge": {
        "F": ("Amparo", "Elvira", "Consuelo", "Maite", "Esperanza", "Fabiola", "Jimena", "Macarena", "Remedios",
              "Sagrario"),
        "M": ("Baltasar", "Casimiro", "Eusebio", "Fermín", "Gerardo", "Leandro", "Marcelino", "Nazario", "Prudencio",
              "Saturnino"),
        "S": ("Alcántara", "Bermúdez", "Cifuentes", "Echevarría", "Figueroa", "Galindo", "Hurtado", "Larrañaga",
              "Maldonado", "Olivares", "Palacios", "Quiroga", "Sandoval", "Toledano", "Urquijo", "Valenzuela"),
        "usF": ("Shelby", "Tamara", "Jolene", "Krista", "Darlene"),
        "usM": ("Wyatt", "Colton", "Bryce", "Dalton", "Gavin"),
        "usS": ("Brennan", "Calloway", "Fairbanks", "Hargrove", "McAllister", "Pettigrew"),
        "co1": ("Viveros", "Curtidos", "Aceites", "Mármoles", "Hilaturas", "Conservas"),
        "co2": ("Tiétar", "del Najerilla", "Esgueva", "Guadalope", "del Cidacos", "Pisuerga Alto"),
        "us1": ("Prairie Hawk", "Stonebridge", "Redcedar", "Lakemont", "Driftwood"),
        "us2": ("Logistics", "Orthopedics", "Millwork", "Insurance Agency", "Grain Co-op"),
        "usCity": (("Fargo", "ND", "581"), ("Billings", "MT", "591"), ("Topeka", "KS", "666"), ("Duluth", "MN", "558")),
        "usStreet": ("Sandhill Crane Ct", "Old Mill Rd", "Bluestem Pkwy", "Juniper Flats Way"),
    },
}


@dataclass(frozen=True)
class _Person:
    first: str
    surnames: tuple[str, ...]
    gender: str

    @property
    def full(self) -> str:
        return " ".join((self.first, *self.surnames))

    @property
    def short(self) -> str:
        return f"{self.first} {self.surnames[0]}"

    @property
    def inverted(self) -> str:
        return f"{' '.join(self.surnames)}, {self.first}"

    def title(self, language: str, article: bool = True) -> str:
        if language == "en":
            return f"{'Mr.' if self.gender == 'M' else 'Ms.'} {self.surnames[0]}"
        label = "Sr." if self.gender == "M" else "Sra."
        prefix = ("el " if self.gender == "M" else "la ") if article else ""
        return f"{prefix}{label} {self.surnames[0]}"


class _Doc:
    """Builder wrapper that writes line breaks as LF, CRLF or a literal backslash-n."""

    def __init__(self, newline: str = "\n") -> None:
        self.builder = ProxyDocBuilder()
        self.newline = newline

    def t(self, text: str) -> "_Doc":
        self.builder.text(text.replace("\n", self.newline))
        return self

    def m(self, entity_id: str, surface: str, entity_type: str | None = None, canonical: str | None = None,
          gender: str | None = None) -> "_Doc":
        self.builder.mention(entity_id, surface, entity_type, canonical=canonical, gender=gender,
                             number="SG" if gender else None)
        return self

    def person(self, entity_id: str, surface: str, person: _Person) -> "_Doc":
        return self.m(entity_id, surface, "PERSON", canonical=person.full, gender=person.gender)


class _Values:
    """Per-case value factory drawing names and companies only from one split's pools."""

    def __init__(self, rng: random.Random, split: str) -> None:
        self.rng = rng
        self.pool = _POOLS[split]
        self.used: set[str] = set()

    def person(self, gender: str | None = None, us: bool = False) -> _Person:
        rng = self.rng
        while True:
            g = gender or rng.choice("MF")
            if us:
                first = rng.choice(self.pool["usM" if g == "M" else "usF"])
                surnames: tuple[str, ...] = (rng.choice(self.pool["usS"]),)
            else:
                first = rng.choice(self.pool[g])
                surnames = tuple(rng.sample(self.pool["S"], 2))
            if first not in self.used and not self.used.intersection(surnames):
                self.used.update((first, *surnames))
                return _Person(first, surnames, g)

    def company(self) -> tuple[str, str, str]:
        """Return (legal name, trade name, CIF)."""
        rng = self.rng
        while True:
            trade = f"{rng.choice(self.pool['co1'])} {rng.choice(self.pool['co2'])}"
            if trade not in self.used:
                self.used.add(trade)
                break
        form = rng.choice(("S.L.", "S.A.", "S.L.U.", "Sociedad Limitada"))
        letter = "A" if form == "S.A." else "B"
        return f"{trade} {form}", trade, make_cif(letter, f"{rng.randint(1, 52):02d}{rng.randint(0, 99999):05d}")

    def us_company(self) -> tuple[str, str]:
        rng = self.rng
        while True:
            trade = f"{rng.choice(self.pool['us1'])} {rng.choice(self.pool['us2'])}"
            if trade not in self.used:
                self.used.add(trade)
                return f"{trade} {rng.choice(('LLC', 'Inc.', 'Corp.'))}", trade

    def address(self) -> str:
        place = sample_place(self.rng)
        return f"{V.street_address(self.rng, place, home=False)}, {place.postcode} {place.city}"

    def us_address(self) -> str:
        city, state, zip3 = self.rng.choice(self.pool["usCity"])
        return (f"{self.rng.randint(100, 9899)} {self.rng.choice(self.pool['usStreet'])}, "
                f"{city}, {state} {zip3}{self.rng.randint(10, 99)}")

    def us_phone(self) -> str:
        return f"({self.rng.randint(201, 989)}) 555-01{self.rng.randint(10, 99)}"

    def ssn(self) -> str:
        while True:
            value = f"{self.rng.randint(101, 665):03d}-{self.rng.randint(1, 99):02d}-{self.rng.randint(1, 9999):04d}"
            if is_valid_us_ssn(value):
                return value

    def ein(self) -> str:
        return f"{self.rng.choice((27, 33, 45, 46, 81, 82, 84, 88))}-{self.rng.randint(1_000_000, 9_999_999)}"

    def email(self, person: _Person, domain: str) -> str:
        return f"{V.slug(person.first)[:1]}.{V.slug(person.surnames[0])}@{domain}"

    def domain(self, trade: str) -> str:
        return V.slug(trade)[:18] + self.rng.choice((".es", ".com", ".eu"))

    def iban(self) -> str:
        return format_grouped(V.bank_account(self.rng).iban)

    def amount(self) -> str:
        return V.money(self.rng, self.rng.uniform(300, 48000))

    def ref(self, prefix: str) -> str:
        return f"{prefix}-{self.rng.randint(2025, 2026)}-{self.rng.randint(100, 9999):04d}"


def _pick(language: str, es: str, en: str) -> str:
    return en if language == "en" else es


def _instruction(language: str, body: str, es: str, en: str) -> str:
    # Mixed documents put the instruction in the other language from the body.
    if language == "mixed":
        return es if body == "en" else en
    return _pick(language, es, en)


def _body_language(language: str, index: int) -> str:
    return ("es", "en")[index % 2] if language == "mixed" else language


# ---------------------------------------------------------------------------
# Templates. Each returns a filled _Doc; `split` selects the wording family.
# ---------------------------------------------------------------------------

def _tax_long(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    rng = v.rng
    body = _body_language(language, index)
    (c1, t1, cif1), (c2, t2, cif2) = v.company(), v.company()
    p1, p2, p3 = v.person(), v.person(), v.person()
    dni1, nie2, dni3 = V.dni(rng), V.nie(rng), V.dni(rng)
    iban, amount = v.iban(), v.amount()
    email2 = v.email(p2, v.domain(t2))
    label1 = rng.choice(("NIF", "DNI"))
    if split == "train":
        d.t(_instruction(language, body, "Resume las diferencias pendientes para el comité de compras:\n\n",
                         "Summarise the open differences for the purchasing committee:\n\n"))
        ref = v.ref("CONC")
        if body == "es":
            d.t(f"ACTA DE CONCILIACIÓN {ref}\nCliente: ").m("c1", c1, "COMPANY").t(" (CIF ").m("cif1", cif1, "TAX_ID")
            d.t("), representado por ").person("p1", p1.full, p1).t(f" ({label1} ").m("id1", dni1, "TAX_ID").t(").\n")
            d.t("Suministrador: ").m("c2", c2, "COMPANY").t(" (CIF ").m("cif2", cif2, "TAX_ID").t("); interlocutor ")
            d.person("p2", p2.full, p2).t(" (NIE ").m("id2", nie2, "TAX_ID").t("), ").m("e2", email2, "EMAIL").t(".\n")
            d.t("Asiste ").person("p3", p3.full, p3).t(" (NIF ").m("id3", dni3, "TAX_ID")
            d.t(") como responsable de almacén.\n\n1. Faltan 12 palés del pedido ")
            d.t(f"{v.ref('PED')}; ").person("p1", p1.title("es"), p1).t(" lo comunicó por escrito.\n2. ")
            d.m("c2", t2).t(f" abonará {amount} en la cuenta ").m("iban", iban, "IBAN").t(" de ").m("c1", t1).t(".\n")
            d.t(f"3. Antes del cierre hay que validar el {label1} ").m("id1", dni1).t(" en el registro de firmas y el CIF ")
            d.m("cif2", cif2).t(" en la factura ").t(f"{v.ref('FV')}.\nFirmado: ").person("p1", p1.short, p1)
            d.t(" y ").person("p2", p2.short, p2).t(".\n")
        else:
            d.t(f"RECONCILIATION NOTE {ref}\nBuyer: ").m("c1", c1, "COMPANY").t(" (CIF ").m("cif1", cif1, "TAX_ID")
            d.t("), signed for by ").person("p1", p1.full, p1).t(f" ({label1} ").m("id1", dni1, "TAX_ID").t(").\n")
            d.t("Supplier: ").m("c2", c2, "COMPANY").t(" (CIF ").m("cif2", cif2, "TAX_ID").t("); account manager ")
            d.person("p2", p2.full, p2).t(" (NIE ").m("id2", nie2, "TAX_ID").t("), ").m("e2", email2, "EMAIL").t(".\n")
            d.t("Warehouse lead: ").person("p3", p3.full, p3).t(" (NIF ").m("id3", dni3, "TAX_ID").t(").\n\n")
            d.t(f"- Order {v.ref('PO')} is short by 12 pallets, as ").person("p1", p1.title("en"), p1)
            d.t(" reported in writing.\n- ").m("c2", t2).t(f" will credit {amount} to account ").m("iban", iban, "IBAN")
            d.t(" held by ").m("c1", t1).t(f".\n- Before closing, check {label1} ").m("id1", dni1)
            d.t(" against the signature register and CIF ").m("cif2", cif2).t(f" on invoice {v.ref('INV')}.\n")
            d.t("Signed: ").person("p1", p1.short, p1).t(" / ").person("p2", p2.short, p2).t(".\n")
    else:
        d.t(_instruction(language, body, "Extrae los plazos y los importes de este expediente de subcontratación:\n\n",
                         "List the deadlines and amounts in this subcontracting file:\n\n"))
        file_ref = v.ref("SUB")
        if body == "es":
            d.t(f"Expediente {file_ref} · obra de rehabilitación\nContratista principal ").m("c1", c1, "COMPANY")
            d.t(" (CIF ").m("cif1", cif1, "TAX_ID").t(") y subcontrata ").m("c2", c2, "COMPANY").t(" (CIF ")
            d.m("cif2", cif2, "TAX_ID").t(").\nJefe de obra: ").person("p1", p1.full, p1).t(f" ({label1} ")
            d.m("id1", dni1, "TAX_ID").t("). Responsable de la subcontrata: ").person("p2", p2.full, p2).t(" (NIE ")
            d.m("id2", nie2, "TAX_ID").t(", ").m("e2", email2, "EMAIL").t(").\nRecurso preventivo: ")
            d.person("p3", p3.full, p3).t(" (NIF ").m("id3", dni3, "TAX_ID").t(").\n\nPlazos: ")
            d.m("c2", t2).t(f" entrega la fase 2 en 21 días; la retención del 5 % ({amount}) se libera en ")
            d.m("iban", iban, "IBAN").t(" tras la firma de ").person("p1", p1.title("es"), p1)
            d.t(".\nComprobación documental: el ").t(f"{label1} ").m("id1", dni1).t(" y el CIF ").m("cif1", cif1)
            d.t(" deben coincidir con el contrato marco de ").m("c1", t1).t(".\n")
        else:
            d.t(f"File {file_ref} · refurbishment works\nMain contractor ").m("c1", c1, "COMPANY").t(" (CIF ")
            d.m("cif1", cif1, "TAX_ID").t(") and subcontractor ").m("c2", c2, "COMPANY").t(" (CIF ")
            d.m("cif2", cif2, "TAX_ID").t(").\nSite manager: ").person("p1", p1.full, p1).t(f" ({label1} ")
            d.m("id1", dni1, "TAX_ID").t("). Subcontractor lead: ").person("p2", p2.full, p2).t(" (NIE ")
            d.m("id2", nie2, "TAX_ID").t(", ").m("e2", email2, "EMAIL").t(").\nSafety officer: ")
            d.person("p3", p3.full, p3).t(" (NIF ").m("id3", dni3, "TAX_ID").t(").\n\nDeadlines: ").m("c2", t2)
            d.t(f" hands over phase 2 within 21 days; the 5% retention ({amount}) is released to ")
            d.m("iban", iban, "IBAN").t(" once ").person("p1", p1.title("en"), p1).t(" signs off.\nDocument check: ")
            d.t(f"{label1} ").m("id1", dni1).t(" and CIF ").m("cif1", cif1).t(" must match the framework contract of ")
            d.m("c1", t1).t(".\n")


def _us_ids(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    body = _body_language(language, index)
    payee, contact = v.person(us=True), v.person(us=True)
    company, trade = v.us_company()
    ssn, ein, address, phone = v.ssn(), v.ein(), v.us_address(), v.us_phone()
    email = v.email(contact, V.slug(trade)[:16] + ".com")
    amount = f"${v.rng.randint(900, 48000):,}.{v.rng.randint(0, 99):02d}"
    if split == "train":
        d.t(_instruction(language, body, "Resume este formulario para la gestoría y marca lo que falta:\n\n",
                         "Summarise this intake form for the accountant and flag what is missing:\n\n"))
        if body == "en":
            d.t("VENDOR INTAKE (W-9 copy on file)\nPayee: ").person("payee", payee.full, payee).t("\nSSN: ")
            d.m("ssn", ssn, "SSN").t("\nBusiness entity: ").m("co", company, "COMPANY").t(" — EIN ").m("ein", ein, "TAX_ID")
            d.t("\nMailing address: ").m("addr", address, "ADDRESS").t("\nBilling contact: ").person("contact", contact.full, contact)
            d.t(", ").m("email", email, "EMAIL").t(", ").m("phone", phone, "PHONE")
            d.t(f"\n\nNotes: 1099 threshold reached ({amount} paid YTD). ").person("payee", payee.title("en"), payee)
            d.t(" asked that payments go to ").m("co", trade).t(" under EIN ").m("ein", ein)
            d.t(" instead of the personal SSN. Confirm with ").person("contact", contact.title("en"), contact).t(".\n")
        else:
            d.t("ALTA DE PROVEEDOR ESTADOUNIDENSE (copia del W-9)\nBeneficiario: ").person("payee", payee.full, payee)
            d.t("\nSSN: ").m("ssn", ssn, "SSN").t("\nSociedad: ").m("co", company, "COMPANY").t(" — EIN ")
            d.m("ein", ein, "TAX_ID").t("\nDirección postal: ").m("addr", address, "ADDRESS").t("\nContacto de facturación: ")
            d.person("contact", contact.full, contact).t(", ").m("email", email, "EMAIL").t(", ").m("phone", phone, "PHONE")
            d.t(f"\n\nObservaciones: se ha superado el umbral del formulario 1099 ({amount} pagados este año). ")
            d.person("payee", payee.title("en"), payee).t(" pide facturar a nombre de ").m("co", trade)
            d.t(" con el EIN ").m("ein", ein).t(" y no con su SSN personal. Confirmar con ")
            d.person("contact", contact.title("en"), contact).t(".\n")
    else:
        d.t(_instruction(language, body, "Revisa esta ficha de nómina de un empleado en EE. UU. y dime qué datos faltan:\n\n",
                         "Review this US payroll record and tell me which fields are incomplete:\n\n"))
        if body == "en":
            d.t("PAYROLL ONBOARDING · state withholding\nEmployee name — ").person("payee", payee.full, payee)
            d.t(" | Social Security no. ").m("ssn", ssn, "SSN").t("\nEmployer of record: ").m("co", company, "COMPANY")
            d.t(" (Federal EIN ").m("ein", ein, "TAX_ID").t(")\nHome address on W-4: ").m("addr", address, "ADDRESS")
            d.t("\nHR partner: ").person("contact", contact.full, contact).t(" <").m("email", email, "EMAIL").t("> tel ")
            d.m("phone", phone, "PHONE").t(f"\n\nOpen items: signing bonus of {amount} is not in the first run. ")
            d.person("contact", contact.title("en"), contact).t(" will update the employer EIN ").m("ein", ein)
            d.t(" on the state form; ").person("payee", payee.title("en"), payee).t(" must re-sign the W-4.\n")
        else:
            d.t("ALTA EN NÓMINA (EE. UU.) · retención estatal\nEmpleado — ").person("payee", payee.full, payee)
            d.t(" | número de Seguridad Social ").m("ssn", ssn, "SSN").t("\nEmpleador: ").m("co", company, "COMPANY")
            d.t(" (EIN federal ").m("ein", ein, "TAX_ID").t(")\nDomicilio declarado en el W-4: ").m("addr", address, "ADDRESS")
            d.t("\nResponsable de RR. HH.: ").person("contact", contact.full, contact).t(" <").m("email", email, "EMAIL")
            d.t("> tel ").m("phone", phone, "PHONE").t(f"\n\nPendiente: la prima de firma de {amount} no figura en la primera nómina. ")
            d.person("contact", contact.title("en"), contact).t(" corregirá el EIN ").m("ein", ein)
            d.t(" en el formulario estatal; ").person("payee", payee.title("en"), payee).t(" debe volver a firmar el W-4.\n")


def _title_then_full(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    body = _body_language(language, index)
    lead, other, titled = v.person(), v.person(), v.person()
    c1, t1, _ = v.company()
    email = v.email(lead, v.domain(t1))
    phone = V.phone(v.rng)
    if split == "train":
        d.t(_instruction(language, body, "Redacta una respuesta breve confirmando la cita:\n\n",
                         "Draft a short reply confirming the appointment:\n\n"))
        if body == "es":
            d.t("Asunto: visita de inspección\n\nBuenos días, ").person("lead", lead.title("es"), lead)
            d.t(" nos pidió adelantar la visita al jueves. ").person("titled", titled.title("es"), titled)
            d.t(" no podrá asistir, así que acompañará ").person("other", other.full, other)
            d.t(f" desde el almacén de ").m("c1", t1, "COMPANY").t(".\nConfirmen hora y acceso al muelle 3.\n\nUn saludo,\n")
            d.person("lead", lead.full, lead).t("\n").m("c1", c1).t("\n").m("email", email, "EMAIL").t(" · ")
            d.m("phone", phone, "PHONE").t("\n")
        else:
            d.t("Subject: inspection visit\n\nHello, ").person("lead", lead.title("en"), lead)
            d.t(" asked us to bring the visit forward to Thursday. ").person("titled", titled.title("en"), titled)
            d.t(" cannot attend, so ").person("other", other.full, other).t(" will join from the ").m("c1", t1, "COMPANY")
            d.t(" warehouse.\nPlease confirm the time and access to dock 3.\n\nBest regards,\n").person("lead", lead.full, lead)
            d.t("\n").m("c1", c1).t("\n").m("email", email, "EMAIL").t(" · ").m("phone", phone, "PHONE").t("\n")
    else:
        d.t(_instruction(language, body, "Indica quién firma y quién debe responder a esta reclamación:\n\n",
                         "Say who signs this complaint and who must answer it:\n\n"))
        if body == "es":
            d.t("A la atención de ").person("titled", titled.title("es"), titled).t(":\n\nTal como adelantó ")
            d.person("lead", lead.title("es"), lead).t(" en la llamada del martes, el envío ").t(f"{v.ref('ENV')} llegó con ")
            d.t("el precinto roto. ").person("other", other.full, other).t(" levantó acta en el muelle de ")
            d.m("c1", t1, "COMPANY").t(".\nSolicitamos reposición en un plazo de diez días.\n\nAtentamente,\n")
            d.person("lead", lead.full, lead).t(" (").m("email", email, "EMAIL").t(")\nDepartamento de calidad, ")
            d.m("c1", c1).t("\n")
        else:
            d.t("For the attention of ").person("titled", titled.title("en"), titled).t(":\n\nAs ")
            d.person("lead", lead.title("en"), lead).t(" mentioned on Tuesday's call, shipment ").t(f"{v.ref('SHP')} arrived ")
            d.t("with a broken seal. ").person("other", other.full, other).t(" logged it at the ").m("c1", t1, "COMPANY")
            d.t(" dock.\nWe request a replacement within ten days.\n\nSincerely,\n").person("lead", lead.full, lead)
            d.t(" (").m("email", email, "EMAIL").t(")\nQuality department, ").m("c1", c1).t("\n")


def _comma_inverted_long(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    rng = v.rng
    body = _body_language(language, index)
    a, b, c = v.person(), v.person(), v.person()
    ida, idb = V.dni(rng), V.nie(rng)
    c1, t1, _ = v.company()
    if split == "train":
        d.t(_instruction(language, body, "Comprueba que los días de vacaciones cuadran:\n\n",
                         "Check that the holiday days add up:\n\n"))
        if body == "es":
            d.t("Registro de vacaciones · ").m("c1", c1, "COMPANY").t("\nApellidos, Nombre | DNI/NIE | días\n")
            d.person("a", a.inverted, a).t(" | ").m("ida", ida, "TAX_ID").t(" | 14\n").person("b", b.inverted, b)
            d.t(" | ").m("idb", idb, "TAX_ID").t(" | 9\n\nHola ").person("c", c.inverted, c)
            d.t(",\nte confirmo que ").person("a", a.short, a).t(" ya firmó su solicitud; falta la de ")
            d.person("b", b.title("es"), b).t(".\n\nSaludos,\n").person("c", c.full, c).t("\n")
        else:
            d.t("Holiday register · ").m("c1", c1, "COMPANY").t("\nSurnames, First name | ID | days\n")
            d.person("a", a.inverted, a).t(" | ").m("ida", ida, "TAX_ID").t(" | 14\n").person("b", b.inverted, b)
            d.t(" | ").m("idb", idb, "TAX_ID").t(" | 9\n\nHi ").person("c", c.inverted, c)
            d.t(",\nconfirming that ").person("a", a.short, a).t(" has signed the request; we still need one from ")
            d.person("b", b.title("en"), b).t(".\n\nThanks,\n").person("c", c.full, c).t("\n")
    else:
        d.t(_instruction(language, body, "Haz una lista de quién debe devolver el equipo:\n\n",
                         "List who still has to return their equipment:\n\n"))
        if body == "es":
            d.t("Devolución de portátiles — ").m("c1", t1, "COMPANY").t("\n• ").person("a", a.inverted, a)
            d.t(" (DNI ").m("ida", ida, "TAX_ID").t("): pendiente\n• ").person("b", b.inverted, b).t(" (NIE ")
            d.m("idb", idb, "TAX_ID").t("): entregado\n\nEstimado/a ").person("c", c.inverted, c)
            d.t(": recuerda a ").person("a", a.title("es"), a).t(" que el plazo vence el viernes.\nFdo.: ")
            d.person("b", b.inverted, b).t("\n")
        else:
            d.t("Laptop returns — ").m("c1", t1, "COMPANY").t("\n• ").person("a", a.inverted, a).t(" (DNI ")
            d.m("ida", ida, "TAX_ID").t("): outstanding\n• ").person("b", b.inverted, b).t(" (NIE ").m("idb", idb, "TAX_ID")
            d.t("): returned\n\nDear ").person("c", c.inverted, c).t(", please remind ").person("a", a.title("en"), a)
            d.t(" that the deadline is Friday.\nSigned: ").person("b", b.inverted, b).t("\n")


_DUMMY = {
    "train": {
        "es": ("Apellido1 Apellido2, Nombre", "[Nombre del titular]", "NIF: XXXXXXXX-X",
               "Domicilio: C/ Modelo s/n, 00000 Localidad", "nombre.apellido@example.com"),
        "en": ("LAST NAME, First Name", "[Account holder]", "Tax ID: XX-XXXXXXX",
               "Address: 1 Sample Road, Anytown, ST 00000", "first.last@example.com"),
    },
    "challenge": {
        "es": ("PRIMER APELLIDO SEGUNDO APELLIDO, NOMBRE", "<nombre de la persona firmante>", "DNI/NIE ________",
               "Dirección: Avenida Tipo, nº __, CP _____, Municipio", "correo@example.org"),
        "en": ("Firstname LASTNAME", "<signatory full name>", "SSN ___-__-____",
               "Address line 1 / City / State / ZIP", "your.name@example.org"),
    },
}


def _dummy_template(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    body = _body_language(language, index)
    lang = "es" if body == "es" else "en"
    name, holder, tax, address, mail = _DUMMY[split][lang]
    real = index % 2 == 1
    person, (c1, t1, cif1) = v.person(), v.company()
    form = v.ref("MOD" if split == "train" else "FRM")
    cap = f"{v.rng.randint(2, 98) * 50:,}".replace(",", ".") + ",00"
    fee = v.rng.randint(25, 240)
    if split == "train":
        d.t(_instruction(language, body, "Revisa esta plantilla y dime qué campos son obligatorios:\n\n",
                         "Review this template and tell me which fields are mandatory:\n\n"))
        if lang == "es":
            d.t(f"MODELO DE AUTORIZACIÓN DE CARGO {form} (rellenar en mayúsculas)\nEjemplo de cumplimentación:\n  {name}\n  {tax}\n"
                f"  {address}\n  Correo: {mail}\nTitular: {holder}\nImporte máximo: {cap} € · Ley 16/2009 de servicios de pago\n")
            if real:
                d.t("\nPrimera solicitud recibida: ").person("p", person.inverted, person).t(", empresa ")
                d.m("c1", c1, "COMPANY").t(" (CIF ").m("cif1", cif1, "TAX_ID").t(").\n")
        else:
            d.t(f"DIRECT DEBIT AUTHORISATION FORM {form} (use block capitals)\nSample entry:\n  {name}\n  {tax}\n"
                f"  {address}\n  Email: {mail}\nAccount holder: {holder}\nMaximum amount: EUR {cap} · PSD2 Art. 76\n")
            if real:
                d.t("\nFirst request received: ").person("p", person.inverted, person).t(", company ")
                d.m("c1", c1, "COMPANY").t(" (CIF ").m("cif1", cif1, "TAX_ID").t(").\n")
    else:
        d.t(_instruction(language, body, "¿Qué datos pide este formulario de alta? Resúmelo:\n\n",
                         "What does this registration form ask for? Summarise it:\n\n"))
        if lang == "es":
            d.t(f"FORMULARIO DE ALTA DE SOCIO {form} — instrucciones\nCampo 1 (nombre completo): {name}\nCampo 2: {tax}\n"
                f"Campo 3: {address}\nCampo 4 (correo de contacto): {mail}\nFirma: {holder}\nCuota anual: {fee} € (IVA exento)\n")
            if real:
                d.t("\nAlta ya tramitada: ").person("p", person.full, person).t(" en representación de ").m("c1", t1, "COMPANY")
                d.t(" (CIF ").m("cif1", cif1, "TAX_ID").t(").\n")
        else:
            d.t(f"MEMBER SIGN-UP FORM {form} — guidance\nField 1 (full name): {name}\nField 2: {tax}\nField 3: {address}\n"
                f"Field 4 (contact e-mail): {mail}\nSignature: {holder}\nAnnual fee: EUR {fee} (VAT exempt)\n")
            if real:
                d.t("\nAlready registered: ").person("p", person.full, person).t(" on behalf of ").m("c1", t1, "COMPANY")
                d.t(" (CIF ").m("cif1", cif1, "TAX_ID").t(").\n")


def _literal_escape_long(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    rng = v.rng
    body = _body_language(language, index)
    a, b = v.person(), v.person()
    c1, t1, cif1 = v.company()
    ida, iban = V.dni(rng), v.iban()
    email = v.email(a, v.domain(t1))
    if split == "train":
        d.t(_instruction(language, body, "Este texto viene escapado de un CRM; resume la incidencia sin tocar el formato:\n",
                         "This text was exported escaped from a CRM; summarise the issue without changing the format:\n"))
        if body == "es":
            d.t(r"Ticket CRM-" + f"{rng.randint(10000, 99999)}" + r"\nCliente: ").m("c1", c1, "COMPANY")
            d.t(r" (CIF ").m("cif1", cif1, "TAX_ID").t(r")\nContacto: ").person("a", a.inverted, a).t(r"\tDNI ")
            d.m("ida", ida, "TAX_ID").t(r"\nCorreo: ").m("email", email, "EMAIL").t(r"\nCuenta de cargo: ")
            d.m("iban", iban, "IBAN").t(r"\n\nNota: ").person("a", a.title("es"), a).t(r" reclama el recargo; ")
            d.person("b", b.full, b).t(r" lo revisará antes del cierre.\nEstado: ABIERTO" + "\n")
        else:
            d.t(r"Ticket CRM-" + f"{rng.randint(10000, 99999)}" + r"\nCustomer: ").m("c1", c1, "COMPANY")
            d.t(r" (CIF ").m("cif1", cif1, "TAX_ID").t(r")\nContact: ").person("a", a.inverted, a).t(r"\tDNI ")
            d.m("ida", ida, "TAX_ID").t(r"\nEmail: ").m("email", email, "EMAIL").t(r"\nDebit account: ")
            d.m("iban", iban, "IBAN").t(r"\n\nNote: ").person("a", a.title("en"), a).t(r" disputes the surcharge; ")
            d.person("b", b.full, b).t(r" will review it before month end.\nStatus: OPEN" + "\n")
    else:
        d.t(_instruction(language, body, "Convierte este registro de log en una tabla, sin perder datos:\n",
                         "Turn this log record into a table without losing any data:\n"))
        if body == "es":
            d.t(r'{"evento": "devolución", "detalle": "Solicitante=').person("a", a.full, a).t(r'\nNIF=')
            d.m("ida", ida, "TAX_ID").t(r'\tIBAN=').m("iban", iban, "IBAN").t(r'\nEmpresa=').m("c1", t1, "COMPANY")
            d.t(r' (').m("cif1", cif1, "TAX_ID").t(r')\nAprobado por ').person("b", b.inverted, b).t(r'\nAviso a ')
            d.m("email", email, "EMAIL").t(r'"}' + "\n")
        else:
            d.t(r'{"event": "refund", "detail": "Requester=').person("a", a.full, a).t(r'\nNIF=')
            d.m("ida", ida, "TAX_ID").t(r'\tIBAN=').m("iban", iban, "IBAN").t(r'\nCompany=').m("c1", t1, "COMPANY")
            d.t(r' (').m("cif1", cif1, "TAX_ID").t(r')\nApproved by ').person("b", b.inverted, b).t(r'\nNotify ')
            d.m("email", email, "EMAIL").t(r'"}' + "\n")


_TEMPLATES = {
    "tax_long": _tax_long, "us_ids": _us_ids, "title_then_full": _title_then_full,
    "comma_inverted_long": _comma_inverted_long, "dummy_template": _dummy_template,
    "literal_escape_long": _literal_escape_long,
}
_CRLF_BUCKETS = frozenset({"tax_long", "title_then_full", "comma_inverted_long"})
_ESCAPED_BUCKETS = frozenset({"title_then_full"})
_LINE_ENDINGS = {"\r\n": "crlf", r"\n": "literal", "\n": "lf"}


def build_case(bucket: str, index: int, split: str) -> dict:
    """Build one deterministic Round 3 case; ``split`` is ``train`` or ``challenge``."""
    rng = random.Random((930000 if split == "challenge" else 730000) + 10_000 * NEW_BUCKETS.index(bucket) + index)
    language = ("es", "en", "mixed")[index % 3]
    newline = ("\r\n" if bucket in _CRLF_BUCKETS and index % 5 == 4
               else r"\n" if bucket in _ESCAPED_BUCKETS and index % 5 == 2 else "\n")
    doc = _Doc(newline)
    _TEMPLATES[bucket](doc, _Values(rng, split), language, index // 3, split)
    row = doc.builder.build(
        item_id=f"r3-{split}-{bucket}-{index:04d}", language=language, domain="business",
        template=f"r3_{bucket}", split="train" if split == "train" else "evaluation",
        source="deterministic_round3_edge", generator_model="template", seed=index,
    )
    for entry in row["vault"].values():
        # A company, or a person never named in full, keeps the longest form the document shows.
        if entry["type"] == "COMPANY" or (entry["type"] == "PERSON" and entry["canonical"] not in entry["aliases"]):
            entry["canonical"] = max(entry["aliases"], key=len)
    row["grpo_bucket"] = bucket
    row["line_endings"] = _LINE_ENDINGS[newline]
    return _current_prompt(row)


def _register(row: dict, exclusions: tuple) -> None:
    shingles, hard_ids, persons, companies = exclusions
    entities = _extract_row_entities(row)
    shingles.update(word_shingles(row["source_text"], k=13))
    hard_ids.update(entities["hard_ids"])
    persons.update(entities["persons"])
    companies.update(entities["companies"])


def build(data_dir: Path, round2_dir: Path, output_dir: Path, *, challenge_per_bucket: int = 30,
          mix: dict[str, int] | None = None) -> dict:
    mix = mix or TRAIN_MIX
    eval_paths = [data_dir / name for name in EVAL_FILES[:4]] + [round2_dir / EVAL_FILES[4]]
    if any(not path.is_file() for path in eval_paths):
        raise FileNotFoundError("Every evaluation slice and the Round 2 challenge set are required")
    exclusions = _eval_exclusion_sets(eval_paths)

    challenge = []
    for bucket in NEW_BUCKETS:
        accepted = 0
        for index in range(challenge_per_bucket * 10):
            row = build_case(bucket, index, "challenge")
            if not _row_is_clean_against_eval(row, *exclusions, strict_names=True):
                continue
            _verify_row(row)
            challenge.append(row)
            accepted += 1
            if accepted == challenge_per_bucket:
                break
        if accepted != challenge_per_bucket:
            raise ValueError(f"{bucket}: found {accepted}/{challenge_per_bucket} clean challenge cases")
    for row in challenge:
        _register(row, exclusions)

    selected: list[dict] = []
    for bucket, target in mix.items():
        if bucket == "structured_retention":
            continue
        accepted = 0
        for index in range(target * 10):
            if bucket in NEW_BUCKETS:
                row = build_case(bucket, index, "train")
            else:
                row = _current_prompt(build_round2_case(bucket, ROUND2_STUB_OFFSET + index, "train"))
                row["id"] = row["id"].replace("r2-train-", "r3-train-r2stub-")
            if not _row_is_clean_against_eval(row, *exclusions, strict_names=True):
                continue
            _verify_row(row)
            selected.append(row)
            accepted += 1
            if accepted == target:
                break
        if accepted != target:
            raise ValueError(f"{bucket}: found {accepted}/{target} clean training prompts")

    retention = mix.get("structured_retention", 0)
    if retention:
        allowed = {"galerna_synthetic_biz_es", "galerna_synthetic_biz_en", "galerna_synthetic_nonpii_train"}
        candidates = [r for r in load_jsonl(data_dir / "grpo_prompts_v1.jsonl") if r.get("source") in allowed]
        random.Random(73303).shuffle(candidates)
        accepted = 0
        for row in candidates:
            if not _row_is_clean_against_eval(row, *exclusions, strict_names=True):
                continue
            raw = format_proxy_output(row["anonymized"], row["vault"], compact_vault=True)
            parsed = parse_proxy_output(prepare_proxy_output(row["source_text"], raw))
            if not parsed.is_valid:
                continue
            row = _current_prompt({**row, "anonymized": parsed.anonymized, "vault": parsed.vault,
                                   "grpo_bucket": "structured_retention"})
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
    outputs = ((output_dir / "grpo_prompts_v3.jsonl", selected), (output_dir / "round3-challenge.jsonl", challenge))
    for path, rows in outputs:
        if len({r["id"] for r in rows}) != len(rows) or len({r["source_text"] for r in rows}) != len(rows):
            raise ValueError(f"{path.name}: duplicate IDs or documents")
        with path.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "train": dict(collections.Counter(r["grpo_bucket"] for r in selected)),
        "challenge": dict(collections.Counter(r["grpo_bucket"] for r in challenge)),
        "train_crlf": sum(r.get("line_endings") == "crlf" for r in selected),
        "challenge_crlf": sum(r.get("line_endings") == "crlf" for r in challenge),
        "train_literal_escape": sum(r.get("line_endings") == "literal" for r in selected),
        "challenge_literal_escape": sum(r.get("line_endings") == "literal" for r in challenge),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="directory with the four evaluation slices")
    parser.add_argument("--round2-dir", type=Path, required=True, help="directory with round2-challenge.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--challenge-per-bucket", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(build(args.data_dir, args.round2_dir, args.output_dir,
                           challenge_per_bucket=args.challenge_per_bucket), indent=2))


if __name__ == "__main__":
    main()
