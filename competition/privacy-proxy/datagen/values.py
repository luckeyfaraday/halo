"""Synthetic value generators for Spanish business documents (check-digit valid).

Ported from the Galerna Spanish PII synthetic generator with zero external
dependencies. Every generated NIF, NIE, CIF, NSS, IBAN, and CCC carries valid
check digits; places and landline prefixes are geographically coherent.
"""
from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta

from proxy import validators as V
from .geo import Place, sample_place

COMMON_SURNAMES = (
    "García", "Rodríguez", "González", "Fernández", "López", "Martínez", "Sánchez", "Pérez", "Gómez",
    "Martín", "Jiménez", "Ruiz", "Hernández", "Díaz", "Moreno", "Muñoz", "Álvarez", "Romero", "Alonso",
    "Gutiérrez", "Navarro", "Torres", "Domínguez", "Vázquez", "Ramos", "Gil", "Ramírez", "Serrano",
    "Blanco", "Molina", "Morales", "Suárez", "Ortega", "Delgado", "Castro", "Ortiz", "Rubio", "Marín",
    "Sanz", "Núñez", "Iglesias", "Medina", "Garrido", "Cortés", "Castillo", "Santos", "Lozano",
    "Guerrero", "Cano", "Prieto", "Méndez", "Cruz", "Calvo", "Gallego", "Vidal", "León", "Márquez",
    "Herrera", "Peña", "Flores", "Cabrera", "Campos", "Vega", "Fuentes", "Carrasco", "Díez", "Caballero",
    "Reyes", "Nieto", "Aguilar", "Pascual", "Santana", "Herrero", "Lorenzo", "Montero", "Hidalgo",
    "Giménez", "Ibáñez", "Ferrer", "Durán", "Santiago", "Benítez", "Mora", "Vicente", "Vargas", "Arias",
    "Carmona", "Crespo", "Román", "Pastor", "Soto", "Sáez", "Velasco", "Moya", "Soler", "Parra",
    "Esteban", "Bravo", "Gallardo", "Rojas", "de la Fuente", "del Río", "de la Torre", "Puig", "Ferrández",
    "Etxeberria", "Garmendia", "Otero", "Rey", "Pujol", "Vilaró", "Castells",
)
COMMON_MALE = (
    "Antonio", "José", "Manuel", "Francisco", "David", "Juan", "Javier", "Daniel", "José Antonio",
    "Francisco Javier", "Carlos", "Jesús", "Alejandro", "Miguel", "José Luis", "Rafael", "Pablo",
    "Sergio", "Fernando", "Jorge", "Luis", "Alberto", "Álvaro", "Juan Carlos", "Adrián", "Diego", "Raúl",
    "Iván", "Rubén", "Enrique", "Óscar", "Andrés", "Ramón", "Víctor", "Santiago", "Vicente", "Joaquín",
    "Mario", "Hugo", "Marcos", "Ignacio", "Jaime", "Alfonso", "Íñigo", "Jordi", "Xavier", "Pau", "Iker",
    "Unai", "José María", "Juan José", "Miguel Ángel", "Pedro", "Gonzalo", "Lucas", "Martín",
)
COMMON_FEMALE = (
    "María Carmen", "María", "Carmen", "Ana María", "Laura", "María Pilar", "Isabel", "Josefa",
    "María Dolores", "Cristina", "Marta", "María Teresa", "Lucía", "Ana", "Francisca", "Sara", "Paula",
    "Elena", "María Ángeles", "Raquel", "Pilar", "Manuela", "Rosa María", "Mercedes", "Beatriz", "Nuria",
    "Silvia", "Irene", "Patricia", "Rocío", "Alba", "Andrea", "Montserrat", "Sonia", "Julia", "Claudia",
    "Inmaculada", "Eva", "Noelia", "Marina", "Ainhoa", "Nerea", "Leire", "Núria", "Mireia", "Carla",
    "Natalia", "Alicia", "Rosario", "Begoña", "María José", "María del Mar", "Lorena", "Esther",
)
FOREIGN_NAMES = {
    "RO": (("Andrei", "Ionuț", "Mihai", "Alexandru", "Florin", "Cristian"),
           ("Elena", "Ioana", "Andreea", "Maria", "Gabriela", "Mihaela"),
           ("Popescu", "Ionescu", "Popa", "Dumitru", "Stan", "Munteanu", "Constantin", "Radu"), False),
    "MA": (("Mohamed", "Youssef", "Ahmed", "Hassan", "Rachid", "Karim", "Said"),
           ("Fatima", "Khadija", "Amina", "Naima", "Salma", "Laila"),
           ("El Amrani", "Benali", "El Idrissi", "Bouzid", "Haddad", "Tahiri", "Alaoui", "Ouali"), False),
    "UA": (("Oleksandr", "Andriy", "Dmytro", "Serhiy", "Ivan"),
           ("Olena", "Iryna", "Natalia", "Oksana", "Yulia"),
           ("Kovalenko", "Shevchenko", "Bondarenko", "Tkachenko", "Kravchenko", "Melnyk"), False),
    "GB": (("James", "Oliver", "Thomas", "William", "Daniel"),
           ("Emma", "Sophie", "Charlotte", "Emily", "Hannah"),
           ("Smith", "Jones", "Taylor", "Brown", "Wilson", "Davies", "Evans"), False),
    "IT": (("Marco", "Luca", "Giuseppe", "Alessandro", "Matteo"),
           ("Giulia", "Francesca", "Chiara", "Sara", "Valentina"),
           ("Rossi", "Russo", "Ferrari", "Esposito", "Bianchi", "Romano", "Colombo"), False),
    "CO": (("Andrés Felipe", "Juan David", "Luis Fernando", "Carlos Andrés"),
           ("Valentina", "Daniela", "Luisa Fernanda", "Natalia"),
           ("Restrepo", "Cárdenas", "Mejía", "Ospina", "Zapata", "Londoño", "Gaviria"), True),
    "FR": (("Pierre", "Nicolas", "Julien", "Antoine"),
           ("Camille", "Manon", "Julie", "Claire"),
           ("Martin", "Bernard", "Dubois", "Moreau", "Laurent", "Lefebvre"), False),
    "DE": (("Lukas", "Jonas", "Felix", "Maximilian"),
           ("Anna", "Lena", "Laura", "Katharina"),
           ("Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Becker"), False),
}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def slug(s: str, sep: str = "") -> str:
    s = strip_accents(s).lower().replace("ñ", "n")
    return re.sub(r"[^a-z0-9]+", sep, s).strip(sep)


@dataclass
class Person:
    first: str
    surnames: list[str]
    gender: str                 # "M" | "F"
    nationality: str = "ES"
    id_value: str = ""
    id_label: str = "NIF"       # "NIF" | "NIE"
    place: Place | None = None
    address: str = ""
    phone: str = ""
    email: str = ""
    dob: date | None = None
    nss: str = ""

    @property
    def full(self) -> str:
        return " ".join([self.first, *self.surnames])

    @property
    def first_token(self) -> str:
        return self.first.split()[0]

    @property
    def first_surname(self) -> str:
        return self.surnames[0]

    def formal_ref(self, with_article: bool = True) -> str:
        """Coreferential surname mention like 'el Sr. García' or 'la Sra. Ruiz'."""
        if self.gender == "M":
            return f"el Sr. {self.first_surname}" if with_article else f"Sr. {self.first_surname}"
        return f"la Sra. {self.first_surname}" if with_article else f"Sra. {self.first_surname}"

    def name(self, rng: random.Random, style: str | None = None) -> str:
        style = style or rng.choice(["full", "full", "upper", "surname_first", "short", "initial"])
        sur = " ".join(self.surnames)
        if style == "upper":
            return self.full.upper()
        if style == "surname_first":
            return f"{sur}, {self.first}"
        if style == "short":
            return f"{self.first} {self.surnames[0]}"
        if style == "initial":
            return f"{self.first[0]}. {sur}"
        return self.full

    def treatment(self, rng: random.Random, formal: bool = True) -> str:
        if self.gender == "M":
            return rng.choice(["D.", "Don", "Sr.", "Sr. D."] if formal else ["Sr.", "D."])
        return rng.choice(["Dña.", "Doña", "Sra.", "Sra. Dña."] if formal else ["Sra.", "Dña."])

    @property
    def a(self) -> str:
        return "o" if self.gender == "M" else "a"


def make_person(
    rng: random.Random,
    place: Place | None = None,
    foreign_share: float = 0.15,
    with_contact: bool = True,
) -> Person:
    gender = rng.choice(["M", "F"])
    if rng.random() < foreign_share:
        nat = rng.choice(list(FOREIGN_NAMES))
        males, females, surnames, two = FOREIGN_NAMES[nat]
        first = rng.choice(males if gender == "M" else females)
        sur = [rng.choice(surnames)] + ([rng.choice(surnames)] if two else [])
        id_value, id_label = nie(rng), "NIE"
    else:
        nat = "ES"
        first = rng.choice(COMMON_MALE if gender == "M" else COMMON_FEMALE)
        s1 = rng.choice(COMMON_SURNAMES)
        s2 = rng.choice(COMMON_SURNAMES)
        while s2 == s1:
            s2 = rng.choice(COMMON_SURNAMES)
        sur = [s1, s2]
        id_value, id_label = dni(rng), "NIF"
    p = Person(first=first, surnames=sur, gender=gender, nationality=nat, id_value=id_value, id_label=id_label)
    p.place = place or sample_place(rng)
    p.address = street_address(rng, p.place, home=True)
    p.dob = date(1955, 1, 1) + timedelta(days=rng.randrange(0, 365 * 45))
    p.nss = nss(rng, int(p.place.province_code))
    if with_contact:
        p.phone = phone(rng, p.place, kind="mobile" if rng.random() < 0.8 else "landline")
        p.email = personal_email(rng, p)
    return p


def dni(rng: random.Random) -> str:
    v = V.make_dni(rng.randint(1_000_000, 79_999_999))
    r = rng.random()
    if r < 0.55:
        return v
    if r < 0.78:
        return f"{v[:8]}-{v[8]}"
    if r < 0.92:
        return f"{v[:2]}.{v[2:5]}.{v[5:8]}-{v[8]}"
    return f"{v[:8]} {v[8]}"


def nie(rng: random.Random) -> str:
    v = V.make_nie(rng.choice("XXYYYZ"), rng.randint(0, 9_999_999))
    r = rng.random()
    if r < 0.6:
        return v
    if r < 0.85:
        return f"{v[0]}-{v[1:8]}-{v[8]}"
    return f"{v[0]} {v[1:8]} {v[8]}"


LEGAL_FORMS = {
    "SL": ("B", ("S.L.", "SL", ", S.L.", "Sociedad Limitada")),
    "SLU": ("B", ("S.L.U.", ", S.L.U.", "SLU")),
    "SA": ("A", ("S.A.", ", S.A.", "SA", "Sociedad Anónima")),
    "COOP": ("F", ("S. Coop.", "Sociedad Cooperativa")),
    "CB": ("E", ("C.B.", ", C.B.")),
}


def cif(rng: random.Random, letter: str, province_code: str | None = None) -> str:
    head = province_code if province_code and rng.random() < 0.6 else f"{rng.randint(1, 99):02d}"
    v = V.make_cif(letter, head + f"{rng.randint(0, 99999):05d}")
    r = rng.random()
    if r < 0.55:
        return v
    if r < 0.75:
        return f"{v[0]}-{v[1:]}"
    if r < 0.88:
        return f"ES{v}"
    return f"{v[0]}-{v[1:3]}.{v[3:6]}.{v[6:]}"


def nss(rng: random.Random, province: int) -> str:
    v = V.make_nss(province, rng.randint(1_000_000, 99_999_999))
    r = rng.random()
    if r < 0.4:
        return f"{v[:2]}/{v[2:10]}/{v[10:]}"
    if r < 0.7:
        return v
    return f"{v[:2]} {v[2:10]} {v[10:]}"


BANKS = {
    "2100": ("CaixaBank", "CAIXESBBXXX"), "0049": ("Banco Santander", "BSCHESMMXXX"),
    "0182": ("BBVA", "BBVAESMMXXX"), "0081": ("Banco Sabadell", "BSABESBBXXX"),
    "1465": ("ING", "INGDESMMXXX"), "0128": ("Bankinter", "BKBKESMMXXX"),
    "2103": ("Unicaja Banco", "UCJAESM1XXX"), "3058": ("Cajamar", "CCRIES2AXXX"),
    "2085": ("Ibercaja Banco", "CAZRES2ZXXX"), "2095": ("Kutxabank", "BASKES2BXXX"),
    "2080": ("Abanca", "CAGLESMMXXX"),
}


@dataclass
class BankAccount:
    bank_code: str
    bank_name: str
    bic: str
    iban: str
    ccc: str

    def iban_text(self, rng: random.Random) -> str:
        r = rng.random()
        if r < 0.55:
            return V.format_grouped(self.iban)
        if r < 0.85:
            return self.iban
        return "-".join(self.iban[i:i + 4] for i in range(0, len(self.iban), 4))

    def ccc_text(self, rng: random.Random) -> str:
        c = self.ccc
        r = rng.random()
        if r < 0.5:
            return f"{c[:4]} {c[4:8]} {c[8:10]} {c[10:]}"
        if r < 0.8:
            return f"{c[:4]}-{c[4:8]}-{c[8:10]}-{c[10:]}"
        return c

    def bic_text(self, rng: random.Random) -> str:
        return self.bic if rng.random() < 0.6 else self.bic[:8]


def bank_account(rng: random.Random) -> BankAccount:
    code = rng.choice(list(BANKS))
    name, bic = BANKS[code]
    branch = f"{rng.randint(1, 9999):04d}"
    account = f"{rng.randint(0, 9_999_999_999):010d}"
    ccc = code + branch + V.spanish_ccc_check(code, branch, account) + account
    return BankAccount(code, name, bic, V.make_iban("ES", ccc), ccc)


PLATE_LETTERS = "BCDFGHJKLMNPRSTVWXYZ"


def plate(rng: random.Random) -> str:
    num = f"{rng.randint(0, 9999):04d}"
    let = "".join(rng.choice(PLATE_LETTERS) for _ in range(3))
    return rng.choice([f"{num} {let}", f"{num}{let}", f"{num}-{let}"])


def phone(rng: random.Random, place: Place | None = None, kind: str = "mobile") -> str:
    if kind == "mobile":
        digits = rng.choice("666677") + "".join(rng.choice("0123456789") for _ in range(8))
    else:
        prefix = rng.choice(place.phone_prefixes) if place else "9" + rng.choice("1356") + rng.choice("0123456789")
        digits = prefix + "".join(rng.choice("0123456789") for _ in range(9 - len(prefix)))
    a, b, c = digits[:3], digits[3:6], digits[6:]
    fmt = rng.choice([
        "{a} {b} {c}", "{a}{b}{c}", "+34 {a} {b} {c}", "(+34) {a} {b} {c}", "{a}-{b}-{c}",
    ])
    return fmt.format(a=a, b=b, c=c)


PERSONAL_DOMAINS = ("correo.es", "hotmail.es", "yahoo.es", "outlook.es", "icloud.com", "protonmail.com")


def personal_email(rng: random.Random, p: Person) -> str:
    f = slug(p.first_token)
    s1 = slug(p.surnames[0])
    user = rng.choice([f"{f}.{s1}", f"{f[0]}.{s1}", f"{f}{s1}", f"{f}_{s1}"])
    return f"{user}@{rng.choice(PERSONAL_DOMAINS)}"


STREET_TYPES = ("Calle", "C/", "Avenida", "Avda.", "Plaza", "Paseo", "Ronda")
STREET_NAMES = (
    "de Alcalá", "Mayor", "de Cervantes", "de Goya", "de Velázquez", "de la Constitución",
    "de la Paz", "de los Olivos", "de las Rosas", "del Sol", "del Prado", "de Colón",
    "de Ramón y Cajal", "de Blasco Ibáñez", "de San Vicente", "de Santa Ana", "de Toledo",
    "de Valencia", "de Aragón", "de Galicia", "del Comercio", "de la Industria",
)


def street_address(rng: random.Random, place: Place | None = None, home: bool = True) -> str:
    typ = rng.choice(STREET_TYPES)
    name = rng.choice(STREET_NAMES)
    num = str(rng.randint(1, 140))
    base = f"{typ} {name}, {num}" if rng.random() < 0.5 else f"{typ} {name} {num}"
    if home and rng.random() < 0.65:
        base += f", {rng.randint(1, 7)}º {rng.choice('ABCD')}"
    elif not home and rng.random() < 0.45:
        base += rng.choice([f", local {rng.randint(1, 9)}", f", planta {rng.randint(1, 6)}", f", nave {rng.randint(1, 20)}"])
    return base


SECTOR_WORDS = (
    "Talleres", "Construcciones", "Transportes", "Distribuciones", "Asesoría", "Gestoría",
    "Reformas", "Instalaciones", "Suministros", "Ingeniería", "Consultoría", "Limpiezas",
    "Logística", "Servicios Informáticos", "Arquitectura", "Recambios", "Climatización",
)
PLACE_WORDS = (
    "del Norte", "del Sur", "del Mediterráneo", "Levante", "Ibérica", "Peninsular",
    "Cantábrica", "del Ebro", "del Duero", "Atlántico", "Sierra Sur", "Costa Blanca",
)
BRAND_PREFIX = ("Tecno", "Nexo", "Ibe", "Medi", "Ener", "Log", "Agro", "Euro", "Data", "Neo", "Alfa", "Vita")
BRAND_SUFFIX = ("tia", "tel", "tec", "nova", "plus", "sys", "lab", "trans", "sur", "gest", "net", "pro", "soft")


@dataclass
class Company:
    name: str
    trade_name: str
    form: str
    cif: str
    place: Place
    address: str
    phone: str
    email: str
    domain: str
    web: str
    account: BankAccount
    sector: str = ""


def make_company(rng: random.Random, place: Place | None = None, form: str | None = None) -> Company:
    sector = rng.choice(SECTOR_WORDS)
    r = rng.random()
    if r < 0.38:
        trade = f"{sector} {rng.choice(PLACE_WORDS)}"
    elif r < 0.72:
        trade = f"{sector} {rng.choice(COMMON_SURNAMES)}"
    else:
        trade = f"{rng.choice(BRAND_PREFIX)}{rng.choice(BRAND_SUFFIX)} {rng.choice(['Ibérica', 'Soluciones', 'Group', 'Logística'])}"

    form = form or rng.choices(list(LEGAL_FORMS), weights=[55, 10, 20, 8, 7])[0]
    letter, written = LEGAL_FORMS[form]
    w = rng.choice(written)
    name = f"{trade}{'' if w.startswith(',') else ' '}{w}"

    place = place or sample_place(rng)
    domain_base = slug(re.sub(r"\b(Talleres|Construcciones|Servicios)\b", "", trade) or trade)[:20] or "empresa"
    domain = domain_base + rng.choice([".es", ".es", ".com", ".eu"])
    role = rng.choice(["info", "administracion", "contabilidad", "facturacion", "contacto"])
    web = rng.choice([f"www.{domain}", f"https://www.{domain}"])
    return Company(
        name=name,
        trade_name=trade,
        form=form,
        cif=cif(rng, letter, place.province_code),
        place=place,
        address=street_address(rng, place, home=False),
        phone=phone(rng, place, "landline"),
        email=f"{role}@{domain}",
        domain=domain,
        web=web,
        account=bank_account(rng),
        sector=sector,
    )


def corporate_email(rng: random.Random, p: Person, c: Company) -> str:
    f, s = slug(p.first_token), slug(p.surnames[0])
    return rng.choice([f"{f}.{s}", f"{f[0]}.{s}", f"{f[0]}{s}"]) + "@" + c.domain


MONTHS = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)


def es_number(x: float, decimals: int = 2) -> str:
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def money(rng: random.Random, x: float, style: str | None = None) -> str:
    style = style or rng.choice(["eur_sym", "eur_sym", "eur_code", "eur_tight"])
    n = es_number(x, 2)
    return {"eur_sym": f"{n} €", "eur_code": f"{n} EUR", "eur_tight": f"{n}€"}[style]


def es_date(rng: random.Random, d: date, style: str | None = None) -> str:
    style = style or rng.choice(["slash", "dash", "long"])
    if style == "slash":
        return d.strftime("%d/%m/%Y")
    if style == "dash":
        return d.strftime("%d-%m-%Y")
    return f"{d.day} de {MONTHS[d.month - 1]} de {d.year}"


def random_date(rng: random.Random, start: date = date(2024, 1, 1), days: int = 1000) -> date:
    return start + timedelta(days=rng.randrange(days))


# --- Non-PII hard negatives / lookalikes ---

def invoice_number(rng: random.Random, year: int) -> str:
    n = rng.randint(100, 4999)
    return rng.choice([f"F-{year}/{n:04d}", f"#{year}-{n:03d}", f"FAC{year}-{n:04d}", f"R-{year}-{n:03d}"])


def order_number(rng: random.Random) -> str:
    return rng.choice([f"PED-{rng.randint(10000, 99999)}", f"OC/{rng.randint(2024, 2026)}/{rng.randint(1, 9999):04d}"])


def expediente(rng: random.Random, year: int) -> str:
    return rng.choice([f"EXP-{year}-{rng.randint(100, 99999):05d}", f"REF-{rng.randint(1000, 99999)}"])


def product_code(rng: random.Random) -> str:
    return rng.choice([
        f"SKU-{rng.randint(100000, 999999)}",
        f"MAT-{rng.randint(100, 9999)}",
        f"SRV{rng.randint(100, 999)}",
    ])


def ccc_lookalike(rng: random.Random) -> str:
    """20-digit non-PII reference whose Spanish CCC check digits intentionally FAIL."""
    while True:
        d = "".join(rng.choice("0123456789") for _ in range(20))
        if V.spanish_ccc_check(d[:4], d[4:8], d[10:]) != d[8:10]:
            return d


def masked_id(rng: random.Random) -> str:
    return rng.choice([
        f"***{rng.randint(1000, 9999)}**",
        f"****{rng.randint(100, 999)}X",
        f"XXXX-{rng.randint(1000, 9999)}-XX",
    ])


def masked_card(rng: random.Random) -> str:
    return rng.choice([f"**** **** **** {rng.randint(1000, 9999)}", f"XXXX-XXXX-XXXX-{rng.randint(1000, 9999)}"])


LEGAL_REFS = (
    "Ley 39/2015, de 1 de octubre, del Procedimiento Administrativo Común",
    "Art. 14 del Reglamento (UE) 2016/679 (RGPD)",
    "Ley Orgánica 3/2018 (LOPDGDD)",
    "Ley 37/1992, de 28 de diciembre, del IVA",
    "Real Decreto Legislativo 2/2015 (Estatuto de los Trabajadores)",
    "Ley 29/1994, de 24 de noviembre, de Arrendamientos Urbanos",
    "Real Decreto 1619/2012 sobre obligaciones de facturación",
    "Ley 3/2004 de medidas de lucha contra la morosidad",
)

PUBLIC_BODIES = (
    "Agencia Estatal de Administración Tributaria (AEAT)",
    "Tesorería General de la Seguridad Social (TGSS)",
    "Servicio Público de Empleo Estatal (SEPE)",
    "Instituto Nacional de la Seguridad Social (INSS)",
    "Agencia Española de Protección de Datos (AEPD)",
)

JOB_TITLES = (
    "Técnico de administración", "Desarrollador sénior", "Responsable de compras",
    "Contable", "Ingeniera de proyectos", "Jefe de obra", "Analista de datos",
)
