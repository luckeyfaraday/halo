"""Coreference-linked synthetic Spanish business-document & adversarial templates.

Produces training (`train`), held-out Spanish business (`heldout-biz-es`), and
adversarial/PII-free (`adversarial-nonpii`) items with:
- Check-digit-valid NIF/DNI, NIE, CIF, NSS, IBAN, CCC, and coherent geography.
- Multi-mention coreference clusters (e.g. "Juan García López" + "el Sr. García";
  legal company name + trade name) bound to a single indexed placeholder.
- Realistic downstream user task prompts wrapped around each document.
- Exact mention offsets, `<anonymized>` + `<vault>` targets, and traceability metadata.
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any, Callable

from .doc import ProxyDocBuilder
from . import values as V

TemplateFn = Callable[[random.Random, str, int, bool], dict[str, Any]]

_GENERATOR_NAME = "galerna-synthetic-coref-v1"


def _distinct_people(rng: random.Random, n: int, foreign_share: float = 0.18) -> list[V.Person]:
    """Generate `n` people with distinct first surnames and distinct first names.

    Distinct surnames prevent ambiguous partial-name collisions when testing
    coreference and leak checks.
    """
    people: list[V.Person] = []
    used_surnames: set[str] = set()
    used_firsts: set[str] = set()
    for _ in range(n):
        for _attempt in range(50):
            p = V.make_person(rng, foreign_share=foreign_share)
            s1 = V.strip_accents(p.first_surname).lower()
            f1 = V.strip_accents(p.first_token).lower()
            if s1 not in used_surnames and f1 not in used_firsts:
                used_surnames.add(s1)
                used_firsts.add(f1)
                people.append(p)
                break
        else:
            people.append(V.make_person(rng, foreign_share=foreign_share))
    return people


def _distinct_companies(rng: random.Random, n: int, avoid_tokens: set[str] | None = None) -> list[V.Company]:
    avoid = {V.strip_accents(t).lower() for t in (avoid_tokens or set())}
    companies: list[V.Company] = []
    used_names: set[str] = set()
    for _ in range(n):
        for _attempt in range(50):
            c = V.make_company(rng)
            norm = V.strip_accents(c.trade_name).lower()
            if norm in used_names:
                continue
            if any(tok in norm.split() for tok in avoid):
                continue
            used_names.add(norm)
            companies.append(c)
            break
        else:
            companies.append(V.make_company(rng))
    return companies


def _person_avoid_tokens(people: list[V.Person]) -> set[str]:
    toks: set[str] = set()
    for p in people:
        toks.update(p.first.split())
        toks.update(p.surnames)
    return toks


def _register_person(b: ProxyDocBuilder, eid: str, p: V.Person) -> None:
    b.register(eid, "PERSON", p.full, gender=p.gender, number="SG")


def _register_company(b: ProxyDocBuilder, eid: str, c: V.Company) -> None:
    b.register(eid, "COMPANY", c.name, gender="F", number="SG")


def _dot(s: str) -> str:
    """Return '.' unless `s` already ends with a period (avoids 'C.B..' / 'S.L..')."""
    return "" if s.endswith(".") else "."


# ---------------------------------------------------------------------------
# TRAIN templates (Spanish business documents)
# ---------------------------------------------------------------------------

def tmpl_es_invoice_reconciliation(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    p_issuer, p_client = _distinct_people(rng, 2)
    c_issuer, c_client = _distinct_companies(rng, 2, avoid_tokens=_person_avoid_tokens([p_issuer, p_client]))
    c_issuer_email = V.corporate_email(rng, p_issuer, c_issuer)
    c_client_email = V.corporate_email(rng, p_client, c_client)

    issue_dt = V.random_date(rng, date(2025, 1, 1), 600)
    due_dt = issue_dt + timedelta(days=rng.choice([30, 45, 60]))
    inv_no = V.invoice_number(rng, issue_dt.year)
    order_no = V.order_number(rng)
    sku1, sku2 = V.product_code(rng), V.product_code(rng)
    base1 = round(rng.uniform(450, 3200), 2)
    base2 = round(rng.uniform(180, 1400), 2)
    subtotal = round(base1 + base2, 2)
    iva = round(subtotal * 0.21, 2)
    total = round(subtotal + iva, 2)
    iban_str = c_issuer.account.iban_text(rng)
    bic_str = c_issuer.account.bic_text(rng)

    prompt = rng.choice([
        "Revisa esta factura, comprueba si el desglose del IVA (21%) cuadra y redacta un correo breve de confirmación de pago al emisor:",
        "Extrae los importes, la fecha de vencimiento y el número de pedido de la siguiente factura para contabilizarla en el ERP:",
        "Comprueba si la factura cumple los requisitos del Real Decreto 1619/2012 y redacta una nota interna resumiendo el pago pendiente:",
    ])

    b = ProxyDocBuilder()
    _register_company(b, "comp_issuer", c_issuer)
    _register_company(b, "comp_client", c_client)
    _register_person(b, "pers_issuer", p_issuer)
    _register_person(b, "pers_client", p_client)

    b.text(prompt).nl(2)
    b.text(f"FACTURA {inv_no} | Fecha emisión: {V.es_date(rng, issue_dt)} | Vencimiento: {V.es_date(rng, due_dt)}").nl()
    b.text(f"Pedido de referencia: {order_no}").nl(2)

    b.text("EMISOR: ").mention("comp_issuer", c_issuer.name).text(" (CIF: ").mention("cif_issuer", c_issuer.cif, "CIF").text(")").nl()
    b.text("Domicilio fiscal: ").mention("addr_issuer", c_issuer.address, "ADDRESS").text(", ")
    b.mention("zip_issuer", c_issuer.place.postcode, "ZIPCODE").text(" ")
    b.mention("city_issuer", c_issuer.place.city, "CITY").text(" (").mention("state_issuer", c_issuer.place.province, "STATE").text(")").nl()
    b.text("Contacto facturación: ").mention("pers_issuer", p_issuer.full).text(" — Tel. ")
    b.mention("phone_issuer", c_issuer.phone, "PHONE").text(" — ").mention("email_issuer", c_issuer_email, "EMAIL").nl(2)

    b.text("CLIENTE: ").mention("comp_client", c_client.name).text(" (CIF: ").mention("cif_client", c_client.cif, "CIF").text(")").nl()
    b.text("Atención: ").mention("pers_client", p_client.full).text(" (").mention("email_client", c_client_email, "EMAIL").text(")").nl()
    b.text("Dirección: ").mention("addr_client", c_client.address, "ADDRESS").text(", ")
    b.mention("zip_client", c_client.place.postcode, "ZIPCODE").text(" ").mention("city_client", c_client.place.city, "CITY").nl(2)

    b.text("CONCEPTOS:").nl()
    b.text(f"- {sku1}: Mantenimiento y soporte técnico mensual — {V.money(rng, base1)}").nl()
    b.text(f"- {sku2}: Desplazamiento y materiales auxiliares — {V.money(rng, base2)}").nl()
    b.text(f"Base imponible: {V.money(rng, subtotal)} | IVA 21%: {V.money(rng, iva)} | TOTAL A PAGAR: {V.money(rng, total)}").nl(2)

    b.text("FORMA DE PAGO: Transferencia a la cuenta IBAN ").mention("iban_issuer", iban_str, "IBAN")
    b.text(" (BIC: ").mention("bic_issuer", bic_str, "BIC").text(") a favor de ").mention("comp_issuer", c_issuer.trade_name).text(_dot(c_issuer.trade_name)).nl()
    b.text("Observaciones: Según lo acordado con ").mention("pers_issuer", p_issuer.formal_ref(True))
    b.text(" y ").mention("pers_client", p_client.formal_ref(True))
    b.text(", esta factura se emite conforme al Real Decreto 1619/2012 y la Ley 37/1992 del IVA.")

    return b.build(
        item_id=item_id,
        language="es",
        domain="invoice",
        template="es_invoice_reconciliation",
        split="train",
        source="galerna_synthetic_biz_es",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_es_payslip_review(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    emp, hr_mgr = _distinct_people(rng, 2, foreign_share=0.25)
    comp = _distinct_companies(rng, 1, avoid_tokens=_person_avoid_tokens([emp, hr_mgr]))[0]
    hr_email = V.corporate_email(rng, hr_mgr, comp)

    period_dt = V.random_date(rng, date(2025, 1, 1), 500)
    month_name = V.MONTHS[period_dt.month - 1]
    base_sal = round(rng.uniform(1800, 3800), 2)
    bonus = round(rng.uniform(150, 600), 2)
    gross = round(base_sal + bonus, 2)
    ss_ded = round(gross * 0.0645, 2)
    irpf_rate = rng.choice([12, 15, 18, 21])
    irpf_ded = round(gross * (irpf_rate / 100.0), 2)
    net = round(gross - ss_ded - irpf_ded, 2)
    job_title = rng.choice(V.JOB_TITLES)
    iban_str = V.bank_account(rng).iban_text(rng)
    dob_str = V.es_date(rng, emp.dob or date(1985, 5, 14), "slash")

    prompt = rng.choice([
        "Verifica los cálculos de esta nómina (total devengado, retención IRPF y líquido a percibir) y señala si hay algún descuadre:",
        "Resume los conceptos salariales y deducciones de esta nómina conforme al Real Decreto Legislativo 2/2015:",
    ])

    b = ProxyDocBuilder()
    _register_company(b, "comp_emp", comp)
    _register_person(b, "pers_emp", emp)
    _register_person(b, "pers_hr", hr_mgr)

    b.text(prompt).nl(2)
    b.text(f"RECIBO INDIVIDUAL DE SALARIOS — Periodo: {month_name} {period_dt.year}").nl()
    b.text("Empresa: ").mention("comp_emp", comp.name).text(" | CIF: ").mention("cif_comp", comp.cif, "CIF").nl()
    b.text("Centro de trabajo: ").mention("addr_comp", comp.address, "ADDRESS").text(", ")
    b.mention("zip_comp", comp.place.postcode, "ZIPCODE").text(" ").mention("city_comp", comp.place.city, "CITY").nl(2)

    b.text("Trabajador/a: ").mention("pers_emp", emp.full).text(f" | Categoría: {job_title}").nl()
    b.text(f"{emp.id_label}: ").mention("id_emp", emp.id_value, emp.id_label)
    b.text(" | N.º Afiliación SS: ").mention("nss_emp", emp.nss, "NSS").nl()
    b.text("Fecha de nacimiento: ").mention("dob_emp", dob_str, "DOB")
    b.text(" | Correo personal: ").mention("email_emp", emp.email, "EMAIL").nl()
    b.text("Domicilio: ").mention("addr_emp", emp.address, "ADDRESS").text(", ")
    b.mention("city_emp", emp.place.city, "CITY").nl(2)

    b.text(f"DEVENGOS: Salario base {V.money(rng, base_sal)} + Plus convenio {V.money(rng, bonus)} = Total devengado {V.money(rng, gross)}").nl()
    b.text(f"DEDUCCIONES: Cotización TGSS (6,45%) {V.money(rng, ss_ded)} | Retención IRPF AEAT ({irpf_rate}%) {V.money(rng, irpf_ded)}").nl()
    b.text(f"LÍQUIDO TOTAL A PERCIBIR: {V.money(rng, net)}").nl()
    b.text("Abono mediante transferencia a la cuenta IBAN ").mention("iban_emp", iban_str, "IBAN").text(".").nl(2)

    b.text("Nota de RR.HH.: Si ").mention("pers_emp", emp.formal_ref(True))
    b.text(" detecta alguna incidencia en el recibo emitido por ").mention("comp_emp", comp.trade_name)
    b.text(", puede contactar con ").mention("pers_hr", hr_mgr.full).text(" (").mention("email_hr", hr_email, "EMAIL")
    b.text("); ").mention("pers_hr", hr_mgr.formal_ref(True)).text(" gestionará la rectificación ante la TGSS.")

    return b.build(
        item_id=item_id,
        language="es",
        domain="payslip",
        template="es_payslip_review",
        split="train",
        source="galerna_synthetic_biz_es",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_es_service_contract(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    rep_a, rep_b = _distinct_people(rng, 2)
    comp_a, comp_b = _distinct_companies(rng, 2, avoid_tokens=_person_avoid_tokens([rep_a, rep_b]))
    sign_dt = V.random_date(rng, date(2025, 1, 1), 600)
    exp_no = V.expediente(rng, sign_dt.year)
    fee = round(rng.uniform(1200, 6500), 2)
    penalty = round(rng.uniform(300, 1500), 2)
    iban_a = comp_a.account.iban_text(rng)
    email_a = V.corporate_email(rng, rep_a, comp_a)
    email_b = V.corporate_email(rng, rep_b, comp_b)

    prompt = rng.choice([
        "Revisa las cláusulas económicas y de resolución de este contrato de servicios e indica los riesgos principales para el cliente:",
        "Resume en 5 puntos las obligaciones de cada parte, el precio mensual y el plazo de preaviso del siguiente contrato:",
    ])

    b = ProxyDocBuilder()
    _register_company(b, "comp_a", comp_a)
    _register_company(b, "comp_b", comp_b)
    _register_person(b, "rep_a", rep_a)
    _register_person(b, "rep_b", rep_b)

    b.text(prompt).nl(2)
    b.text(f"CONTRATO DE PRESTACIÓN DE SERVICIOS — Expediente {exp_no}").nl()
    b.text("En ").mention("city_sign", comp_a.place.city, "CITY").text(f", a {V.es_date(rng, sign_dt, 'long')}.").nl(2)

    b.text("REUNIDOS").nl()
    b.text("De una parte, ").mention("pers_a_unused" if False else "rep_a", rep_a.full)
    b.text(f", mayor de edad, con {rep_a.id_label} ").mention("id_rep_a", rep_a.id_value, rep_a.id_label)
    b.text(", actuando en representación de ").mention("comp_a", comp_a.name)
    b.text(", con CIF ").mention("cif_a", comp_a.cif, "CIF")
    b.text(" y domicilio en ").mention("addr_a", comp_a.address, "ADDRESS").text(", ")
    b.mention("zip_a", comp_a.place.postcode, "ZIPCODE").text(" ").mention("city_a", comp_a.place.city, "CITY")
    b.text(" (en adelante, el PRESTADOR).").nl()

    b.text("De otra parte, ").mention("rep_b", rep_b.full)
    b.text(f", con {rep_b.id_label} ").mention("id_rep_b", rep_b.id_value, rep_b.id_label)
    b.text(", en representación de ").mention("comp_b", comp_b.name)
    b.text(", con CIF ").mention("cif_b", comp_b.cif, "CIF")
    b.text(" y domicilio en ").mention("addr_b", comp_b.address, "ADDRESS").text(", ")
    b.mention("zip_b", comp_b.place.postcode, "ZIPCODE").text(" ").mention("city_b", comp_b.place.city, "CITY")
    b.text(" (en adelante, el CLIENTE).").nl(2)

    b.text("CLÁUSULAS").nl()
    b.text("1. Objeto y honorarios: ").mention("comp_a", comp_a.trade_name)
    b.text(" prestará servicios de consultoría técnica a ").mention("comp_b", comp_b.trade_name)
    b.text(f" por un importe mensual de {V.money(rng, fee)} (IVA no incluido), pagadero a 30 días en el IBAN ")
    b.mention("iban_a", iban_a, "IBAN").text(" conforme a la Ley 3/2004 de medidas de lucha contra la morosidad.").nl()
    b.text("2. Coordinación y notificaciones: Las comunicaciones operativas se dirigirán a ")
    b.mention("rep_a", rep_a.formal_ref(True)).text(" (").mention("email_a", email_a, "EMAIL")
    b.text(") y a ").mention("rep_b", rep_b.formal_ref(True)).text(" (").mention("email_b", email_b, "EMAIL").text(").").nl()
    b.text(f"3. Resolución y protección de datos: Cualquiera de las partes podrá resolver el acuerdo con 30 días de preaviso; el incumplimiento conlleva una penalización de {V.money(rng, penalty)}. El tratamiento de datos personales se regirá por el Art. 14 del Reglamento (UE) 2016/679 (RGPD) y la Ley Orgánica 3/2018 (LOPDGDD).")

    return b.build(
        item_id=item_id,
        language="es",
        domain="contract",
        template="es_service_contract",
        split="train",
        source="galerna_synthetic_biz_es",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_es_business_email_thread(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    sender, partner = _distinct_people(rng, 2)
    comp = _distinct_companies(rng, 1, avoid_tokens=_person_avoid_tokens([sender, partner]))[0]
    partner_email = V.corporate_email(rng, partner, comp)
    due_dt = V.random_date(rng, date(2025, 3, 1), 600)
    inv_no = V.invoice_number(rng, due_dt.year)
    amount = round(rng.uniform(750, 9500), 2)
    iban_str = comp.account.iban_text(rng)

    prompt = rng.choice([
        "Revisa este correo y redacta una respuesta breve aceptando el plazo de pago propuesto:",
        "Resume los datos pendientes del siguiente correo y prepara una contestación cordial confirmando la transferencia:",
    ])

    b = ProxyDocBuilder()
    _register_person(b, "pers_sender", sender)
    _register_person(b, "pers_partner", partner)
    _register_company(b, "comp_main", comp)

    b.text(prompt).nl()
    b.text('"Hola, soy ').mention("pers_sender", sender.full).text(f" ({sender.id_label} ")
    b.mention("id_sender", sender.id_value, sender.id_label).text(") de ").mention("comp_main", comp.name).text(_dot(comp.name) + " ")
    b.text("Como te comentó ").mention("pers_sender", sender.formal_ref(True))
    b.text(f" ayer, la factura {inv_no} por {V.money(rng, amount)} sigue pendiente en el IBAN ")
    b.mention("iban_main", iban_str, "IBAN").text(". ")
    b.text("Mi colega ").mention("pers_partner", partner.full).text(" (")
    b.mention("email_partner", partner_email, "EMAIL").text(", tel. ")
    b.mention("phone_partner", partner.phone, "PHONE")
    b.text(f") necesita confirmación antes del {V.es_date(rng, due_dt, 'long')}. ")
    b.text("Si hay algún problema, avisa a ").mention("pers_partner", partner.formal_ref(True))
    b.text(" o llama a la oficina de ").mention("comp_main", comp.trade_name).text('."')

    return b.build(
        item_id=item_id,
        language="es",
        domain="email",
        template="es_business_email_thread",
        split="train",
        source="galerna_synthetic_biz_es",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_es_hr_incident_memo(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    emp, mgr = _distinct_people(rng, 2, foreign_share=0.25)
    comp = _distinct_companies(rng, 1, avoid_tokens=_person_avoid_tokens([emp, mgr]))[0]
    mgr_email = V.corporate_email(rng, mgr, comp)
    veh_plate = V.plate(rng)
    masked = V.masked_id(rng)
    exp_no = V.expediente(rng, 2026)
    inc_dt = V.random_date(rng, date(2025, 6, 1), 400)
    cost = round(rng.uniform(220, 1450), 2)

    prompt = "Redacta una comunicación interna neutra de RR.HH. resumiendo esta incidencia y los pasos de seguimiento según el Estatuto de los Trabajadores:"

    b = ProxyDocBuilder()
    _register_person(b, "pers_emp", emp)
    _register_person(b, "pers_mgr", mgr)
    _register_company(b, "comp_hr", comp)

    b.text(prompt).nl(2)
    b.text(f"NOTA INTERNA RR.HH. — Referencia {exp_no} — Fecha: {V.es_date(rng, inc_dt)}").nl()
    b.text("Empresa: ").mention("comp_hr", comp.name).text(" (CIF ").mention("cif_hr", comp.cif, "CIF").text(")").nl()
    b.text("Empleado/a: ").mention("pers_emp", emp.full).text(f" ({emp.id_label} ")
    b.mention("id_emp", emp.id_value, emp.id_label).text(", NSS ").mention("nss_emp", emp.nss, "NSS")
    b.text(f", ficha enmascarada {masked})").nl()
    b.text("Vehículo de flota asignado: matrícula ").mention("plate_emp", veh_plate, "PLATE").nl()
    b.text("Responsable de área: ").mention("pers_mgr", mgr.full).text(" (").mention("email_mgr", mgr_email, "EMAIL").text(")").nl(2)
    b.text("Resumen: El ").text(V.es_date(rng, inc_dt, "slash")).text(", ").mention("pers_emp", emp.formal_ref(True))
    b.text(f" comunicó un gasto de reparación urgente de {V.money(rng, cost)} en ruta. ")
    b.text("Tras revisarlo, ").mention("pers_mgr", mgr.formal_ref(True))
    b.text(" solicitó confirmar los datos de contacto (").mention("phone_emp", emp.phone, "PHONE")
    b.text(" / ").mention("email_emp", emp.email, "EMAIL")
    b.text(") antes de tramitar el parte con la Tesorería General de la Seguridad Social (TGSS) y el Servicio Público de Empleo Estatal (SEPE) si procediera baja.")

    return b.build(
        item_id=item_id,
        language="es",
        domain="hr",
        template="es_hr_incident_memo",
        split="train",
        source="galerna_synthetic_biz_es",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


# ---------------------------------------------------------------------------
# HELDOUT-BIZ-ES templates (structurally unseen layouts reserved for eval)
# ---------------------------------------------------------------------------

def tmpl_heldout_es_credit_note(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    p_acc, p_buyer = _distinct_people(rng, 2)
    c_sup, c_buy = _distinct_companies(rng, 2, avoid_tokens=_person_avoid_tokens([p_acc, p_buyer]))
    acc_email = V.corporate_email(rng, p_acc, c_sup)
    buy_email = V.corporate_email(rng, p_buyer, c_buy)
    dt = V.random_date(rng, date(2025, 4, 1), 500)
    orig_inv = V.invoice_number(rng, dt.year)
    rect_inv = f"RECT-{dt.year}-{rng.randint(100, 999)}"
    sku = V.product_code(rng)
    base_diff = round(rng.uniform(250, 2100), 2)
    iva_diff = round(base_diff * 0.21, 2)
    total_diff = round(base_diff + iva_diff, 2)
    iban_buy = c_buy.account.iban_text(rng)
    bic_buy = c_buy.account.bic_text(rng)

    prompt = "Comprueba el abono de esta factura rectificativa y redacta un aviso breve para contabilidad explicando el importe a devolver:"

    b = ProxyDocBuilder()
    _register_company(b, "c_sup", c_sup)
    _register_company(b, "c_buy", c_buy)
    _register_person(b, "p_acc", p_acc)
    _register_person(b, "p_buyer", p_buyer)

    b.text(prompt).nl(2)
    b.text(f"=== FACTURA RECTIFICATIVA {rect_inv} ===").nl()
    b.text(f"Rectifica factura original: {orig_inv} | Fecha: {V.es_date(rng, dt)} | Normativa: Ley 37/1992 del IVA").nl(2)
    b.text("Proveedor: ").mention("c_sup", c_sup.name).text(" — NIF/CIF: ").mention("cif_sup", c_sup.cif, "CIF").nl()
    b.text("Sede: ").mention("addr_sup", c_sup.address, "ADDRESS").text(" · ").mention("zip_sup", c_sup.place.postcode, "ZIPCODE")
    b.text(" ").mention("city_sup", c_sup.place.city, "CITY").nl()
    b.text("Emitida por: ").mention("p_acc", p_acc.full).text(" <").mention("email_acc", acc_email, "EMAIL").text(">").nl(2)

    b.text("Destinatario: ").mention("c_buy", c_buy.name).text(" — NIF/CIF: ").mention("cif_buy", c_buy.cif, "CIF").nl()
    b.text("Responsable de compras: ").mention("p_buyer", p_buyer.full).text(" <").mention("email_buy", buy_email, "EMAIL").text(">").nl(2)

    b.text(f"Motivo: Devolución parcial del artículo {sku}.").nl()
    b.text(f"Base rectificada: -{V.money(rng, base_diff)} | IVA 21%: -{V.money(rng, iva_diff)} | TOTAL ABONO: -{V.money(rng, total_diff)}").nl()
    b.text("Reembolso acordado por ").mention("p_acc", p_acc.formal_ref(True))
    b.text(" con ").mention("p_buyer", p_buyer.formal_ref(True))
    b.text(" en la cuenta de ").mention("c_buy", c_buy.trade_name).text(": IBAN ")
    b.mention("iban_buy", iban_buy, "IBAN").text(" (BIC ").mention("bic_buy", bic_buy, "BIC").text(").")

    return b.build(
        item_id=item_id,
        language="es",
        domain="invoice",
        template="heldout_es_credit_note",
        split="heldout-biz-es",
        source="galerna_heldout_biz_es",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_heldout_es_settlement_finiquito(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    hr_dir, worker = _distinct_people(rng, 2, foreign_share=0.25)
    comp = _distinct_companies(rng, 1, avoid_tokens=_person_avoid_tokens([hr_dir, worker]))[0]
    hr_email = V.corporate_email(rng, hr_dir, comp)
    end_dt = V.random_date(rng, date(2025, 5, 1), 500)
    days_vac = rng.randint(4, 18)
    sal_pend = round(rng.uniform(800, 2400), 2)
    vac_pay = round(days_vac * rng.uniform(65, 120), 2)
    extras = round(rng.uniform(300, 1100), 2)
    total_net = round((sal_pend + vac_pay + extras) * 0.84, 2)
    iban_w = V.bank_account(rng).iban_text(rng)
    dob_w = V.es_date(rng, worker.dob or date(1988, 9, 20), "dash")

    prompt = "Revisa este documento de saldo y finiquito y verifica si las vacaciones no disfrutadas y pagas extras están detalladas con claridad:"

    b = ProxyDocBuilder()
    _register_company(b, "comp_fin", comp)
    _register_person(b, "p_hr", hr_dir)
    _register_person(b, "p_worker", worker)

    b.text(prompt).nl(2)
    b.text(f"DOCUMENTO DE LIQUIDACIÓN, SALDO Y FINIQUITO — Baja: {V.es_date(rng, end_dt)}").nl()
    b.text("Entidad empleadora: ").mention("comp_fin", comp.name).text(" (CIF ").mention("cif_fin", comp.cif, "CIF").text(")").nl()
    b.text("Dirección RR.HH.: ").mention("p_hr", hr_dir.full).text(" — ").mention("email_hr", hr_email, "EMAIL").nl(2)

    b.text("Datos de la persona trabajadora:").nl()
    b.text("Nombre completo: ").mention("p_worker", worker.full).text(f" | {worker.id_label}: ")
    b.mention("id_worker", worker.id_value, worker.id_label).nl()
    b.text("N.º Seguridad Social: ").mention("nss_worker", worker.nss, "NSS")
    b.text(" | Fecha nacimiento: ").mention("dob_worker", dob_w, "DOB").nl()
    b.text("Domicilio: ").mention("addr_worker", worker.address, "ADDRESS").text(", ")
    b.mention("zip_worker", worker.place.postcode, "ZIPCODE").text(" ").mention("city_worker", worker.place.city, "CITY").nl(2)

    b.text(f"Conceptos: Días trabajados {V.money(rng, sal_pend)} | Vacaciones no disfrutadas ({days_vac} días) {V.money(rng, vac_pay)} | Prorrata pagas extras {V.money(rng, extras)}").nl()
    b.text(f"Líquido neto a abonar: {V.money(rng, total_net)} en cuenta IBAN ").mention("iban_worker", iban_w, "IBAN").text(".").nl(2)
    b.text("Firma: ").mention("p_worker", worker.formal_ref(True))
    b.text(" recibe de ").mention("comp_fin", comp.trade_name)
    b.text(" la liquidación entregada por ").mention("p_hr", hr_dir.formal_ref(True))
    b.text(" y solicitará el certificado de empresa para el SEPE y la TGSS. Registro nominal: ")
    b.mention("p_worker", worker.name(rng, "surname_first")).text(".")

    return b.build(
        item_id=item_id,
        language="es",
        domain="hr",
        template="heldout_es_settlement_finiquito",
        split="heldout-biz-es",
        source="galerna_heldout_biz_es",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_heldout_es_nda_dpa(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    dpo_a, dpo_b = _distinct_people(rng, 2)
    comp_a, comp_b = _distinct_companies(rng, 2, avoid_tokens=_person_avoid_tokens([dpo_a, dpo_b]))
    email_a = V.corporate_email(rng, dpo_a, comp_a)
    email_b = V.corporate_email(rng, dpo_b, comp_b)
    dt = V.random_date(rng, date(2025, 2, 1), 500)
    cap = round(rng.uniform(15000, 80000), 2)
    hours_notice = rng.choice([24, 36, 48])

    prompt = "Resume el límite de responsabilidad, el plazo de notificación de brechas de seguridad y las obligaciones RGPD de este acuerdo:"

    b = ProxyDocBuilder()
    _register_company(b, "c_ctrl", comp_a)
    _register_company(b, "c_proc", comp_b)
    _register_person(b, "p_dpo_a", dpo_a)
    _register_person(b, "p_dpo_b", dpo_b)

    b.text(prompt).nl(2)
    b.text(f"ANEXO DE ENCARGADO DE TRATAMIENTO Y CONFIDENCIALIDAD ({V.es_date(rng, dt)})").nl(2)
    b.text("RESPONSABLE DEL TRATAMIENTO: ").mention("c_ctrl", comp_a.name).text(" (CIF ").mention("cif_ctrl", comp_a.cif, "CIF").text("), ")
    b.text("domiciliada en ").mention("addr_ctrl", comp_a.address, "ADDRESS").text(", ").mention("city_ctrl", comp_a.place.city, "CITY").text(". ")
    b.text("Delegado de Protección de Datos: ").mention("p_dpo_a", dpo_a.full).text(" (").mention("email_a", email_a, "EMAIL").text(").").nl()
    b.text("ENCARGADO DEL TRATAMIENTO: ").mention("c_proc", comp_b.name).text(" (CIF ").mention("cif_proc", comp_b.cif, "CIF").text("), ")
    b.text("con sede en ").mention("addr_proc", comp_b.address, "ADDRESS").text(", ").mention("city_proc", comp_b.place.city, "CITY").text(". ")
    b.text("Contacto de seguridad: ").mention("p_dpo_b", dpo_b.full).text(" (").mention("email_b", email_b, "EMAIL")
    b.text(", tel. ").mention("phone_b", comp_b.phone, "PHONE").text(").").nl(2)
    b.text("ESTIPULACIONES:").nl()
    b.text(f"1. Notificación de brechas: ").mention("c_proc", comp_b.trade_name)
    b.text(f" notificará cualquier incidente en un plazo máximo de {hours_notice} horas a ")
    b.mention("p_dpo_a", dpo_a.formal_ref(True)).text(" para su evaluación ante la Agencia Española de Protección de Datos (AEPD) según el Art. 33 del RGPD europeo y la vigente LOPDGDD.").nl()
    b.text(f"2. Límite de responsabilidad: La responsabilidad agregada se fija en {V.money(rng, cap)}, salvo dolo. Las auditorías serán coordinadas por ")
    b.mention("p_dpo_b", dpo_b.formal_ref(True)).text(" y el equipo de ").mention("c_ctrl", comp_a.trade_name).text(".")

    return b.build(
        item_id=item_id,
        language="es",
        domain="legal",
        template="heldout_es_nda_dpa",
        split="heldout-biz-es",
        source="galerna_heldout_biz_es",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_heldout_es_dispute_escalation(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    lawyer, debtor_rep = _distinct_people(rng, 2)
    creditor, debtor = _distinct_companies(rng, 2, avoid_tokens=_person_avoid_tokens([lawyer, debtor_rep]))
    lawyer_email = V.corporate_email(rng, lawyer, creditor)
    dt = V.random_date(rng, date(2025, 6, 1), 450)
    inv1 = V.invoice_number(rng, dt.year)
    inv2 = V.invoice_number(rng, dt.year)
    amt1 = round(rng.uniform(1100, 4800), 2)
    amt2 = round(rng.uniform(600, 2900), 2)
    total = round(amt1 + amt2, 2)
    lookalike_20 = V.ccc_lookalike(rng)
    m_card = V.masked_card(rng)
    iban_cred = creditor.account.iban_text(rng)

    prompt = "Reescribe este requerimiento extrajudicial con un tono jurídico más firme sin modificar ningún importe, fecha ni referencia:"

    b = ProxyDocBuilder()
    _register_company(b, "c_cred", creditor)
    _register_company(b, "c_debt", debtor)
    _register_person(b, "p_law", lawyer)
    _register_person(b, "p_debt", debtor_rep)

    b.text(prompt).nl(2)
    b.text(f"REQUERIMIENTO PREVIO DE PAGO (BUROFAX) — Fecha: {V.es_date(rng, dt)}").nl()
    b.text(f"Código interno de seguimiento (no bancario): {lookalike_20} | Tarjeta rechazada: {m_card}").nl(2)
    b.text("Remitente: ").mention("c_cred", creditor.name).text(" (CIF ").mention("cif_cred", creditor.cif, "CIF").text("), ")
    b.text("representada por el letrado ").mention("p_law", lawyer.full).text(" (").mention("email_law", lawyer_email, "EMAIL").text(").").nl()
    b.text("Destinatario: ").mention("c_debt", debtor.name).text(" (CIF ").mention("cif_debt", debtor.cif, "CIF").text("), ")
    b.text("a la atención de su administrador ").mention("p_debt", debtor_rep.full).text(", ")
    b.mention("addr_debt", debtor.address, "ADDRESS").text(", ").mention("zip_debt", debtor.place.postcode, "ZIPCODE")
    b.text(" ").mention("city_debt", debtor.place.city, "CITY").text(".").nl(2)
    b.text(f"Hechos: A día de hoy constan impagadas las facturas {inv1} ({V.money(rng, amt1)}) y {inv2} ({V.money(rng, amt2)}), sumando {V.money(rng, total)}. ")
    b.text("Al amparo de la Ley 3/2004 de medidas de lucha contra la morosidad, requerimos a ")
    b.mention("c_debt", debtor.trade_name).text(" y a ").mention("p_debt", debtor_rep.formal_ref(True))
    b.text(" el ingreso en 7 días hábiles en el IBAN ").mention("iban_cred", iban_cred, "IBAN")
    b.text(" titularidad de ").mention("c_cred", creditor.trade_name)
    b.text(", enviando justificante a ").mention("p_law", lawyer.formal_ref(True)).text(".")

    return b.build(
        item_id=item_id,
        language="es",
        domain="legal",
        template="heldout_es_dispute_escalation",
        split="heldout-biz-es",
        source="galerna_heldout_biz_es",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


# ---------------------------------------------------------------------------
# ADVERSARIAL / PII-FREE templates
# ---------------------------------------------------------------------------

def tmpl_adv_pii_free_es(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    dt = V.random_date(rng, date(2025, 1, 1), 600)
    inv_no = V.invoice_number(rng, dt.year)
    order_no = V.order_number(rng)
    exp_no = V.expediente(rng, dt.year)
    sku = V.product_code(rng)
    lookalike_20 = V.ccc_lookalike(rng)
    m_id = V.masked_id(rng)
    m_card = V.masked_card(rng)
    amount = round(rng.uniform(400, 8500), 2)
    law = rng.choice(V.LEGAL_REFS)
    body = rng.choice(V.PUBLIC_BODIES)
    role = rng.choice(V.JOB_TITLES)

    b = ProxyDocBuilder()
    b.text("Prepara una lista de comprobación contable a partir de estas notas internas (no contiene datos personales):").nl(2)
    b.text(f"- Expediente: {exp_no} | Pedido: {order_no} | Factura borrador: {inv_no}").nl()
    b.text(f"- Referencia de almacén (20 dígitos): {lookalike_20} | Producto: {sku}").nl()
    b.text(f"- Importe previsto: {V.money(rng, amount)} | Fecha cierre: {V.es_date(rng, dt)}").nl()
    b.text(f"- Identificador enmascarado: {m_id} | Pago tarjeta: {m_card}").nl()
    b.text(f"- Rol revisor: {role} | Organismo consultado: {body}").nl()
    b.text(f"- Marco legal aplicable: {law}.")

    return b.build(
        item_id=item_id,
        language="es",
        domain="adversarial",
        template="adv_pii_free_es",
        split="adversarial-nonpii",
        source="galerna_adversarial_nonpii",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_adv_pii_free_en(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    dt = V.random_date(rng, date(2025, 1, 1), 600)
    po = f"PO-{dt.year}-{rng.randint(1000, 9999)}"
    sku = V.product_code(rng)
    lookalike_20 = V.ccc_lookalike(rng)
    m_card = V.masked_card(rng)
    amount = f"${rng.uniform(500, 14000):,.2f}"

    b = ProxyDocBuilder()
    b.text("Summarize the accounting checklist items and tax references in this internal operations note:").nl(2)
    b.text(f"Purchase Order: {po} | Item Code: {sku} | Tracking Batch: {lookalike_20}").nl()
    b.text(f"Scheduled Settlement: {amount} on {dt.strftime('%Y-%m-%d')} via masked corporate card {m_card}.").nl()
    b.text("Compliance notes: Verify VAT rules with HMRC / IRS guidance and GDPR Art. 28 processor records. Assigned role: Senior Operations Analyst.")

    return b.build(
        item_id=item_id,
        language="en",
        domain="adversarial",
        template="adv_pii_free_en",
        split="adversarial-nonpii",
        source="galerna_adversarial_nonpii",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_adv_mixed_lookalike_stress(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    person = _distinct_people(rng, 1)[0]
    dt = V.random_date(rng, date(2025, 1, 1), 600)
    inv_no = V.invoice_number(rng, dt.year)
    sku = V.product_code(rng)
    lookalike_20 = V.ccc_lookalike(rng)
    m_id = V.masked_id(rng)
    m_card = V.masked_card(rng)
    amount = round(rng.uniform(350, 3900), 2)

    b = ProxyDocBuilder()
    _register_person(b, "pers_1", person)

    b.text("Indica qué documento falta para cerrar este expediente sin alterar los códigos de referencia ni importes:").nl(2)
    b.text(f"Factura {inv_no} | Artículo {sku} | Lote logística {lookalike_20} | Importe {V.money(rng, amount)}").nl()
    b.text(f"ID truncado del portal: {m_id} | Tarjeta enmascarada: {m_card} | Organismo: AEAT (Ley 39/2015).").nl()
    b.text("Titular verificado: ").mention("pers_1", person.full)
    b.text(f" ({person.id_label} ").mention("id_1", person.id_value, person.id_label)
    b.text(", correo ").mention("email_1", person.email, "EMAIL").text("). ")
    b.text("Pendiente firma digital de ").mention("pers_1", person.formal_ref(True)).text(".")

    return b.build(
        item_id=item_id,
        language="es",
        domain="adversarial",
        template="adv_mixed_lookalike_stress",
        split="adversarial-nonpii",
        source="galerna_adversarial_nonpii",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_train_en_ops_email(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    """English business operations email reserved for training (with coref + US SSN/IBAN)."""
    en_male = ("Daniel", "Thomas", "Oliver", "James", "William")
    en_female = ("Emma", "Sophie", "Hannah", "Emily", "Charlotte")
    en_sur = ("Taylor", "Wilson", "Davies", "Evans", "Brown", "Jones")
    s1, s2 = rng.sample(en_sur, 2)
    g1, g2 = rng.choice(["M", "F"]), rng.choice(["M", "F"])
    f1 = rng.choice(en_male if g1 == "M" else en_female)
    f2 = rng.choice(en_male if g2 == "M" else en_female)
    full1, full2 = f"{f1} {s1}", f"{f2} {s2}"
    ref1 = f"{'Mr.' if g1 == 'M' else 'Ms.'} {s1}"
    ref2 = f"{'Mr.' if g2 == 'M' else 'Ms.'} {s2}"
    trade, legal = rng.choice([
        ("Cobalt Cloud", "Cobalt Cloud Ltd."),
        ("Meridian Parts", "Meridian Parts Inc."),
        ("Beacon Logistics", "Beacon Logistics LLP"),
        ("Atlas Marine", "Atlas Marine Corp."),
    ])
    dom = f"{V.slug(trade)}.com"
    em1 = f"{f1.lower()}.{s1.lower()}@{dom}"
    em2 = f"{f2.lower()}.{s2.lower()}@{dom}"
    iban = V.bank_account(rng).iban_text(rng)
    amt = f"${rng.randint(1500, 12000):,}.00"
    inv = f"INV-2026-{rng.randint(1000, 9999)}"
    sku = V.product_code(rng)

    b = ProxyDocBuilder()
    b.register("p1", "PERSON", full1, gender=g1, number="SG")
    b.register("p2", "PERSON", full2, gender=g2, number="SG")
    b.register("c1", "COMPANY", legal, gender="N", number="SG")

    b.text("Draft a short reply confirming the transfer schedule for this invoice email:").nl(2)
    b.text("From: ").mention("p1", full1).text(" <").mention("em1", em1, "EMAIL").text(">").nl()
    b.text("Company: ").mention("c1", legal).text(f" | Invoice {inv} | SKU {sku} | Total: {amt}").nl()
    b.text("Hi team, ").mention("p1", ref1).text(" asked ").mention("p2", full2).text(" (").mention("em2", em2, "EMAIL")
    b.text(") to confirm that ").mention("c1", trade).text(" expects settlement to IBAN ")
    b.mention("iban1", iban, "IBAN").text(" within 30 days. Please copy ").mention("p2", ref2).text(" on receipt.")

    return b.build(
        item_id=item_id,
        language="en",
        domain="email",
        template="train_en_ops_email",
        split="train",
        source="galerna_synthetic_biz_en",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


def tmpl_train_pii_free_control(
    rng: random.Random,
    item_id: str,
    seed: int,
    ocr_noise: bool = False,
) -> dict[str, Any]:
    """Train-only PII-free control (disjoint phrasing from eval adversarial-nonpii)."""
    dt = V.random_date(rng, date(2025, 2, 1), 500)
    po = V.order_number(rng)
    sku = V.product_code(rng)
    look = V.ccc_lookalike(rng)
    mcard = V.masked_card(rng)
    amt = V.money(rng, round(rng.uniform(300, 6200), 2))
    b = ProxyDocBuilder()
    b.text("Ordena estos datos técnicos de almacén en una tabla resumen sin modificar ningún código:").nl(2)
    b.text(f"Orden de compra: {po} | Código material: {sku} | Etiqueta logística: {look}").nl()
    b.text(f"Valor estimado: {amt} | Fecha prevista: {V.es_date(rng, dt)} | Tarjeta truncada: {mcard}").nl()
    b.text("Departamento: Compras y Logística. Consulta normativa general ante AEAT y TGSS.")
    return b.build(
        item_id=item_id,
        language="es",
        domain="adversarial",
        template="train_pii_free_control",
        split="train",
        source="galerna_synthetic_nonpii_train",
        generator_model=_GENERATOR_NAME,
        seed=seed,
        ocr_noise=ocr_noise,
        rng=rng,
    )


TRAIN_TEMPLATES: tuple[TemplateFn, ...] = (
    tmpl_es_invoice_reconciliation,
    tmpl_es_payslip_review,
    tmpl_es_service_contract,
    tmpl_es_business_email_thread,
    tmpl_es_hr_incident_memo,
    tmpl_train_en_ops_email,
    tmpl_train_pii_free_control,
)

HELDOUT_BIZ_ES_TEMPLATES: tuple[TemplateFn, ...] = (
    tmpl_heldout_es_credit_note,
    tmpl_heldout_es_settlement_finiquito,
    tmpl_heldout_es_nda_dpa,
    tmpl_heldout_es_dispute_escalation,
)

ADVERSARIAL_TEMPLATES: tuple[TemplateFn, ...] = (
    tmpl_adv_pii_free_es,
    tmpl_adv_pii_free_en,
    tmpl_adv_mixed_lookalike_stress,
)


def generate_split(
    split: str,
    n: int,
    seed: int = 0,
    ocr_rate: float = 0.25,
) -> list[dict[str, Any]]:
    """Deterministically generate ``n`` items for ``train``, ``heldout-biz-es``, or ``adversarial-nonpii``."""
    pool_map: dict[str, tuple[TemplateFn, ...]] = {
        "train": TRAIN_TEMPLATES,
        "heldout-biz-es": HELDOUT_BIZ_ES_TEMPLATES,
        "adversarial-nonpii": ADVERSARIAL_TEMPLATES,
    }
    if split not in pool_map:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(pool_map)}")

    templates = pool_map[split]
    master_rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n):
        item_seed = master_rng.randrange(1, 2**31 - 1)
        rng = random.Random(item_seed)
        fn = templates[i % len(templates)]
        ocr = rng.random() < ocr_rate
        item_id = f"{split}-{seed}-{i:05d}"
        row = fn(rng, item_id, item_seed, ocr)
        row["split"] = split
        items.append(row)
    return items
