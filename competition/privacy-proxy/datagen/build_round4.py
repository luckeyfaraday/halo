"""Generate Round 4 GRPO prompts and the Round 4 challenge set from disjoint templates.

Round 4 targets what Round 3 still missed: tax IDs deep in long documents, an
unlabelled CIF in parentheses after a company, template filler that must stay in
clear, single-line documents with literal escapes, mixed Spanish and English, and
names repeated in chat speaker labels and signature blocks. Training and challenge
cases use separate wording and name pools; Round 3's kept buckets get new seeds.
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
from datagen.build_round3 import _LINE_ENDINGS, _body_language, _Doc, _instruction, _register, _Values
from datagen.build_round3 import build_case as build_round3_case
from eval.contamination import word_shingles
from eval.run import load_jsonl
from proxy.grounding import prepare_proxy_output
from proxy.parser import format_proxy_output, parse_proxy_output

NEW_BUCKETS = (
    "tax_ids_long", "cif_parenthesized", "dummy_fields", "single_line_escaped", "mixed_language", "chat_signature",
)
ROUND3_KEPT = ("us_ids", "comma_inverted_long", "tax_long", "title_then_full", "literal_escape_long")
ROUND2_KEPT = ("title_only", "shared_surname")
# Every held-out set a training row must stay clear of, relative to the data root.
EVAL_FILES = (
    "v1/heldout-biz-es.jsonl", "v1/adversarial-nonpii.jsonl", "v1/fresh.jsonl", "v1/ood-unstructured-es-en.jsonl",
    "round2/round2-challenge.jsonl", "round3/round3-challenge.jsonl", "round4/cliente-dificil.jsonl",
)
TRAIN_MIX = {
    "tax_ids_long": 250, "cif_parenthesized": 250, "dummy_fields": 200, "single_line_escaped": 250,
    "mixed_language": 200, "chat_signature": 250,
    "us_ids": 100, "comma_inverted_long": 150, "tax_long": 100, "title_then_full": 100, "literal_escape_long": 100,
    "title_only": 50, "shared_surname": 50, "structured_retention": 250,
}
# The never-train pack is held to a shorter shared span than the other held-out sets.
PACK_FILE = "round4/cliente-dificil.jsonl"
PACK_SHINGLE_K = 8
# Seeds past every index Rounds 2 and 3 drew from, so kept buckets yield new documents.
ROUND3_SEED_OFFSET = 4000
ROUND2_SEED_OFFSET = 9000


def _opening(text: str) -> str:
    """A titled form starting a sentence ("El Sr. Montes")."""
    return text[:1].upper() + text[1:]


# ---------------------------------------------------------------------------
# Templates. Each fills a _Doc; `split` selects the wording family.
# ---------------------------------------------------------------------------

def _tax_ids_long(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    rng = v.rng
    body = _body_language(language, index)
    (c1, t1, cif1), (c2, _, cif2) = v.company(), v.company()
    p1, p2, p3 = v.person(), v.person(), v.person()
    dni1, nie2, dni3 = V.dni(rng), V.nie(rng), V.dni(rng)
    address, iban, amount = v.address(), v.iban(), v.amount()
    if split == "train":
        d.t(_instruction(language, body, "Revisa este informe de auditoría de proveedores y dime qué documentación falta:\n\n",
                         "Review this supplier audit report and tell me which documents are missing:\n\n"))
        if body == "es":
            d.t(f"INFORME DE AUDITORÍA DE PROVEEDORES {v.ref('AUD')}\n\n1. Datos generales\nEl proveedor ").m("c1", c1, "COMPANY")
            d.t(", con CIF ").m("cif1", cif1, "TAX_ID").t(" y domicilio fiscal en ").m("addr", address, "ADDRESS")
            d.t(", presta servicios de mantenimiento desde 2019. Su administrador único, ").person("p1", p1.full, p1)
            d.t(", con DNI ").m("dni1", dni1, "TAX_ID").t(", firmó el contrato marco y sus dos anexos.\n\n")
            d.t("2. Personal desplazado al centro\n- ").person("p2", p2.full, p2).t(", NIE ").m("nie2", nie2, "TAX_ID")
            d.t(", técnico de montaje con formación en altura vigente.\n- ").person("p3", p3.full, p3).t(", NIF ")
            d.m("dni3", dni3, "TAX_ID").t(", responsable de turno; falta su reconocimiento médico.\n\n3. Observaciones\n")
            d.t(f"En la factura {v.ref('FV')} figura el NIF ").m("dni1", dni1).t(" de ").person("p1", p1.title("es"), p1)
            d.t(" en lugar del CIF ").m("cif1", cif1).t(" de ").m("c1", t1).t(". El subcontratista ").m("c2", c2, "COMPANY")
            d.t(" (").m("cif2", cif2, "TAX_ID").t(") no ha aportado el certificado de estar al corriente con Hacienda.\n\n")
            d.t(f"4. Conclusión\nSe retienen {amount} hasta recibir la documentación; el pago se hará en ")
            d.m("iban", iban, "IBAN").t(". ").person("p2", _opening(p2.title("es")), p2).t(" debe renovar el NIE ")
            d.m("nie2", nie2).t(" antes del día 30.\n")
        else:
            d.t(f"SUPPLIER AUDIT REPORT {v.ref('AUD')}\n\n1. General details\nThe supplier ").m("c1", c1, "COMPANY")
            d.t(", tax ID (CIF) ").m("cif1", cif1, "TAX_ID").t(", registered office ").m("addr", address, "ADDRESS")
            d.t(", has handled maintenance since 2019. Its sole director, ").person("p1", p1.full, p1).t(", DNI ")
            d.m("dni1", dni1, "TAX_ID").t(", signed the framework agreement and both annexes.\n\n2. On-site staff\n- ")
            d.person("p2", p2.full, p2).t(", NIE ").m("nie2", nie2, "TAX_ID").t(", fitter with valid work-at-height training.\n- ")
            d.person("p3", p3.full, p3).t(", NIF ").m("dni3", dni3, "TAX_ID").t(", shift lead; medical check missing.\n\n")
            d.t(f"3. Findings\nInvoice {v.ref('INV')} shows the NIF ").m("dni1", dni1).t(" of ").person("p1", p1.title("en"), p1)
            d.t(" instead of the CIF ").m("cif1", cif1).t(" of ").m("c1", t1).t(". The subcontractor ").m("c2", c2, "COMPANY")
            d.t(" (").m("cif2", cif2, "TAX_ID").t(") has not sent its tax compliance certificate.\n\n")
            d.t(f"4. Conclusion\n{amount} is withheld until the documents arrive; payment goes to ").m("iban", iban, "IBAN")
            d.t(". ").person("p2", p2.title("en"), p2).t(" must renew NIE ").m("nie2", nie2).t(" before the 30th.\n")
    else:
        d.t(_instruction(language, body, "Prepara un resumen de esta acta de inspección con las sanciones propuestas:\n\n",
                         "Summarise this inspection record and the proposed penalties:\n\n"))
        if body == "es":
            d.t(f"ACTA DE INSPECCIÓN {v.ref('INS')}\nEmpresa inspeccionada: ").m("c1", c1, "COMPANY").t(" — CIF ")
            d.m("cif1", cif1, "TAX_ID").t("\nCentro de trabajo: ").m("addr", address, "ADDRESS").t("\n\nComparecen ")
            d.person("p1", p1.full, p1).t(" (DNI ").m("dni1", dni1, "TAX_ID").t("), en calidad de gerente, y la delegada ")
            d.t("de prevención ").person("p3", p3.full, p3).t(" (DNI ").m("dni3", dni3, "TAX_ID").t(").\n\nHechos comprobados:\n")
            d.t("a) El trabajador ").person("p2", p2.full, p2).t(", con NIE ").m("nie2", nie2, "TAX_ID")
            d.t(", presta servicios sin alta previa.\nb) La contrata ").m("c2", c2, "COMPANY").t(" (").m("cif2", cif2, "TAX_ID")
            d.t(") carece de evaluación de riesgos.\nc) Los recibos de salario se abonan desde ").m("iban", iban, "IBAN")
            d.t(f".\n\nPropuesta: sanción de {amount}. ").person("p1", _opening(p1.title("es")), p1).t(" dispone de quince días; ")
            d.t("la notificación se dirigirá al CIF ").m("cif1", cif1).t(" y al DNI ").m("dni1", dni1).t(".\n")
        else:
            d.t(f"INSPECTION RECORD {v.ref('INS')}\nCompany inspected: ").m("c1", c1, "COMPANY").t(" — CIF ")
            d.m("cif1", cif1, "TAX_ID").t("\nWorkplace: ").m("addr", address, "ADDRESS").t("\n\nPresent: ")
            d.person("p1", p1.full, p1).t(" (DNI ").m("dni1", dni1, "TAX_ID").t("), general manager, and the safety ")
            d.t("representative ").person("p3", p3.full, p3).t(" (DNI ").m("dni3", dni3, "TAX_ID").t(").\n\nFacts found:\n")
            d.t("a) Worker ").person("p2", p2.full, p2).t(", NIE ").m("nie2", nie2, "TAX_ID")
            d.t(", is working without prior registration.\nb) Contractor ").m("c2", c2, "COMPANY").t(" (").m("cif2", cif2, "TAX_ID")
            d.t(") has no risk assessment.\nc) Wages are paid from ").m("iban", iban, "IBAN")
            d.t(f".\n\nProposal: a fine of {amount}. ").person("p1", p1.title("en"), p1).t(" has fifteen days to reply; ")
            d.t("notice goes to CIF ").m("cif1", cif1).t(" and DNI ").m("dni1", dni1).t(".\n")


def _cif_parenthesized(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    body = _body_language(language, index)
    (c1, t1, cif1), (c2, t2, cif2), (c3, _, cif3) = v.company(), v.company(), v.company()
    p1 = v.person()
    email = v.email(p1, v.domain(t1))
    if split == "train":
        d.t(_instruction(language, body, "Ordena esta lista de proveedores homologados por fecha de caducidad:\n\n",
                         "Sort this approved-vendor list by expiry date:\n\n"))
        if body == "es":
            d.t("Relación de proveedores homologados\n1. ").m("c1", c1, "COMPANY").t(" (").m("cif1", cif1, "TAX_ID")
            d.t(") — material de oficina, caduca en junio\n2. ").m("c2", c2, "COMPANY").t(" (").m("cif2", cif2, "TAX_ID")
            d.t(") — limpieza industrial, caduca en marzo\n3. ").m("c3", c3, "COMPANY").t(" (").m("cif3", cif3, "TAX_ID")
            d.t(") — mensajería, caduca en octubre\n\nContacto de compras: ").person("p1", p1.full, p1).t(" (")
            d.m("email", email, "EMAIL").t("). ").person("p1", _opening(p1.title("es")), p1).t(" pide renovar primero la de ")
            d.m("c2", t2).t(" y revisar la tarifa de ").m("c1", t1).t(".\n")
        else:
            d.t("Approved vendors\n1. ").m("c1", c1, "COMPANY").t(" (").m("cif1", cif1, "TAX_ID")
            d.t(") — office supplies, expires June\n2. ").m("c2", c2, "COMPANY").t(" (").m("cif2", cif2, "TAX_ID")
            d.t(") — industrial cleaning, expires March\n3. ").m("c3", c3, "COMPANY").t(" (").m("cif3", cif3, "TAX_ID")
            d.t(") — courier, expires October\n\nPurchasing contact: ").person("p1", p1.full, p1).t(" (")
            d.m("email", email, "EMAIL").t("). ").person("p1", p1.title("en"), p1).t(" wants ").m("c2", t2)
            d.t(" renewed first and the rates of ").m("c1", t1).t(" reviewed.\n")
    else:
        d.t(_instruction(language, body, "Suma las facturas recibidas este trimestre por proveedor:\n\n",
                         "Add up this quarter's invoices per supplier:\n\n"))
        a1, a2, a3 = v.amount(), v.amount(), v.amount()
        if body == "es":
            d.t("Registro de facturas recibidas (T3)\n- 04/07: ").m("c1", c1, "COMPANY").t(" (").m("cif1", cif1, "TAX_ID")
            d.t(f"), {a1}\n- 19/08: ").m("c2", c2, "COMPANY").t(" (").m("cif2", cif2, "TAX_ID").t(f"), {a2}\n- 02/09: ")
            d.m("c3", c3, "COMPANY").t(" (").m("cif3", cif3, "TAX_ID").t(f"), {a3}\n\nNota: la mercantil ").m("c2", t2)
            d.t(" reclama un abono pendiente. Lo gestiona ").person("p1", p1.full, p1).t(", ").m("email", email, "EMAIL")
            d.t(".\n")
        else:
            d.t("Received invoices log (Q3)\n- 4 Jul: ").m("c1", c1, "COMPANY").t(" (").m("cif1", cif1, "TAX_ID")
            d.t(f"), {a1}\n- 19 Aug: ").m("c2", c2, "COMPANY").t(" (").m("cif2", cif2, "TAX_ID").t(f"), {a2}\n- 2 Sep: ")
            d.m("c3", c3, "COMPANY").t(" (").m("cif3", cif3, "TAX_ID").t(f"), {a3}\n\nNote: ").m("c2", t2)
            d.t(" is chasing a pending credit note, handled by ").person("p1", p1.full, p1).t(", ").m("email", email, "EMAIL")
            d.t(".\n")


_DUMMY_FIELDS = {
    "train": {
        "es": ("NOMBRE APELLIDO1 APELLIDO2", "600 000 000", "usuario@example.net", "nombre y apellidos del titular"),
        "en": ("GIVEN NAME SURNAME", "+34 000 000 000", "someone@example.net", "name of the account holder"),
    },
    "challenge": {
        "es": ("[NOMBRE DEL ARRENDATARIO]", "000 000 000", "tu.correo@example.com", "nombre del firmante"),
        "en": ("[TENANT NAME]", "666 666 666", "name@domain.example", "signatory's name"),
    },
}


def _dummy_fields(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    body = _body_language(language, index)
    lang = "es" if body == "es" else "en"
    name, phone, mail, holder = _DUMMY_FIELDS[split][lang]
    real = index % 2 == 1
    person = v.person()
    real_mail = v.email(person, f"{V.slug(person.surnames[0])}.es")
    form = v.ref("SOL" if split == "train" else "CTR")
    if split == "train":
        d.t(_instruction(language, body, "¿Está bien planteado este formulario? Dime qué campos sobran:\n\n",
                         "Is this form well designed? Tell me which fields are unnecessary:\n\n"))
        if lang == "es":
            d.t(f"SOLICITUD DE ACCESO AL PORTAL {form}\nNombre: {name}\nMóvil: {phone}\nCorreo: {mail}\n"
                f"Firma: {holder}\nPlazo de respuesta: 10 días hábiles (art. 21 Ley 39/2015)\n")
            if real:
                d.t("\nEnviada por ").person("p", person.full, person).t(" desde ").m("mail", real_mail, "EMAIL").t(".\n")
        else:
            d.t(f"PORTAL ACCESS REQUEST {form}\nName: {name}\nMobile: {phone}\nEmail: {mail}\n"
                f"Signature: {holder}\nReply within 10 working days\n")
            if real:
                d.t("\nSubmitted by ").person("p", person.full, person).t(" from ").m("mail", real_mail, "EMAIL").t(".\n")
    else:
        d.t(_instruction(language, body, "Rellena esta plantilla de contrato con los datos que faltan:\n\n",
                         "Fill in the missing details of this contract template:\n\n"))
        if lang == "es":
            d.t(f"CONTRATO DE ARRENDAMIENTO {form} (plantilla)\nArrendatario: {name}, teléfono {phone}, correo {mail}.\n"
                f"Renta mensual: 750 €. Fianza: dos mensualidades (art. 36 LAU).\nFirma: {holder}\n")
            if real:
                d.t("\nRevisado por ").person("p", person.full, person).t(" (").m("mail", real_mail, "EMAIL").t(").\n")
        else:
            d.t(f"TENANCY AGREEMENT {form} (template)\nTenant: {name}, phone {phone}, email {mail}.\n"
                f"Monthly rent: EUR 750. Deposit: two months.\nSigned: {holder}\n")
            if real:
                d.t("\nReviewed by ").person("p", person.full, person).t(" (").m("mail", real_mail, "EMAIL").t(").\n")


def _single_line_escaped(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    body = _body_language(language, index)
    p1, p2 = v.person(), v.person()
    c1, t1, cif1 = v.company()
    email, iban, phone = v.email(p2, v.domain(t1)), v.iban(), V.phone(v.rng)
    if split == "train":
        d.t(_instruction(language, body, "Resume este correo exportado en una sola línea:\n\n",
                         "Summarise this email, exported as a single line:\n\n"))
        if body == "es":
            d.t("Asunto: cambio de domiciliación\n\nHola ").person("p1", p1.title("es", article=False), p1)
            d.t(",\n\nadjunto el mandato SEPA firmado por ").person("p2", p2.full, p2).t(" (").m("email", email, "EMAIL")
            d.t("). La nueva cuenta es ").m("iban", iban, "IBAN").t(" y el titular sigue siendo ").m("c1", c1, "COMPANY")
            d.t(" (CIF ").m("cif1", cif1, "TAX_ID").t(").\n\nCualquier duda, llámame al ").m("phone", phone, "PHONE")
            d.t(".\n\nGracias,\n").person("p2", p2.short, p2).t("\n")
        else:
            d.t("Subject: change of direct debit\n\nHello ").person("p1", p1.title("en"), p1)
            d.t(",\n\nplease find the SEPA mandate signed by ").person("p2", p2.full, p2).t(" (").m("email", email, "EMAIL")
            d.t("). The new account is ").m("iban", iban, "IBAN").t(" and the holder is still ").m("c1", c1, "COMPANY")
            d.t(" (CIF ").m("cif1", cif1, "TAX_ID").t(").\n\nAny questions, call me on ").m("phone", phone, "PHONE")
            d.t(".\n\nThanks,\n").person("p2", p2.short, p2).t("\n")
    else:
        d.t(_instruction(language, body, "Explica qué pide este ticket de soporte:\n\n",
                         "Explain what this support ticket is asking for:\n\n"))
        if body == "es":
            d.t(f"Ticket {v.ref('SOP')} · prioridad alta\nSolicitante: ").person("p2", p2.full, p2).t(" <")
            d.m("email", email, "EMAIL").t(">\nEmpresa: ").m("c1", t1, "COMPANY").t(" / CIF ").m("cif1", cif1, "TAX_ID")
            d.t("\n\nDescripción: el recibo se cargó dos veces en ").m("iban", iban, "IBAN").t(". Pide que ")
            d.person("p1", p1.full, p1).t(" lo devuelva hoy.\nTeléfono de contacto: ").m("phone", phone, "PHONE").t("\n")
        else:
            d.t(f"Ticket {v.ref('SUP')} · high priority\nRequester: ").person("p2", p2.full, p2).t(" <")
            d.m("email", email, "EMAIL").t(">\nCompany: ").m("c1", t1, "COMPANY").t(" / CIF ").m("cif1", cif1, "TAX_ID")
            d.t("\n\nDescription: the direct debit was charged twice to ").m("iban", iban, "IBAN").t(". Asks ")
            d.person("p1", p1.full, p1).t(" to refund it today.\nContact phone: ").m("phone", phone, "PHONE").t("\n")


def _mixed_language(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    rng = v.rng
    p1, p2, p3 = v.person(), v.person(), v.person()
    c1, t1, _ = v.company()
    email1 = v.email(p1, v.domain(t1))
    amount, ref = v.amount(), v.ref("INV")
    spanish_first = index % 2 == 0
    if split == "train":
        d.t("Te reenvío lo que nos manda la central; contesta en el mismo idioma que cada parte:\n\n" if spanish_first
            else "Forwarding what head office sent; reply in the language of each part:\n\n")
        d.t("---------- Forwarded message ----------\nFrom: ").person("p1", p1.full, p1).t(" <").m("e1", email1, "EMAIL")
        d.t(">\nTo: ").person("p2", p2.full, p2).t(f"\nSubject: invoice {ref}\n\nHi ").person("p2", p2.title("en"), p2)
        d.t(f",\ninvoice {ref} for {amount} is still open on our side. Could you check it with ").m("c1", c1, "COMPANY")
        d.t(" before Friday?\n\n----------\nRespuesta de ").person("p2", p2.short, p2).t(":\nDe acuerdo, lo reviso con ")
        d.person("p3", p3.full, p3).t(" y le confirmo a ").person("p1", p1.title("es"), p1).t(" el pago la semana que viene.\n")
    else:
        d.t("Haz un acta breve de esta reunión, respetando el idioma de cada intervención:\n\n" if spanish_first
            else "Write short minutes of this meeting, keeping each speaker's language:\n\n")
        d.t(f"Reunión de seguimiento — {rng.randint(2, 27)}/10\nAsistentes: ").person("p1", p1.full, p1).t(", ")
        d.person("p2", p2.full, p2).t(", ").person("p3", p3.full, p3).t("\n\n").person("p1", p1.short, p1)
        d.t(": We need the signed amendment from ").m("c1", c1, "COMPANY").t(f" before we release {amount}.\n")
        d.person("p2", p2.short, p2).t(": Lo tendrá el lunes; ").person("p3", p3.title("es"), p3)
        d.t(" ya lo ha revisado.\n").person("p3", p3.short, p3).t(": Agreed. Send it to ").m("e1", email1, "EMAIL").t(".\n")


def _chat_signature(d: _Doc, v: _Values, language: str, index: int, split: str) -> None:
    body = _body_language(language, index)
    client, agent, cc = v.person(), v.person(), v.person()
    c1, t1, _ = v.company()
    phone, address, ref = V.phone(v.rng), v.address(), v.ref("PED")
    email_a, email_c = v.email(agent, v.domain(t1)), v.email(client, f"{V.slug(client.surnames[0])}.es")
    if split == "train":
        if index % 2 == 0:
            d.t(_instruction(language, body, "Resume la conversación con el cliente:\n\n", "Summarise the customer chat:\n\n"))
            role_a, role_c = ("Agente", "Cliente") if body == "es" else ("Agent", "Customer")
            d.t(f"[10:02] {role_c} ").person("client", client.full, client)
            d.t(": " + ("Hola, el pedido " if body == "es" else "Hi, order ") + ref
                + (" no ha llegado.\n" if body == "es" else " has not arrived.\n"))
            d.t(f"[10:03] {role_a} ").person("agent", agent.short, agent)
            d.t(": " + ("Lo reviso ahora mismo.\n" if body == "es" else "Checking it right now.\n"))
            d.t(f"[10:05] {role_a} ").person("agent", agent.short, agent)
            d.t(": " + ("Salió ayer desde " if body == "es" else "It left yesterday from ")).m("c1", t1, "COMPANY")
            d.t(".\n" + f"[10:06] {role_c} ").person("client", client.full, client)
            d.t(": " + ("Mi teléfono es " if body == "es" else "My phone is ")).m("phone", phone, "PHONE").t(".\n")
            d.t(f"[10:08] {role_a} ").person("agent", agent.short, agent).t(": " + ("Gracias, " if body == "es" else "Thanks, "))
            d.person("client", client.title(body, article=False), client).t(".\n")
        else:
            d.t(_instruction(language, body, "Resume este hilo y di quién debe responder:\n\n",
                             "Summarise this thread and say who has to reply:\n\n"))
            d.t("De: " if body == "es" else "From: ").person("agent", agent.full, agent).t(" (").m("ea", email_a, "EMAIL")
            d.t(")\n" + ("Para: " if body == "es" else "To: ")).person("client", client.full, client).t(" (")
            d.m("ec", email_c, "EMAIL").t(")\nCc: ").person("cc", cc.title(body, article=False), cc).t("\n\n")
            d.t("Le confirmamos el envío del pedido " if body == "es" else "We confirm that order ").t(ref)
            d.t(" esta tarde.\n\nAtentamente,\n" if body == "es" else " ships this afternoon.\n\nKind regards,\n")
            d.person("agent", agent.title(body, article=False), agent).t("\n").m("c1", c1, "COMPANY").t("\n")
            d.m("addr", address, "ADDRESS").t("\nTel. ").m("phone", phone, "PHONE").t("\n")
    else:
        if index % 2 == 0:
            d.t(_instruction(language, body, "¿Qué acordaron en este chat?\n\n", "What did they agree in this chat?\n\n"))
            d.t("12/03 09:14 - ").person("client", client.short, client).t(": " + (
                "buenas, ¿me pasáis la factura del " if body == "es" else "hi, can you send the invoice for ") + ref + "?\n")
            d.t("12/03 09:20 - ").person("agent", agent.full, agent).t(": " + (
                "Te la envío desde " if body == "es" else "Sending it from ")).m("c1", t1, "COMPANY").t(".\n")
            d.t("12/03 09:21 - ").person("client", client.short, client).t(": " + (
                "Mejor llámame al " if body == "es" else "Better call me on ")).m("phone", phone, "PHONE").t("\n")
            d.t("12/03 09:30 - ").person("agent", agent.full, agent).t(": " + (
                "Hecho. Un saludo a " if body == "es" else "Done. Regards to ")).person("cc", cc.title(body, article=False), cc).t(".\n")
        else:
            d.t(_instruction(language, body, "Extrae los datos de contacto de esta firma:\n\n",
                             "Pull the contact details out of this signature:\n\n"))
            d.t("Re: " + ref + "\n\n" + ("Recibido, gracias.\n\n" if body == "es" else "Received, thanks.\n\n"))
            d.t("--\n").person("agent", agent.title(body, article=False), agent).t(" | ")
            d.t("Dirección comercial\n" if body == "es" else "Sales director\n").m("c1", c1, "COMPANY").t(" · ")
            d.m("addr", address, "ADDRESS").t("\n").m("ea", email_a, "EMAIL").t(" · ").m("phone", phone, "PHONE")
            d.t("\n\n> " + ("El " if body == "es" else "On ") + "11/03, ").person("client", client.full, client)
            d.t(" <").m("ec", email_c, "EMAIL").t("> " + ("escribió" if body == "es" else "wrote") + ":\n> ")
            d.t("¿Podéis confirmar la entrega?\n" if body == "es" else "Can you confirm delivery?\n")


_TEMPLATES = {
    "tax_ids_long": _tax_ids_long, "cif_parenthesized": _cif_parenthesized, "dummy_fields": _dummy_fields,
    "single_line_escaped": _single_line_escaped, "mixed_language": _mixed_language, "chat_signature": _chat_signature,
}
_CRLF_BUCKETS = frozenset({"tax_ids_long", "cif_parenthesized"})


def build_case(bucket: str, index: int, split: str) -> dict:
    """Build one deterministic Round 4 case; ``split`` is ``train`` or ``challenge``."""
    rng = random.Random((940000 if split == "challenge" else 840000) + 10_000 * NEW_BUCKETS.index(bucket) + index)
    language = ("es", "en", "mixed")[index % 3]
    newline = (r"\n" if bucket == "single_line_escaped"
               else "\r\n" if bucket in _CRLF_BUCKETS and index % 5 == 4 else "\n")
    doc = _Doc(newline)
    _TEMPLATES[bucket](doc, _Values(rng, split), language, index // 3 if bucket != "mixed_language" else index, split)
    row = doc.builder.build(
        item_id=f"r4-{split}-{bucket}-{index:04d}", language=language, domain="business",
        template=f"r4_{bucket}", split="train" if split == "train" else "evaluation",
        source="deterministic_round4_edge", generator_model="template", seed=index,
    )
    for entry in row["vault"].values():
        # A company, or a person never named in full, keeps the longest form the document shows.
        if entry["type"] == "COMPANY" or (entry["type"] == "PERSON" and entry["canonical"] not in entry["aliases"]):
            entry["canonical"] = max(entry["aliases"], key=len)
    row["grpo_bucket"] = bucket
    row["line_endings"] = _LINE_ENDINGS[newline]
    return _current_prompt(row)


def _kept_case(bucket: str, index: int) -> dict:
    if bucket in ROUND3_KEPT:
        row = build_round3_case(bucket, ROUND3_SEED_OFFSET + index, "train")
        return {**row, "id": row["id"].replace("r3-train-", "r4-train-r3-")}
    row = _current_prompt(build_round2_case(bucket, ROUND2_SEED_OFFSET + index, "train"))
    return {**row, "id": row["id"].replace("r2-train-", "r4-train-r2-")}


def build(data_root: Path, output_dir: Path, *, challenge_per_bucket: int = 30, mix: dict[str, int] | None = None) -> dict:
    mix = mix or TRAIN_MIX
    eval_paths = [data_root / name for name in EVAL_FILES]
    if any(not path.is_file() for path in eval_paths):
        raise FileNotFoundError("Every evaluation slice, challenge set and the cliente-dificil pack are required")
    exclusions = _eval_exclusion_sets(eval_paths)
    pack = set().union(*(word_shingles(row["source_text"], k=PACK_SHINGLE_K) for row in load_jsonl(data_root / PACK_FILE)))

    def clean(row: dict) -> bool:
        return (_row_is_clean_against_eval(row, *exclusions, strict_names=True)
                and not word_shingles(row["source_text"], k=PACK_SHINGLE_K) & pack)

    challenge = []
    for bucket in NEW_BUCKETS:
        accepted = 0
        for index in range(challenge_per_bucket * 10):
            row = build_case(bucket, index, "challenge")
            if not clean(row):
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
            row = build_case(bucket, index, "train") if bucket in NEW_BUCKETS else _kept_case(bucket, index)
            if not clean(row):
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
        used = {row["id"] for row in load_jsonl(data_root / "round3" / "grpo_prompts_v3.jsonl")}
        candidates = [r for r in load_jsonl(data_root / "v1" / "grpo_prompts_v1.jsonl")
                      if r.get("source") in allowed and r["id"] not in used]
        random.Random(84404).shuffle(candidates)
        accepted = 0
        for row in candidates:
            if not clean(row):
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
    outputs = ((output_dir / "grpo_prompts_v4.jsonl", selected), (output_dir / "round4-challenge.jsonl", challenge))
    for path, rows in outputs:
        if len({r["id"] for r in rows}) != len(rows) or len({r["source_text"] for r in rows}) != len(rows):
            raise ValueError(f"{path.name}: duplicate IDs or documents")
        with path.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "train": dict(collections.Counter(r["grpo_bucket"] for r in selected)),
        "challenge": dict(collections.Counter(r["grpo_bucket"] for r in challenge)),
        "line_endings_train": dict(collections.Counter(r.get("line_endings", "lf") for r in selected)),
        "line_endings_challenge": dict(collections.Counter(r.get("line_endings", "lf") for r in challenge)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="data directory holding v1/, round2/, round3/, round4/")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--challenge-per-bucket", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(build(args.data_root, args.output_dir, challenge_per_bucket=args.challenge_per_bucket), indent=2))


if __name__ == "__main__":
    main()
