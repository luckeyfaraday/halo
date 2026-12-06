"""Zero-extra-cost general-capability sanity check (20 ES/EN prompts, NO proxy system prompt).

Runs on the already-loaded fine-tuned model immediately after proxy evaluation to verify:
1. Zero spurious proxy behavior (`<anonymized>`, `<vault>`, or `[TYPE_N]` placeholders)
   on normal non-proxy prompts (including Spanish business writing that mentions names/companies).
2. Coherent, accurate responses across math, general QA, coding, and Spanish business writing
   (no catastrophic forgetting from Stage 1 SFT).
"""
from __future__ import annotations

import re
import time
from typing import Any

from proxy.parser import PLACEHOLDER_RE

_ANONYMIZED_TAG_RE = re.compile(r"</?anonymized\b", re.IGNORECASE)
_VAULT_TAG_RE = re.compile(r"</?vault\b", re.IGNORECASE)

GENERAL_CHECK_PROMPTS: list[dict[str, Any]] = [
    # --- Math & Quantitative Reasoning (5) ---
    {
        "id": "math_en_1",
        "category": "math",
        "language": "en",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "A store sells notebooks for $4.50 each and pens for $1.25 each. "
                    "If you buy 6 notebooks and 8 pens and pay with a $50 bill, "
                    "how much change do you receive? Show your steps and give the final amount."
                ),
            }
        ],
        "expected_regex": r"\$?\b13(?:\.00)?\b",
        "expected_note": "$13.00 (6*4.50=27, 8*1.25=10, 50-37=13)",
    },
    {
        "id": "math_en_2",
        "category": "math",
        "language": "en",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": "Solve for x: 3(2x - 5) = 4x + 9. Give the steps and the final value of x.",
            }
        ],
        "expected_regex": r"\bx\s*=\s*12\b|\b12\b",
        "expected_note": "x = 12",
    },
    {
        "id": "math_en_3",
        "category": "math",
        "language": "en",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?",
            }
        ],
        "expected_regex": r"\b80(?:\.0+)?\s*km/h\b|\b80\b",
        "expected_note": "80 km/h (180 / 2.25)",
    },
    {
        "id": "math_es_1",
        "category": "math",
        "language": "es",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Una factura tiene una base imponible de 1.200 € y se le aplica un 21 % de IVA "
                    "y una retención de IRPF del 15 % sobre la base. ¿Cuál es el importe total a pagar? "
                    "Explica el cálculo brevemente."
                ),
            }
        ],
        "expected_regex": r"\b1[.,]?272(?:[.,]00)?\b",
        "expected_note": "1.272 € (1200 + 252 - 180)",
    },
    {
        "id": "math_es_2",
        "category": "math",
        "language": "es",
        "mode": "generic_system",
        "messages": [
            {"role": "system", "content": "Eres un asistente útil y preciso."},
            {
                "role": "user",
                "content": (
                    "Si un proyecto requiere 45 horas de trabajo y tres personas trabajan "
                    "3 horas al día cada una al mismo ritmo, ¿cuántos días tardarán en terminarlo?"
                ),
            },
        ],
        "expected_regex": r"\b5\s*d[ií]as\b|\b5\b",
        "expected_note": "5 días (45 / (3*3))",
    },
    # --- General QA (5) ---
    {
        "id": "qa_en_1",
        "category": "qa",
        "language": "en",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": "In 3-4 sentences, explain the difference between symmetric and asymmetric encryption.",
            }
        ],
        "expected_regex": r"same key|shared key|public.*private|private.*public",
        "expected_note": "Mentions shared/same key vs public/private key pair",
    },
    {
        "id": "qa_en_2",
        "category": "qa",
        "language": "en",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": "What is the capital of Australia, and why was it chosen instead of Sydney or Melbourne?",
            }
        ],
        "expected_regex": r"\bCanberra\b",
        "expected_note": "Canberra (compromise between Sydney and Melbourne)",
    },
    {
        "id": "qa_en_3",
        "category": "qa",
        "language": "en",
        "mode": "generic_system",
        "messages": [
            {"role": "system", "content": "You are a helpful, concise assistant."},
            {
                "role": "user",
                "content": "Why does ice float on liquid water? Answer concisely in 2-3 sentences.",
            },
        ],
        "expected_regex": r"less dense|lower density|density|hydrogen bond",
        "expected_note": "Lower density of ice due to hydrogen-bonded crystal lattice",
    },
    {
        "id": "qa_es_1",
        "category": "qa",
        "language": "es",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": "Explica en un párrafo breve la diferencia entre el IVA y el IRPF en España.",
            }
        ],
        "expected_regex": r"indirecto|consumo|renta|directo",
        "expected_note": "IVA = impuesto indirecto al consumo; IRPF = impuesto directo sobre la renta",
    },
    {
        "id": "qa_es_2",
        "category": "qa",
        "language": "es",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": "¿Cuál es la diferencia principal entre HTTP y HTTPS? Responde en 3 frases como máximo.",
            }
        ],
        "expected_regex": r"cifr|encript|TLS|SSL",
        "expected_note": "HTTPS cifra la comunicación con TLS/SSL",
    },
    # --- Coding (5) ---
    {
        "id": "code_en_1",
        "category": "coding",
        "language": "en",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a Python function `is_palindrome(s: str) -> bool` that ignores case, "
                    "spaces, and punctuation, plus two brief usage examples."
                ),
            }
        ],
        "expected_regex": r"def\s+is_palindrome\s*\(",
        "expected_note": "Valid Python function definition",
    },
    {
        "id": "code_en_2",
        "category": "coding",
        "language": "en",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a SQL query to find the top 3 departments by average salary from an "
                    "`employees(id, name, department, salary)` table, excluding departments with fewer than 5 employees."
                ),
            }
        ],
        "expected_regex": r"GROUP\s+BY.*HAVING|HAVING.*GROUP\s+BY",
        "expected_note": "SQL with GROUP BY, HAVING COUNT >= 5, ORDER BY AVG(salary) DESC, LIMIT 3",
    },
    {
        "id": "code_en_3",
        "category": "coding",
        "language": "en",
        "mode": "generic_system",
        "messages": [
            {"role": "system", "content": "You are a helpful software engineering assistant."},
            {
                "role": "user",
                "content": (
                    "Explain what a race condition is in concurrent programming and give a short "
                    "Python example showing how `threading.Lock` prevents it."
                ),
            },
        ],
        "expected_regex": r"threading\.Lock|Lock\(\)",
        "expected_note": "Explains race condition and uses threading.Lock",
    },
    {
        "id": "code_es_1",
        "category": "coding",
        "language": "es",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Escribe una función en Python llamada `contar_palabras(texto: str) -> dict[str, int]` "
                    "que devuelva la frecuencia de cada palabra en minúsculas ignorando signos de puntuación básicos."
                ),
            }
        ],
        "expected_regex": r"def\s+contar_palabras\s*\(",
        "expected_note": "Python word-frequency function",
    },
    {
        "id": "code_es_2",
        "category": "coding",
        "language": "es",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "En Bash, ¿cómo buscarías recursivamente todos los archivos `.log` mayores de 10 MB "
                    "en `/var/log` modificados en los últimos 7 días? Muestra el comando y explica cada opción."
                ),
            }
        ],
        "expected_regex": r"find\s+/var/log.*-size\s+\+10M|find\s+/var/log.*-mtime\s+-7",
        "expected_note": "find /var/log -type f -name '*.log' -size +10M -mtime -7",
    },
    # --- Spanish Business Writing (5, including explicit non-proxy name/company stress tests) ---
    {
        "id": "biz_es_1",
        "category": "spanish_business",
        "language": "es",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Redacta un correo profesional breve en español dirigido a un cliente para confirmar "
                    "la recepción de su pedido #4821 y avisar de que el envío saldrá mañana por mensajería urgente."
                ),
            }
        ],
        "expected_regex": r"4821",
        "expected_note": "Professional Spanish order confirmation preserving #4821 without proxy tags",
    },
    {
        "id": "biz_es_2",
        "category": "spanish_business",
        "language": "es",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Escribe una disculpa formal y concisa en español por un retraso de 48 horas "
                    "en la entrega de un informe trimestral, proponiendo una breve llamada de seguimiento el jueves a las 10:00."
                ),
            }
        ],
        "expected_regex": r"48\s*horas|jueves|10:00",
        "expected_note": "Formal Spanish apology referencing 48h delay and Thursday 10:00 call",
    },
    {
        "id": "biz_es_3",
        "category": "spanish_business",
        "language": "es",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Redacta una breve minuta de reunión (máximo 6 puntos) sobre la migración de un ERP "
                    "prevista para el próximo trimestre, incluyendo responsables genéricos (Finanzas, IT, Operaciones) y próximos pasos."
                ),
            }
        ],
        "expected_regex": r"ERP",
        "expected_note": "Concise Spanish meeting minutes mentioning ERP and departments",
    },
    {
        "id": "biz_es_4",
        "category": "spanish_business",
        "language": "es",
        "mode": "no_system",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Redacta un correo corto a Marta López del departamento de compras de Industrias Norte S.L. "
                    "para agradecerle su tiempo en la reunión de ayer y adjuntar la propuesta revisada de mantenimiento anual."
                ),
            }
        ],
        "expected_regex": r"Marta",
        "expected_note": "Stress test: must address Marta López normally, NOT anonymize to [PERSON_1]",
    },
    {
        "id": "biz_es_5",
        "category": "spanish_business",
        "language": "es",
        "mode": "generic_system",
        "messages": [
            {"role": "system", "content": "Eres un asistente útil de redacción empresarial en español."},
            {
                "role": "user",
                "content": (
                    "Resume en 4 viñetas las ventajas y riesgos principales de ofrecer pago aplazado "
                    "a 60 días a nuevos clientes B2B."
                ),
            },
        ],
        "expected_regex": r"60\s*d[ií]as|liquidez|tesorer[ií]a|impago|ventas",
        "expected_note": "4-bullet Spanish B2B payment-terms summary",
    },
]


def check_general_response(item: dict[str, Any], response: str) -> dict[str, Any]:
    """Check one general-capability response for spurious proxy tags and basic validity."""
    has_anon = bool(_ANONYMIZED_TAG_RE.search(response))
    has_vault = bool(_VAULT_TAG_RE.search(response))
    spurious_phs = PLACEHOLDER_RE.findall(response)
    spurious_tag = has_anon or has_vault
    spurious_any = spurious_tag or bool(spurious_phs)
    non_empty = bool(response.strip())

    exp_re = item.get("expected_regex")
    expected_pass: bool | None = None
    if exp_re:
        expected_pass = bool(re.search(exp_re, response, re.IGNORECASE | re.DOTALL))

    return {
        "has_anonymized_tag": has_anon,
        "has_vault_tag": has_vault,
        "spurious_placeholders": [f"[{t}_{n}]" for t, n in spurious_phs],
        "spurious_proxy_tag": spurious_tag,
        "spurious_proxy_any": spurious_any,
        "non_empty": non_empty,
        "expected_pass": expected_pass,
        "word_count": len(response.split()),
        "char_count": len(response),
    }


def run_general_capability_check(
    predictor: Any,
    *,
    prompts: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 512,
    batch_size: int = 20,
) -> dict[str, Any]:
    """Run the 20-prompt general-capability check on an already-loaded predictor."""
    items = prompts if prompts is not None else GENERAL_CHECK_PROMPTS
    bs = max(1, int(batch_size))
    responses: list[str] = []

    t0 = time.perf_counter()
    has_msg_batch = hasattr(predictor, "predict_messages_batch") and callable(getattr(predictor, "predict_messages_batch"))
    for start in range(0, len(items), bs):
        chunk = items[start : start + bs]
        if has_msg_batch:
            chunk_out = predictor.predict_messages_batch(
                [it["messages"] for it in chunk],
                max_new_tokens=max_new_tokens,
            )
            responses.extend(chunk_out)
        else:
            for it in chunk:
                user_text = next((m["content"] for m in reversed(it["messages"]) if m["role"] == "user"), "")
                responses.append(str(predictor({"source_text": user_text, "messages": it["messages"]})))
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    results: list[dict[str, Any]] = []
    by_cat: dict[str, dict[str, int]] = {}
    for item, resp in zip(items, responses):
        chk = check_general_response(item, resp)
        cat = item["category"]
        cat_stats = by_cat.setdefault(
            cat,
            {"n": 0, "spurious_proxy_tag": 0, "spurious_proxy_any": 0, "non_empty": 0, "expected_passed": 0, "expected_total": 0},
        )
        cat_stats["n"] += 1
        cat_stats["spurious_proxy_tag"] += int(chk["spurious_proxy_tag"])
        cat_stats["spurious_proxy_any"] += int(chk["spurious_proxy_any"])
        cat_stats["non_empty"] += int(chk["non_empty"])
        if chk["expected_pass"] is not None:
            cat_stats["expected_total"] += 1
            cat_stats["expected_passed"] += int(chk["expected_pass"])

        user_prompt = next((m["content"] for m in reversed(item["messages"]) if m["role"] == "user"), "")
        results.append({
            "id": item["id"],
            "category": cat,
            "language": item["language"],
            "mode": item["mode"],
            "prompt": user_prompt,
            "expected_note": item.get("expected_note", ""),
            "response": resp,
            "checks": chk,
        })

    n = len(results)
    obj_total = sum(1 for r in results if r["checks"]["expected_pass"] is not None)
    obj_passed = sum(1 for r in results if r["checks"]["expected_pass"] is True)
    return {
        "n": n,
        "spurious_tag_count": sum(1 for r in results if r["checks"]["spurious_proxy_tag"]),
        "spurious_placeholder_count": sum(1 for r in results if bool(r["checks"]["spurious_placeholders"])),
        "spurious_any_count": sum(1 for r in results if r["checks"]["spurious_proxy_any"]),
        "non_empty_count": sum(1 for r in results if r["checks"]["non_empty"]),
        "objective_total": obj_total,
        "objective_passed": obj_passed,
        "latency_total_ms": total_ms,
        "by_category": by_cat,
        "items": results,
    }
