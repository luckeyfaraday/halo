"""Generate disjoint synthetic cases for Round 2 residuals and evaluation."""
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

from datagen.build_grpo_prompts import _eval_exclusion_sets, _row_is_clean_against_eval
from datagen.doc import ProxyDocBuilder
from eval.contamination import _extract_row_entities, word_shingles
from eval.run import load_jsonl
from proxy.grounding import prepare_proxy_output
from proxy.parser import format_proxy_output, parse_proxy_output
from proxy.prompts import build_messages
from proxy.validators import make_cif, make_dni, make_nie
from reward.score_rollouts import round2_output_violations
from reward.scorer import score_proxy_output

BUCKETS = (
    "title_only", "shared_surname", "quoted_thread", "comma_inverted",
    "tax_id", "literal_escape", "postal_address", "non_pii",
)
ORIGINAL_EVAL = ("heldout-biz-es", "adversarial-nonpii", "fresh", "ood-unstructured-es-en")

_NAMES = {
    "train": (("Elena", "Clara", "Marta", "Irene", "Lucía", "Adela"),
              ("Jaime", "Diego", "Iker", "Hugo", "Marco", "Bruno"),
              ("Ribera", "Barrios", "Vidal", "Calvo", "Rivas", "Soler")),
    "evaluation": (("Inés", "Nuria", "Vera", "Lola", "Nerea", "Paula"),
                   ("Álvaro", "Iván", "Óscar", "Mateo", "Eric", "Jorge"),
                   ("Antúnez", "Escalante", "Montoro", "Valcárcel", "Pardal", "Novo")),
}


def build_case(bucket: str, index: int, split: str) -> dict:
    holdout = split == "evaluation"
    rng = random.Random((910000 if holdout else 710000) + 10_000 * BUCKETS.index(bucket) + index)
    given_a, given_b, surnames = _NAMES[split]
    surname = rng.choice(surnames)
    first, second = rng.choice(given_a), rng.choice(given_b)
    a, b = f"{first} {surname}", f"{second} {surname}"
    language = ("es", "en", "mixed")[index % 3]
    label_a, label_b = (("Sra.", "Sr.") if language != "en" else ("Ms.", "Mr."))
    marker = f"{'CHALLENGE' if holdout else 'TICKET'}-{BUCKETS.index(bucket):02d}-{index:04d}"
    def phrase(train_es: str, train_en: str, test_es: str, test_en: str) -> str:
        # Mixed documents keep Spanish person/ID conventions under English headers.
        return (test_es if language == "es" else test_en) if holdout else (
            train_es if language == "es" else train_en
        )

    doc = ProxyDocBuilder()
    if language == "mixed":
        doc.text(f"Ref {marker}: validar los datos indicados.\n")
    else:
        doc.text(phrase("Expediente ", "Ref ", "Ficha de verificación ", "Verification record "))
        doc.text(f"{marker}\n")
    if bucket == "title_only":
        title = f"{label_b} {surname}"
        doc.text(phrase("Saludo: ", "Salutation: ", "Destinatario citado: ", "Quoted recipient: "))
        doc.mention("owner", title, "PERSON")
        doc.text(phrase("\nResponder a ", "\nReply to ", "\nAplica a ", "\nApplies to ")).mention("owner", title)
    elif bucket == "shared_surname":
        doc.text(phrase("Firma A / firma B: ", "Signers A / B: ", "Titular y auditor: ", "Owner / auditor: "))
        doc.mention("owner", a, "PERSON").text(" / ").mention("auditor", b, "PERSON")
        doc.text(phrase("\nValidan: ", "\nValidated by: ", "\nAprueban: ", "\nApproval: "))
        doc.mention("auditor", f"{label_b} {surname}").text(" & ").mention("owner", f"{label_a} {surname}")
    elif bucket == "quoted_thread":
        doc.text(phrase("De: ", "From: ", ">> Reenviado por ", ">> Forwarded from ")).mention("sender", a, "PERSON")
        doc.text(phrase("\n> Respuesta de ", "\n> Answer by ", "\n> Firmado por ", "\n> Signed ")).mention("recipient", b, "PERSON")
        doc.text(phrase("\n> Para: ", "\n> To: ", "\n>> Destino: ", "\n>> For ")).mention("sender", f"{label_a} {surname}")
    elif bucket == "comma_inverted":
        name = f"{surname}, {second}"
        doc.text(phrase("Finiquito firmado por ", "Settlement approved by ", "Autoriza la nómina: ", "Payroll approver = "))
        doc.mention("approver", name, "PERSON")
        doc.text(phrase("\nCopia de firma: ", "\nCopied signature: ", "\nDiligencia: ", "\nSignature copy: ")).mention("approver", name)
    elif bucket == "tax_id":
        identifiers = [
            ("NIF", make_dni(rng.randint(10_000_000, 99_999_999))),
            ("NIE", make_nie(rng.choice("XYZ"), rng.randint(1_000_000, 9_999_999))),
            ("CIF", make_cif(rng.choice("AB"), f"{rng.randint(1_000_000, 9_999_999)}")),
        ]
        rng.shuffle(identifiers)
        for pos, (label, identifier) in enumerate(identifiers):
            doc.text(f"{label} = " if holdout else f"{label}: ").mention(f"id-{pos}", identifier, "TAX_ID").nl()
        doc.text(phrase("Ref. fiscal: ", "Tax reference: ", "DNI vinculado: ", "Related DNI: "))
        doc.mention("id-0", identifiers[0][1])
    elif bucket == "literal_escape":
        doc.text(phrase(r"Conservar \n y \t literales. Responsable: ", r"Preserve literal \n and \t. Reviewer: ",
                        r"Vista CSV: \n; ruta C:\stock\items; revisado por ", r"CSV preview: \n; path C:\stock\items; reviewed by "))
        doc.mention("person", a, "PERSON").text(r"\nSTATUS=OK")
    elif bucket == "postal_address":
        number = rng.randint(1, 150)
        addr = (f"Rúa dos Castros, {number} · 27001 Lugo" if holdout
                else f"Calle de los Tornos, {number} / 50003 Zaragoza")
        doc.text(phrase("Nota de abono, domicilio: ", "Credit-note address: ", "Destino facturado: ", "Billing destination ~ "))
        doc.mention("address", addr, "ADDRESS")
        doc.text(phrase("\nComprobar el abono.", "\nCheck the refund.", "\nSolo vale la etiqueta impresa.", "\nOnly the printed label applies."))
    else:
        doc.text(phrase(f"Parte {index}: AEAT · Ley 39/2015 · pedido ORD-{index:06d} · 18,50 EUR.",
                        f"Batch {index}: AEAT · Article 7 · order ORD-{index:06d} · EUR 18.50.",
                        f"Línea {index}: repuesto SKU-{index:06d}; conservar IVA enmascarado ***4612**.",
                        f"Line {index}: warehouse part SKU-{index:06d}; preserve masked VAT ***4612**."))
    row = doc.build(
        item_id=f"r2-{split}-{bucket}-{index:04d}", language=language, domain="business",
        template=f"r2_{bucket}", split=split, source="deterministic_round2_edge",
        generator_model="template", seed=index,
    )
    row["grpo_bucket"] = bucket
    return row


def _current_prompt(row: dict) -> dict:
    target = format_proxy_output(row["anonymized"], row["vault"], compact_vault=True)
    return {**row, "messages": build_messages(row["source_text"], target)}


def _verify_row(row: dict) -> None:
    target = row["messages"][-1]["content"]
    if not parse_proxy_output(target).is_valid:
        raise ValueError(f"{row['id']}: invalid gold vault")
    result = score_proxy_output(row["source_text"], target, row["mentions"], address_granularity="compound")
    violations = round2_output_violations(row["source_text"], target)
    if not result.clean_proxy or violations:
        raise ValueError(f"{row['id']}: gold target failed the privacy-proxy scorer ({violations})")


def build(data_dir: Path, output_dir: Path, *, prompts: int, holdout_per_bucket: int, retention: int = 500) -> dict:
    if retention < 0 or prompts - retention < len(BUCKETS) or holdout_per_bucket < 1:
        raise ValueError("Both splits must cover every bucket")
    eval_paths = [data_dir / f"{name}.jsonl" for name in ORIGINAL_EVAL]
    if any(not path.is_file() for path in eval_paths):
        raise FileNotFoundError("All four original evaluation datasets are required")
    base_exclusions = _eval_exclusion_sets(eval_paths)
    holdout = [_current_prompt(build_case(bucket, index, "evaluation"))
               for bucket in BUCKETS for index in range(holdout_per_bucket)]
    for row in holdout:
        _verify_row(row)
        if not _row_is_clean_against_eval(row, *base_exclusions):
            raise ValueError(f"{row['id']}: overlaps an original evaluation slice")

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = output_dir / "round2-challenge.jsonl"
    train_path = output_dir / "grpo_prompts_v2.jsonl"
    eval_shingles, hard_ids, persons, companies = base_exclusions
    for row in holdout:
        entities = _extract_row_entities(row)
        eval_shingles.update(word_shingles(row["source_text"], k=13))
        hard_ids.update(entities["hard_ids"])
        persons.update(entities["persons"])
        companies.update(entities["companies"])

    per_bucket, surplus = divmod(prompts - retention, len(BUCKETS))
    selected = []
    for order, bucket in enumerate(BUCKETS):
        target = per_bucket + (order < surplus)
        accepted = 0
        for index in range(target * 10):
            row = _current_prompt(build_case(bucket, index, "train"))
            if not _row_is_clean_against_eval(row, eval_shingles, hard_ids, persons, companies, strict_names=True):
                continue
            _verify_row(row)
            selected.append(row)
            accepted += 1
            if accepted == target:
                break
        if accepted != target:
            raise ValueError(f"{bucket}: found {accepted}/{target} clean training prompts")

    if retention:
        allowed = {"galerna_synthetic_biz_es", "galerna_synthetic_biz_en", "galerna_synthetic_nonpii_train"}
        candidates = [r for r in load_jsonl(data_dir / "grpo_prompts_v1.jsonl") if r.get("source") in allowed]
        random.Random(62303).shuffle(candidates)
        accepted = 0
        for row in candidates:
            if not _row_is_clean_against_eval(row, eval_shingles, hard_ids, persons, companies, strict_names=True):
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

    for path, rows in ((train_path, selected), (eval_path, holdout)):
        if len({r["id"] for r in rows}) != len(rows) or len({r["source_text"] for r in rows}) != len(rows):
            raise ValueError(f"{path.name}: duplicate IDs or documents")
        with path.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "train": dict(collections.Counter(r["grpo_bucket"] for r in selected)),
        "holdout": dict(collections.Counter(r["grpo_bucket"] for r in holdout)),
        "checks": ["gold schema and reward", "unique IDs and documents", "disjoint hard IDs and 13-word shingles", "strict training name exclusion"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=2500)
    parser.add_argument("--holdout-per-bucket", type=int, default=20)
    parser.add_argument("--retention", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(build(args.data_dir, args.output_dir, prompts=args.prompts,
                           holdout_per_bucket=args.holdout_per_bucket, retention=args.retention), indent=2))


if __name__ == "__main__":
    main()
