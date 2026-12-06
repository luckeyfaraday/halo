#!/usr/bin/env python3
"""Download and convert three external CC-BY-4.0 Spanish PII datasets to Galerna Anon eval JSONL.

Datasets:
  1. bigbio/meddocan (test split, 250 Spanish clinical records, BRAT format via Zenodo)
  2. joelito/mapa (Spanish portion, 9 EUR-LEX files / 1,209 sentences chunked into ~1,500-char passages)
  3. galerna/spanish-business-pii-bench (600 records: 300 text + 300 PDF-extracted Spanish business docs)

Outputs JSONL files to `~/halo-comp/data/external/` (outside the repo tree) plus
`mapping_stats.json` with exact mapped/unmapped label counts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from huggingface_hub import hf_hub_download
from proxy.names import fold
from proxy.prompts import canonical_proxy_type

MEDDOCAN_ZIP_URL = "https://zenodo.org/record/4279323/files/meddocan.zip?download=1"
DEFAULT_OUT_DIR = Path(os.environ.get("HALO_COMP_DATA", Path.home() / "halo-comp" / "data")) / "external"

# ---------------------------------------------------------------------------
# Explicit label mappings (documented in results/robustness/external/SUMMARY.md)
# ---------------------------------------------------------------------------

MEDDOCAN_DIRECT_MAP: dict[str, str] = {
    "NOMBRE_SUJETO_ASISTENCIA": "PERSON",
    "NOMBRE_PERSONAL_SANITARIO": "PERSON",
    "CALLE": "ADDRESS",
    "CORREO_ELECTRONICO": "EMAIL",
    "NUMERO_TELEFONO": "PHONE",
    "NUMERO_FAX": "PHONE",
    "ID_SUJETO_ASISTENCIA": "OTHER_ID",
    "ID_ASEGURAMIENTO": "NSS",
    "ID_TITULACION_PERSONAL_SANITARIO": "OTHER_ID",
    "ID_CONTACTO_ASISTENCIAL": "OTHER_ID",
    "HOSPITAL": "COMPANY",
    "INSTITUCION": "COMPANY",
    "CENTRO_SALUD": "COMPANY",
}

MEDDOCAN_UNMAPPED_REASONS: dict[str, str] = {
    "EDAD_SUJETO_ASISTENCIA": "Age is not in the Galerna Anon entity taxonomy.",
    "SEXO_SUJETO_ASISTENCIA": "Biological sex is not in the Galerna Anon entity taxonomy.",
    "PAIS": "Country names are not in the Galerna Anon entity taxonomy.",
    "FECHAS_NON_DOB": "Clinical visit/admission dates; proxy prompt explicitly preserves non-DOB dates.",
    "FAMILIARES_SUJETO_ASISTENCIA": "Mostly generic kinship nouns (madre, padres, familia; only 2 proper names).",
    "PROFESION": "Proxy prompt explicitly preserves job titles and professions.",
    "OTROS_SUJETO_ASISTENCIA": "Clinical/demographic descriptors (neonato, mestizo); not in taxonomy.",
}

_DOB_CONTEXT_RE = re.compile(r"(?:nacimiento|nacid[oa]|f\.\s*nac|fnac|fec\.\s*nac)", re.IGNORECASE)
_ZIP5_RE = re.compile(r"^\d{5}$")

BIZ_BENCH_MAP: dict[str, str] = {
    "PERSON": "PERSON",
    "ORG": "COMPANY",
    "NIF": "TAX_ID",
    "NIE": "TAX_ID",
    "CIF": "TAX_ID",
    "NSS": "NSS",
    "IBAN": "IBAN",
    "BANKACCOUNT": "BANKACCOUNT",
    "BIC": "BIC",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "ADDRESS": "ADDRESS",
    "ZIPCODE": "ZIPCODE",
    "CITY": "CITY",
    "STATE": "STATE",
    "PLATE": "PLATE",
    "URL": "URL",
    "IP": "IP",
    "DOB": "DOB",
}

MAPA_UNMAPPED_REASONS: dict[str, str] = {
    "DATE": "EU legal filing/judgment/citation dates; proxy prompt explicitly preserves non-DOB dates.",
    "AMOUNT": "Monetary amounts, percentages, and durations; proxy prompt explicitly preserves amounts.",
    "ADDRESS_COUNTRY": "Country names (e.g. Alemania, Austria) are not in the Galerna Anon taxonomy.",
    "ADDRESS_PLACE": "Public landmarks/institutions (lago Constanza, parque Prater); not personal addresses.",
    "PERSON_TITLE_OR_ROLE_ONLY": "Bare honorifics/roles (Sr., ABOGADO GENERAL) without a person name; prompt preserves roles.",
}


def _assign_entity_ids(mentions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign deterministic per-document entity_id grouping exact (canonical_type, folded_text) matches."""
    seen: dict[tuple[str, str], str] = {}
    out: list[dict[str, Any]] = []
    for m in sorted(mentions, key=lambda x: (int(x["start"]), int(x["end"]))):
        ctype = canonical_proxy_type(str(m["type"]))
        key = (ctype, fold(str(m["text"])).strip())
        if key not in seen:
            seen[key] = f"e{len(seen) + 1}"
        item = dict(m)
        item["entity_id"] = seen[key]
        out.append(item)
    return out


def _drop_overlaps(mentions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep non-overlapping spans, preferring longer spans on start ties."""
    ordered = sorted(mentions, key=lambda x: (int(x["start"]), -(int(x["end"]) - int(x["start"]))))
    kept: list[dict[str, Any]] = []
    last_end = -1
    for m in ordered:
        s, e = int(m["start"]), int(m["end"])
        if s < last_end or e <= s:
            continue
        kept.append(m)
        last_end = e
    return kept


# ---------------------------------------------------------------------------
# 1. MEDDOCAN (test split)
# ---------------------------------------------------------------------------

def convert_meddocan(out_path: Path) -> dict[str, Any]:
    mapped_counts: Counter[str] = Counter()
    mapped_pairs: Counter[str] = Counter()
    unmapped_counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = Path(tmpdir) / "meddocan.zip"
        print(f"[meddocan] Downloading {MEDDOCAN_ZIP_URL} ...", flush=True)
        urllib.request.urlretrieve(MEDDOCAN_ZIP_URL, zip_path)

        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            txt_files = sorted(n for n in names if "/test/brat/" in n and n.endswith(".txt"))
            for tf in txt_files:
                doc_id = Path(tf).stem
                text = zf.read(tf).decode("utf-8")
                af = tf[:-4] + ".ann"
                ann = zf.read(af).decode("utf-8") if af in names else ""

                mentions: list[dict[str, Any]] = []
                for line in ann.splitlines():
                    if not line.startswith("T"):
                        continue
                    parts = line.split("\t")
                    if len(parts) < 3:
                        continue
                    head = parts[1].split()
                    raw_lbl = head[0]
                    coords = parts[1][len(raw_lbl):].strip()
                    segs = [tuple(map(int, seg.split())) for seg in coords.split(";")]
                    s, e = segs[0][0], segs[-1][1]
                    span_text = text[s:e]

                    target: str | None = None
                    if raw_lbl in MEDDOCAN_DIRECT_MAP:
                        target = MEDDOCAN_DIRECT_MAP[raw_lbl]
                    elif raw_lbl == "TERRITORIO":
                        target = "ZIPCODE" if _ZIP5_RE.fullmatch(span_text.strip()) else "CITY"
                    elif raw_lbl == "FECHAS":
                        ctx = text[max(0, s - 45):s]
                        if _DOB_CONTEXT_RE.search(ctx):
                            target = "DOB"
                        else:
                            unmapped_counts["FECHAS_NON_DOB"] += 1
                            continue
                    else:
                        unmapped_counts[raw_lbl] += 1
                        continue

                    mapped_counts[target] += 1
                    mapped_pairs[f"{raw_lbl}->{target}"] += 1
                    mentions.append({
                        "start": s,
                        "end": e,
                        "text": span_text,
                        "type": target,
                        "source_label": raw_lbl,
                    })

                mentions = _assign_entity_ids(_drop_overlaps(mentions))
                for m in mentions:
                    assert text[m["start"]:m["end"]] == m["text"], f"Offset mismatch in {doc_id}"
                rows.append({
                    "id": doc_id,
                    "slice": "meddocan_test",
                    "source_text": text,
                    "mentions": mentions,
                })

    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "dataset": "bigbio/meddocan",
        "split": "test",
        "docs": len(rows),
        "mapped_mentions": sum(len(r["mentions"]) for r in rows),
        "mapped_by_target": dict(mapped_counts.most_common()),
        "mapped_pairs": dict(mapped_pairs.most_common()),
        "unmapped_counts": dict(unmapped_counts.most_common()),
        "unmapped_reasons": MEDDOCAN_UNMAPPED_REASONS,
    }


# ---------------------------------------------------------------------------
# 2. MAPA (Spanish portion, all splits: train + validation + test)
# ---------------------------------------------------------------------------

_NO_SPACE_BEFORE = frozenset({".", ",", ";", ":", "?", "!", ")", "]", "}", "%", "»", "”"})
_NO_SPACE_AFTER = frozenset({"(", "[", "{", "¿", "¡", "«", "“"})


def _detokenize_with_offsets(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Detokenize MAPA token list into natural Spanish text with exact char offsets per token."""
    parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    pos = 0
    prev_tok: str | None = None
    for tok in tokens:
        if prev_tok is not None:
            need_space = not (tok in _NO_SPACE_BEFORE or prev_tok in _NO_SPACE_AFTER)
            if need_space:
                parts.append(" ")
                pos += 1
        start = pos
        parts.append(tok)
        pos += len(tok)
        offsets.append((start, pos))
        prev_tok = tok
    return "".join(parts), offsets


def _extract_bio_spans(tags: list[str]) -> list[tuple[int, int, str]]:
    """Return list of (start_tok_idx, end_tok_idx_excl, label) from BIO tags."""
    spans: list[tuple[int, int, str]] = []
    i = 0
    n = len(tags)
    while i < n:
        tg = tags[i]
        if tg.startswith("B-"):
            lbl = tg[2:]
            j = i + 1
            while j < n and tags[j] == f"I-{lbl}":
                j += 1
            spans.append((i, j, lbl))
            i = j
        else:
            i += 1
    return spans


def convert_mapa_es(out_path: Path, max_passage_chars: int = 1500) -> dict[str, Any]:
    mapped_counts: Counter[str] = Counter()
    mapped_pairs: Counter[str] = Counter()
    unmapped_counts: Counter[str] = Counter()

    by_file: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for split_name in ("train", "validation", "test"):
        p = hf_hub_download("joelito/mapa", f"{split_name}.jsonl", repo_type="dataset")
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("language") == "es":
                    by_file[(split_name, str(r["file_name"]))].append(r)

    rows: list[dict[str, Any]] = []
    total_sentences = 0

    for (split_name, file_name), sent_rows in sorted(by_file.items()):
        sent_rows.sort(key=lambda x: int(x.get("sentence_number", 0)))
        total_sentences += len(sent_rows)

        # Convert each sentence to (text, mentions_relative)
        sent_items: list[tuple[str, list[dict[str, Any]], int]] = []
        for sr in sent_rows:
            toks = sr["tokens"]
            ctags = sr["coarse_grained"]
            ftags = sr["fine_grained"]
            stext, tok_offsets = _detokenize_with_offsets(toks)
            smentions: list[dict[str, Any]] = []

            coarse_spans = _extract_bio_spans(ctags)
            fine_spans = _extract_bio_spans(ftags)

            for ti, tj, clbl in coarse_spans:
                sub_fine = [ft[2:] for ft in ftags[ti:tj] if ft != "O"]
                sub_fine_set = set(sub_fine)
                char_s = tok_offsets[ti][0]
                char_e = tok_offsets[tj - 1][1]

                if clbl == "ORGANISATION":
                    mapped_counts["COMPANY"] += 1
                    mapped_pairs["ORGANISATION->COMPANY"] += 1
                    smentions.append({
                        "start": char_s,
                        "end": char_e,
                        "text": stext[char_s:char_e],
                        "type": "COMPANY",
                        "source_label": "ORGANISATION",
                    })
                elif clbl == "PERSON":
                    # Only map PERSON spans that contain an actual name/initial (not bare TITLE/ROLE like "Sr." or "ABOGADO GENERAL SR.")
                    if sub_fine_set and sub_fine_set.issubset({"TITLE", "ROLE", "PROFESSION"}):
                        unmapped_counts["PERSON_TITLE_OR_ROLE_ONLY"] += 1
                    else:
                        mapped_counts["PERSON"] += 1
                        mapped_pairs["PERSON->PERSON"] += 1
                        smentions.append({
                            "start": char_s,
                            "end": char_e,
                            "text": stext[char_s:char_e],
                            "type": "PERSON",
                            "source_label": "PERSON",
                        })
                elif clbl == "ADDRESS":
                    # Extract fine-grained CITY spans inside ADDRESS; leave COUNTRY / PLACE unmapped
                    city_sub = [(fi, fj) for fi, fj, fl in fine_spans if fl == "CITY" and fi >= ti and fj <= tj]
                    if city_sub:
                        for fi, fj in city_sub:
                            cs, ce = tok_offsets[fi][0], tok_offsets[fj - 1][1]
                            mapped_counts["CITY"] += 1
                            mapped_pairs["ADDRESS/CITY->CITY"] += 1
                            smentions.append({
                                "start": cs,
                                "end": ce,
                                "text": stext[cs:ce],
                                "type": "CITY",
                                "source_label": "ADDRESS/CITY",
                            })
                    # Count unmapped sub-labels inside ADDRESS
                    if "COUNTRY" in sub_fine_set:
                        unmapped_counts["ADDRESS_COUNTRY"] += 1
                    if "PLACE" in sub_fine_set:
                        unmapped_counts["ADDRESS_PLACE"] += 1
                elif clbl == "DATE":
                    unmapped_counts["DATE"] += 1
                elif clbl == "AMOUNT":
                    unmapped_counts["AMOUNT"] += 1
                else:
                    unmapped_counts[clbl] += 1

            sent_items.append((stext, smentions, int(sr.get("sentence_number", 0))))

        # Group consecutive sentences into contiguous passages up to max_passage_chars
        cur_texts: list[str] = []
        cur_mentions: list[dict[str, Any]] = []
        cur_len = 0
        passage_idx = 0
        start_sent = sent_items[0][2] if sent_items else 0

        def _flush(end_sent: int) -> None:
            nonlocal cur_texts, cur_mentions, cur_len, passage_idx
            if not cur_texts:
                return
            full_text = "\n".join(cur_texts)
            mentions_clean = _assign_entity_ids(_drop_overlaps(cur_mentions))
            for m in mentions_clean:
                assert full_text[m["start"]:m["end"]] == m["text"], f"MAPA offset mismatch in {file_name}"
            rows.append({
                "id": f"mapa-es-{split_name}-{file_name}-p{passage_idx:03d}",
                "slice": "mapa_es",
                "mapa_split": split_name,
                "file_name": file_name,
                "sent_range": [start_sent, end_sent],
                "source_text": full_text,
                "mentions": mentions_clean,
            })
            passage_idx += 1
            cur_texts = []
            cur_mentions = []
            cur_len = 0

        for stext, smentions, snum in sent_items:
            add_len = len(stext) + (1 if cur_texts else 0)
            if cur_texts and cur_len + add_len > max_passage_chars:
                _flush(snum - 1)
                start_sent = snum
            offset = cur_len + (1 if cur_texts else 0)
            cur_texts.append(stext)
            for m in smentions:
                shifted = dict(m)
                shifted["start"] = m["start"] + offset
                shifted["end"] = m["end"] + offset
                cur_mentions.append(shifted)
            cur_len = offset + len(stext)
        if cur_texts:
            _flush(sent_items[-1][2])

    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "dataset": "joelito/mapa",
        "split": "es (train+validation+test, 9 EUR-LEX files)",
        "sentences": total_sentences,
        "docs": len(rows),
        "mapped_mentions": sum(len(r["mentions"]) for r in rows),
        "mapped_by_target": dict(mapped_counts.most_common()),
        "mapped_pairs": dict(mapped_pairs.most_common()),
        "unmapped_counts": dict(unmapped_counts.most_common()),
        "unmapped_reasons": MAPA_UNMAPPED_REASONS,
    }


# ---------------------------------------------------------------------------
# 3. galerna/spanish-business-pii-bench
# ---------------------------------------------------------------------------

def convert_biz_bench(out_path: Path) -> dict[str, Any]:
    mapped_counts: Counter[str] = Counter()
    mapped_pairs: Counter[str] = Counter()
    unmapped_counts: Counter[str] = Counter()

    p = hf_hub_download("galerna/spanish-business-pii-bench", "data/test.jsonl", repo_type="dataset")
    rows: list[dict[str, Any]] = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            text = str(r["text"])
            mentions: list[dict[str, Any]] = []
            for sp in r.get("spans", []):
                raw_lbl = str(sp["label"])
                s, e = int(sp["start"]), int(sp["end"])
                if raw_lbl not in BIZ_BENCH_MAP:
                    unmapped_counts[raw_lbl] += 1
                    continue
                target = BIZ_BENCH_MAP[raw_lbl]
                mapped_counts[target] += 1
                mapped_pairs[f"{raw_lbl}->{target}"] += 1
                mentions.append({
                    "start": s,
                    "end": e,
                    "text": text[s:e],
                    "type": target,
                    "source_label": raw_lbl,
                })
            mentions = _assign_entity_ids(_drop_overlaps(mentions))
            for m in mentions:
                assert text[m["start"]:m["end"]] == m["text"], f"BizBench offset mismatch in {r['id']}"
            rows.append({
                "id": str(r["id"]),
                "slice": "spanish_business_pii_bench",
                "doc_id": str(r.get("doc_id", "")),
                "doc_type": str(r.get("doc_type", "")),
                "view": str(r.get("view", "")),
                "source_text": text,
                "mentions": mentions,
            })

    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "dataset": "galerna/spanish-business-pii-bench",
        "split": "test (300 text + 300 pdf)",
        "docs": len(rows),
        "mapped_mentions": sum(len(r["mentions"]) for r in rows),
        "mapped_by_target": dict(mapped_counts.most_common()),
        "mapped_pairs": dict(mapped_pairs.most_common()),
        "unmapped_counts": dict(unmapped_counts.most_common()),
        "unmapped_reasons": {},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert external Spanish PII datasets to Galerna Anon eval JSONL.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "meddocan_test": convert_meddocan(args.out_dir / "meddocan_test.jsonl"),
        "mapa_es": convert_mapa_es(args.out_dir / "mapa_es.jsonl"),
        "spanish_business_pii_bench": convert_biz_bench(args.out_dir / "spanish_business_pii_bench.jsonl"),
    }
    stats_path = args.out_dir / "mapping_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
