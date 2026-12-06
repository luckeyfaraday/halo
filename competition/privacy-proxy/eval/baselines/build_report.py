#!/usr/bin/env python3
"""Assemble the final comparison table and summary JSON under the current shipped proxy
(`guard_outbound` defaults: `enable_name_variants=True`, `enable_anti_merge=True`, GLiNER off).

Systems:
  - Base Ministral 3 8B (0-shot, 3 seeds, replayed)
  - Base Ministral 3 8B (5-shot, 1 seed, replayed)
  - Microsoft Presidio
  - GLiNER (standalone)
  - OpenMed privacy filter
  - Anonimizador (GLiNER + rules, real `privacy-filter` code & config)
  - Galerna Anon 1.0 8B (R5-s2, 3 seeds + messy-dev + private 30-text pack, replayed)

Writes:
  - `competition/privacy-proxy/results/robustness/baselines/comparison.json`
  - `competition/privacy-proxy/results/robustness/baselines/README.md`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.round2_review import ROUND5_SLICES

RESULTS_DIR = _ROOT / "results" / "robustness" / "baselines"
BEFORE_PATH = (Path.home() / "halo-comp/data/robustness-private/comparison_before_proxy_update.json")

SLICE_SHORT = {
    "heldout-biz-es": "biz-es",
    "adversarial-nonpii": "adv-0pii",
    "fresh": "fresh",
    "ood-unstructured-es-en": "ood",
    "round2-challenge": "r2-chal",
    "round3-challenge": "r3-chal",
    "round4-challenge": "r4-chal",
}


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _row_from_replayed(name: str, data: dict[str, Any]) -> dict[str, Any]:
    agg = data["aggregate"]
    by_sl = {sl: data["by_slice_mean_clean_pct"][sl]["mean"] for sl in ROUND5_SLICES}
    row: dict[str, Any] = {
        "system": name,
        "seeds": len(data.get("gen_seeds", [0])),
        "n_eval": data["n_per_seed"],
        "clean_proxy_rate_pct": agg["clean_proxy_rate_pct"]["mean"],
        "clean_proxy_rate_std": agg["clean_proxy_rate_pct"]["std"],
        "roundtrip_clean_rate_pct": agg["roundtrip_clean_rate_pct"]["mean"],
        "leaks_before_guard": agg["leaks_before_guard"]["mean"],
        "leaks_after_guard": agg["leaks_after_guard"]["mean"],
        "blocked": agg["blocked"]["mean"],
        "by_slice_clean_pct": by_sl,
        "messy_dev_clean_pct": None,
        "messy_dev_roundtrip_pct": None,
        "messy_dev_leaks_before": None,
        "messy_dev_leaks_after": None,
        "messy_dev_blocked": None,
        "linking_eval_pipeline": data.get("linking_eval_pipeline"),
        "private_pack_30_aggregate": data.get("private_pack_30_aggregate"),
    }
    messy = data.get("messy_dev")
    if messy is not None:
        if "aggregate" in messy:
            ma = messy["aggregate"]
            row["messy_dev_clean_pct"] = ma["clean_proxy_rate_pct"]["mean"]
            row["messy_dev_roundtrip_pct"] = ma["roundtrip_clean_rate_pct"]["mean"]
            row["messy_dev_leaks_before"] = ma["leaks_before_guard"]["mean"]
            row["messy_dev_leaks_after"] = ma["leaks_after_guard"]["mean"]
            row["messy_dev_blocked"] = ma["blocked"]["mean"]
        elif "overall" in messy:
            mo = messy["overall"]
            row["messy_dev_clean_pct"] = mo["clean_proxy_rate"]
            row["messy_dev_roundtrip_pct"] = mo["roundtrip_clean_rate"]
            row["messy_dev_leaks_before"] = float(mo["leaks_before_guard"])
            row["messy_dev_leaks_after"] = float(mo["leaks_after_guard"])
            row["messy_dev_blocked"] = float(mo["blocked"])
    return row


def _row_from_tool(name: str, data: dict[str, Any]) -> dict[str, Any]:
    ov = data["eval_1420"]["overall"]
    by_sl = {sl: data["eval_1420"]["by_slice"][sl]["clean_proxy_rate"] for sl in ROUND5_SLICES}
    md = data["messy_dev"]
    return {
        "system": name,
        "seeds": 1,
        "n_eval": ov["n"],
        "clean_proxy_rate_pct": ov["clean_proxy_rate"],
        "clean_proxy_rate_std": 0.0,
        "roundtrip_clean_rate_pct": ov["roundtrip_clean_rate"],
        "leaks_before_guard": float(ov["leaks_before_guard"]),
        "leaks_after_guard": float(ov["leaks_after_guard"]),
        "blocked": float(ov["blocked"]),
        "by_slice_clean_pct": by_sl,
        "messy_dev_clean_pct": md["clean_proxy_rate"],
        "messy_dev_roundtrip_pct": md["roundtrip_clean_rate"],
        "messy_dev_leaks_before": float(md["leaks_before_guard"]),
        "messy_dev_leaks_after": float(md["leaks_after_guard"]),
        "messy_dev_blocked": float(md["blocked"]),
        "linking_eval_raw": data["eval_1420"].get("linking_raw"),
        "linking_eval_pipeline": data["eval_1420"].get("linking_pipeline"),
        "linking_messy_raw": md.get("linking_raw"),
        "linking_messy_pipeline": md.get("linking_pipeline"),
        "private_pack_30_aggregate": data.get("private_pack_30_aggregate"),
    }


def _fmt_num(x: float | None, is_int_like: bool = False) -> str:
    if x is None:
        return "—"
    if is_int_like and abs(x - round(x)) < 1e-6:
        return str(int(round(x)))
    return f"{x:.1f}" if is_int_like else f"{x:.2f}%"


def _before_snapshot() -> list[dict[str, Any]]:
    if not BEFORE_PATH.is_file():
        return []
    old = _load(BEFORE_PATH)
    out = []
    for r in old.get("rows", []):
        pk = r.get("private_pack_30_aggregate") or r.get("jorge_30_aggregate")
        out.append({
            "system": r["system"],
            "eval_clean_proxy_rate_pct": r["clean_proxy_rate_pct"],
            "eval_roundtrip_clean_rate_pct": r["roundtrip_clean_rate_pct"],
            "eval_leaks_before": r["leaks_before_guard"],
            "eval_leaks_after": r["leaks_after_guard"],
            "eval_blocked": r["blocked"],
            "messy_dev_clean_pct": r.get("messy_dev_clean_pct"),
            "private_pack_covered_leaks": pk["covered_leaks"] if pk else None,
            "private_pack_roundtrip_clean": pk["roundtrip_clean"] if pk else None,
            "private_pack_split": pk["split_entities"] if pk else None,
            "private_pack_merged": pk["merged_entities"] if pk else None,
        })
    return out


def main() -> int:
    replayed = _load(RESULTS_DIR / "replayed_models.json")
    fewshot_ms = _load(RESULTS_DIR / "fewshot_summary.json")

    tool_specs = [
        ("Microsoft Presidio", "tool_presidio.json"),
        ("GLiNER (standalone)", "tool_gliner.json"),
        ("OpenMed privacy filter", "tool_openmed.json"),
        ("Anonimizador (GLiNER+rules)", "tool_anonimizador.json"),
    ]

    rows: list[dict[str, Any]] = [
        _row_from_replayed("Base Ministral 3 8B (0-shot, 3 seeds)", replayed["base_0shot"]),
        _row_from_replayed("Base Ministral 3 8B (5-shot, 1 seed)", replayed["base_5shot"]),
    ]
    for label, fname in tool_specs:
        p = RESULTS_DIR / fname
        if p.is_file():
            rows.append(_row_from_tool(label, _load(p)))
    rows.append(_row_from_replayed("Galerna Anon 1.0 8B (R5-s2)", replayed["galerna_anon"]))

    before_rows = _before_snapshot()

    summary = {
        "proxy_defaults": {"enable_name_variants": True, "enable_anti_merge": True, "gliner_fallback": False},
        "eval_n": 1420,
        "messy_dev_n": 120,
        "private_pack_n": 30,
        "slices": list(ROUND5_SLICES),
        "few_shot_example_ids": fewshot_ms.get("few_shot_example_ids", []),
        "rows": rows,
        "before_proxy_update": before_rows,
    }
    (RESULTS_DIR / "comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines: list[str] = []
    lines.append("# Baselines Comparison: Real PII Tools & 5-Shot Base vs. Galerna Anon 1.0 8B")
    lines.append("")
    lines.append("## Method")
    lines.append("- **Current shipped proxy (like-for-like):** Every system (base 0-shot, base 5-shot, all four real PII tools, and Galerna Anon 1.0 8B) is evaluated through the current shipped proxy (`prepare_proxy_output` + `guard_outbound` with defaults `enable_name_variants=True`, `enable_anti_merge=True`, GLiNER fallback off), `deanonymize` round-trip, and compound-granularity `score_cases` scorer.")
    lines.append("- **5-shot base (1 seed):** `mistralai/Ministral-3-8B-Instruct-2512-BF16` with 5 gold-verified training examples (`" + ", ".join(fewshot_ms.get("few_shot_example_ids", [])) + "`; zero overlap with any eval set), 1 seed (`0`), `T=0.2` (base 0-shot seed-to-seed spread was ±0.23 pp).")
    lines.append("- **Tools (deterministic, 1 run each):**")
    lines.append("  - **Microsoft Presidio** (`presidio-analyzer` 2.2.366, spaCy `es_core_news_md` + `en_core_web_sm`).")
    lines.append("  - **GLiNER (standalone)** (`urchade/gliner_multi_pii-v1`, 7 standard PII prompts, threshold 0.45, line-chunked).")
    lines.append("  - **OpenMed privacy filter** (`OpenMed/privacy-filter-multilingual`, Viterbi BIOES decoding, `o_bias=0.0`, no extra rules).")
    lines.append("  - **Anonimizador (GLiNER+rules)** (our production `privacy-filter` `Redactor(load_config())` with `default_config.yaml`: 25 Spanish+EN prompts, Spanish checksum/regex rules, merge, model filters, propagation).")
    lines.append("")
    lines.append("## Main Comparison Table (1,420 Eval Docs, 7 Slices)")
    lines.append("")
    slice_headers = " | ".join(SLICE_SHORT[s] for s in ROUND5_SLICES)
    lines.append(
        f"| System | Clean proxy | Round-trip clean | Leaks (before / after guard) | Blocked | {slice_headers} | messy-dev (120) |"
    )
    lines.append("|---|---:|---:|---:|---:|" + "---:|" * (len(ROUND5_SLICES) + 1))
    for r in rows:
        sl_cells = " | ".join(f"{r['by_slice_clean_pct'][s]:.1f}%" for s in ROUND5_SLICES)
        leaks_str = f"{_fmt_num(r['leaks_before_guard'], True)} / {_fmt_num(r['leaks_after_guard'], True)}"
        md_str = _fmt_num(r["messy_dev_clean_pct"]) if r["messy_dev_clean_pct"] is not None else "—"
        lines.append(
            f"| {r['system']} | {r['clean_proxy_rate_pct']:.2f}% | {r['roundtrip_clean_rate_pct']:.2f}% | "
            f"{leaks_str} | {_fmt_num(r['blocked'], True)} | {sl_cells} | {md_str} |"
        )

    lines.append("")
    lines.append("## Entity Linking Analysis (1,420 Eval Docs)")
    lines.append("")
    lines.append("Comparison of raw tool span deduplication (`raw`: exact string dedup only) vs. after our current shipped proxy (`pipeline`: `prepare_proxy_output` + `guard_outbound` with `enable_name_variants=True`, `enable_anti_merge=True`).")
    lines.append("")
    lines.append("| System | Mode | Mean coref recall | Collisions | Honorific+surname linked | Nickname/short linked | Shared surname kept separate |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        for mode_label, key in (("raw", "linking_eval_raw"), ("pipeline", "linking_eval_pipeline")):
            lk = r.get(key)
            if not lk:
                continue
            ov = lk.get("overall_coref")
            cr_str = f"{ov['mean_coref_recall_pct']:.2f}%" if ov else "—"
            col_str = str(ov["total_coref_collisions"]) if ov else "—"
            hon = lk["honorific_surname_linking"]
            nic = lk["nickname_short_form_linking"]
            shr = lk["shared_surname_separation"]
            lines.append(
                f"| {r['system']} | {mode_label} | {cr_str} | {col_str} | "
                f"{hon['linked']}/{hon['entities']} ({hon['rate_pct']:.1f}%) | "
                f"{nic['linked']}/{nic['entities']} ({nic['rate_pct']:.1f}%) | "
                f"{shr['kept_separate']}/{shr['pairs']} ({shr['rate_pct']:.1f}%, {shr['merged_collision']} merged) |"
            )

    lines.append("")
    lines.append("## Private Human-Written Stress Pack (30 Texts, Aggregate Only)")
    lines.append("")
    lines.append("| System | Blocked | Texts w/ covered leak | Covered leaks (inst. ORG) | Uncovered leaks | Round-trip clean | Over-masked | Multi-form split | Merged |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        pk = r.get("private_pack_30_aggregate")
        if not pk:
            continue
        lines.append(
            f"| {r['system']} | {pk['blocked']}/30 | {pk['texts_with_covered_leak']}/30 | "
            f"{pk['covered_leaks']} ({pk['covered_leaks_institutional_org']}) | "
            f"{pk['uncovered_leaks']} | {pk['roundtrip_clean']}/30 | {pk['over_masked_items']} | "
            f"{pk['split_entities']}/{pk['multi_form_entities']} | {pk['merged_entities']} |"
        )

    if before_rows:
        lines.append("")
        lines.append("## Note: Before the Proxy Update")
        lines.append("")
        lines.append("Earlier runs used the previous `guard_outbound` defaults (`enable_name_variants=False`, `enable_anti_merge=False`). Key changes after enabling `enable_name_variants=True` and tightened `enable_anti_merge=True`:")
        lines.append("")
        lines.append("| System | Eval clean (before → after) | Eval leaks after guard (before → after) | Private pack covered leaks (before → after) | Private pack split / merged (before → after) |")
        lines.append("|---|---:|---:|---:|---:|")
        after_by_sys = {r["system"]: r for r in rows}
        for b in before_rows:
            a = after_by_sys.get(b["system"])
            if not a:
                continue
            apk = a.get("private_pack_30_aggregate")
            pk_cov = f"{b['private_pack_covered_leaks']} → {apk['covered_leaks']}" if (b["private_pack_covered_leaks"] is not None and apk) else "—"
            pk_sm = (
                f"{b['private_pack_split']}/{b['private_pack_merged']} → {apk['split_entities']}/{apk['merged_entities']}"
                if (b["private_pack_split"] is not None and apk)
                else "—"
            )
            lines.append(
                f"| {b['system']} | {b['eval_clean_proxy_rate_pct']:.2f}% → {a['clean_proxy_rate_pct']:.2f}% | "
                f"{_fmt_num(b['eval_leaks_after'], True)} → {_fmt_num(a['leaks_after_guard'], True)} | "
                f"{pk_cov} | {pk_sm} |"
            )

    (RESULTS_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS_DIR / 'comparison.json'} and {RESULTS_DIR / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
