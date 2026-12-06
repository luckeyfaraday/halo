#!/usr/bin/env python3
"""One-command offline & round-trip evaluation harness for Local Round-Trip Privacy Proxy.

Runs inside the public Halo 1.3.0 container (`hopper-1.3.0` / `blackwell-1.3.0`)
with plain `transformers` by default (zero extra installs, zero API keys required):

    python3 competition/privacy-proxy/eval/run.py --model <hub_id> --data-seed 0 --gen-seed 0

Hardening (post-audit H1-H4):
- H1: Frontier calls pass `json_mode=False` (no OpenAI 400 / JSON-forced replies),
  catch per-item API errors gracefully, and block leaked outbound prompts on live APIs.
- H2: `TransformersPredictor` tokenizes chat-templated prompts with `add_special_tokens=False`
  so Ministral 3 receives exactly one BOS token (matching Halo 1.3.0 `chat_render.py`).
- H3: Left-padded batched generation (`--batch-size`, default 8) for `transformers` and `vllm`.
- H4: Separates `--data-seed` (matching `build_sets.py` offsets) from `--gen-seed` /
  `--gen-seeds` (multi-seed stability over the exact same item IDs), and evaluates all
  3 offline slices (`heldout-biz-es,adversarial-nonpii,fresh`) by default.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datagen.templates import generate_split
from eval.gen_fresh import generate_fresh
from proxy.deanonymizer import deanonymize
from proxy.grounding import prepare_proxy_output
from proxy.parser import extract_placeholders, format_proxy_output, parse_proxy_output
from proxy.prompts import PRIVACY_PROXY_SYSTEM_PROMPT, build_messages, canonical_proxy_type
from proxy.validators import EMAIL_RE as _EMAIL_RE, PHONE_RE as _PHONE_RE, compact, scan_structured_ids
from reward.scorer import RewardBreakdown, score_proxy_output

# Matches datagen/build_sets.py split seed offsets so on-the-fly eval matches built JSONLs.
SPLIT_SEED_OFFSETS: dict[str, int] = {
    "train": 0,
    "heldout-biz-es": 1000,
    "adversarial-nonpii": 2000,
    "fresh": 3000,
}

DEFAULT_SLICES = "heldout-biz-es,adversarial-nonpii,fresh"


# ---------------------------------------------------------------------------
# Prompt rendering & tokenization helpers (H2: exact single-BOS guarantee)
# ---------------------------------------------------------------------------

def render_messages_for_eval(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Render arbitrary chat messages with the model's chat template (no double BOS when paired with add_special_tokens=False)."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def render_prompt_for_eval(tokenizer: Any, source_text: str) -> str:
    """Render chat messages with the fixed date-free system prompt."""
    messages = build_messages(source_text, system_prompt=PRIVACY_PROXY_SYSTEM_PROMPT)
    return render_messages_for_eval(tokenizer, messages)


def tokenize_prompts_batch(tokenizer: Any, prompts: list[str]) -> dict[str, Any]:
    """Left-padded batch tokenization with `add_special_tokens=False` to avoid double BOS."""
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )


# ---------------------------------------------------------------------------
# Baseline predictors (mock, regex, optional presidio / gliner)
# ---------------------------------------------------------------------------

_DOB_LABELED_RE = re.compile(
    r"(?:Fecha de nacimiento|Fecha nacimiento|DOB)\s*:\s*(\d{2}[/\-]\d{2}[/\-]\d{4}|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_PLATE_LABELED_RE = re.compile(
    r"matr[ií]cula\s+(\d{4}[\s\-]?[BCDFGHJKLMNPRSTVWXYZ]{3})\b",
    re.IGNORECASE,
)
_HONORIFIC_NAME_RE = re.compile(
    r"\b(?:el\s+Sr\.|la\s+Sra\.|Sr\.|Sra\.|D\.|Dña\.|Mr\.|Ms\.|Mrs\.)\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)?\b"
)


def _spans_to_proxy_output(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Convert raw `(start, end, entity_type)` spans into canonical `<anonymized>` + `<vault>`."""
    ordered = sorted(spans, key=lambda x: (x[0], -(x[1] - x[0])))
    kept: list[tuple[int, int, str]] = []
    last_end = 0
    for s, e, etype in ordered:
        if s >= last_end and e > s:
            kept.append((s, e, canonical_proxy_type(etype)))
            last_end = e

    key_to_ph: dict[tuple[str, str], str] = {}
    type_counts: dict[str, int] = {}
    vault: dict[str, dict[str, Any]] = {}
    out_parts: list[str] = []
    pos = 0

    for s, e, etype in kept:
        out_parts.append(text[pos:s])
        raw_val = text[s:e]
        dedup_key = (
            etype,
            raw_val if etype == "TAX_ID" else (
                raw_val.strip().lower() if etype in ("PERSON", "COMPANY", "EMAIL", "ADDRESS")
                else compact(raw_val)
            ),
        )
        if dedup_key not in key_to_ph:
            idx = type_counts.get(etype, 0) + 1
            type_counts[etype] = idx
            ph = f"[{etype}_{idx}]"
            key_to_ph[dedup_key] = ph
            vault[ph] = {"canonical": raw_val, "aliases": [raw_val], "type": etype}
        else:
            ph = key_to_ph[dedup_key]
            if raw_val not in vault[ph]["aliases"]:
                vault[ph]["aliases"].append(raw_val)
        out_parts.append(ph)
        pos = e

    out_parts.append(text[pos:])
    return format_proxy_output("".join(out_parts), vault)


def predict_mock(row: dict[str, Any]) -> str:
    """Oracle mock baseline returning the gold `<anonymized>` + `<vault>` target."""
    return format_proxy_output(row["anonymized"], row["vault"])


def predict_regex(row: dict[str, Any]) -> str:
    """Deterministic regex + check-digit baseline (no ML model required)."""
    text = row["source_text"]
    spans: list[tuple[int, int, str]] = []

    for hit in scan_structured_ids(text):
        spans.append((hit.start, hit.end, hit.id_type))
    for m in _EMAIL_RE.finditer(text):
        spans.append((m.start(), m.end(), "EMAIL"))
    for m in _DOB_LABELED_RE.finditer(text):
        spans.append((m.start(1), m.end(1), "DOB"))
    for m in _PLATE_LABELED_RE.finditer(text):
        spans.append((m.start(1), m.end(1), "PLATE"))
    for m in _PHONE_RE.finditer(text):
        raw = m.group(0).strip()
        if len(re.sub(r"\D", "", raw)) >= 9:
            spans.append((m.start(), m.end(), "PHONE"))
    for m in _HONORIFIC_NAME_RE.finditer(text):
        spans.append((m.start(), m.end(), "PERSON"))

    return _spans_to_proxy_output(text, spans)


def _chunk_text_by_lines(text: str, limit: int = 900, max_words: int | None = None) -> list[tuple[int, str]]:
    """Split text into line-aligned chunks that fit within `limit` chars and optional `max_words`."""
    chunks: list[tuple[int, str]] = []
    start, cur = 0, 0
    for line in text.splitlines(keepends=True):
        if cur - start + len(line) > limit and cur > start:
            chunks.append((start, text[start:cur]))
            start = cur
        cur += len(line)
        while cur - start > limit:
            chunks.append((start, text[start : start + limit]))
            start += limit
    if cur > start:
        chunks.append((start, text[start:cur]))

    if not max_words:
        return [(o, c) for o, c in chunks if c.strip()]

    fitted: list[tuple[int, str]] = []
    stack = list(reversed(chunks))
    while stack:
        off, piece = stack.pop()
        if not piece.strip():
            continue
        if len(piece) >= 2 and len(piece.split()) > max_words:
            mid = len(piece) // 2
            cut = max(piece.rfind("\n", 0, mid), piece.rfind(" ", 0, mid)) + 1 or mid
            stack.append((off + cut, piece[cut:]))
            stack.append((off, piece[:cut]))
        else:
            fitted.append((off, piece))
    return fitted


class PresidioBaseline:
    """Optional Microsoft Presidio adapter (only active if `presidio_analyzer` is installed)."""

    _LABEL_MAP = {
        "PERSON": "PERSON",
        "ORGANIZATION": "COMPANY",
        "EMAIL_ADDRESS": "EMAIL",
        "PHONE_NUMBER": "PHONE",
        "IBAN_CODE": "IBAN",
        "CREDIT_CARD": "CARD",
        "US_SSN": "SSN",
        "ES_NIF": "NIF",
        "ES_NIE": "NIE",
        "LOCATION": "CITY",
        "IP_ADDRESS": "IP",
        "URL": "URL",
    }

    def __init__(
        self,
        es_model: str = "es_core_news_md",
        en_model: str = "en_core_web_sm",
    ) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore
            from presidio_analyzer.nlp_engine import NlpEngineProvider  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Presidio baseline requested but `presidio_analyzer` is not installed. "
                "Use `--baseline regex` or install `presidio-analyzer`."
            ) from exc

        models: list[dict[str, str]] = []
        supported: list[str] = []
        import importlib

        for lang, mod_name in (("es", es_model), ("en", en_model)):
            try:
                importlib.import_module(mod_name)
                models.append({"lang_code": lang, "model_name": mod_name})
                supported.append(lang)
            except ImportError:
                continue

        if models:
            provider = NlpEngineProvider(
                nlp_configuration={"nlp_engine_name": "spacy", "models": models}
            )
            nlp_engine = provider.create_engine()
            self._engine = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=supported)
            self._supported_languages = set(supported)
        else:
            self._engine = AnalyzerEngine()
            self._supported_languages = {"en"}
        self.models = models

    def detect_spans(self, row: dict[str, Any]) -> list[tuple[int, int, str]]:
        text = row["source_text"]
        lang = "en" if row.get("language") == "en" else "es"
        if lang not in self._supported_languages:
            lang = next(iter(self._supported_languages))
        try:
            results = self._engine.analyze(text=text, language=lang)
        except Exception:
            fallback = "en" if "en" in self._supported_languages else next(iter(self._supported_languages))
            results = self._engine.analyze(text=text, language=fallback)
        return [
            (int(r.start), int(r.end), self._LABEL_MAP[r.entity_type])
            for r in results
            if r.entity_type in self._LABEL_MAP
        ]

    def __call__(self, row: dict[str, Any]) -> str:
        return _spans_to_proxy_output(row["source_text"], self.detect_spans(row))


class GLiNERBaseline:
    """Optional standalone GLiNER adapter (only active if `gliner` is installed)."""

    _LABELS = ["person", "organization", "email", "phone number", "address", "iban", "tax id"]
    _LABEL_MAP = {
        "person": "PERSON",
        "organization": "COMPANY",
        "email": "EMAIL",
        "phone number": "PHONE",
        "address": "ADDRESS",
        "iban": "IBAN",
        "tax id": "NIF",
    }

    def __init__(
        self,
        model_name: str = "urchade/gliner_multi_pii-v1",
        *,
        threshold: float = 0.45,
        chunk_chars: int = 900,
        local_files_only: bool = True,
        device: str | None = None,
    ) -> None:
        try:
            from gliner import GLiNER  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "GLiNER baseline requested but `gliner` is not installed. "
                "Use `--baseline regex` or install `gliner`."
            ) from exc
        import torch

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._model = GLiNER.from_pretrained(model_name, local_files_only=local_files_only, map_location=resolved_device)
        except Exception:
            self._model = GLiNER.from_pretrained(model_name, map_location=resolved_device)
        self._model.to(resolved_device)
        self._model.eval()
        self.threshold = float(threshold)
        self.chunk_chars = int(chunk_chars)
        self._max_words = getattr(getattr(self._model, "config", None), "max_len", 384)

    def detect_spans(self, row: dict[str, Any]) -> list[tuple[int, int, str]]:
        text = row["source_text"]
        spans: list[tuple[int, int, str]] = []
        for off, piece in _chunk_text_by_lines(text, self.chunk_chars, max_words=self._max_words):
            preds = self._model.predict_entities(piece, self._LABELS, threshold=self.threshold)
            for p in preds:
                spans.append((
                    off + int(p["start"]),
                    off + int(p["end"]),
                    self._LABEL_MAP.get(p["label"], "PERSON"),
                ))
        return spans

    def __call__(self, row: dict[str, Any]) -> str:
        return _spans_to_proxy_output(row["source_text"], self.detect_spans(row))


class OpenMedBaseline:
    """Standalone OpenMed privacy-filter-multilingual token-classification adapter (no extra rules)."""

    _LABEL_MAP = {
        "FIRSTNAME": "PERSON",
        "MIDDLENAME": "PERSON",
        "LASTNAME": "PERSON",
        "ORGANIZATION": "COMPANY",
        "COMPANY": "COMPANY",
        "EMAIL": "EMAIL",
        "PHONE": "PHONE",
        "IBAN": "IBAN",
        "BANKACCOUNT": "BANKACCOUNT",
        "BIC": "BIC",
        "CREDITCARD": "CARD",
        "SSN": "SSN",
        "STREET": "ADDRESS",
        "BUILDINGNUMBER": "ADDRESS",
        "SECONDARYADDRESS": "ADDRESS",
        "ZIPCODE": "ZIPCODE",
        "CITY": "CITY",
        "STATE": "STATE",
        "COUNTY": "CITY",
        "IPADDRESS": "IP",
        "URL": "URL",
        "VRM": "PLATE",
        "DATEOFBIRTH": "DOB",
    }

    def __init__(
        self,
        model_name: str = "OpenMed/privacy-filter-multilingual",
        *,
        privacy_filter_src: str | None = None,
        o_bias: float = 0.0,
        local_files_only: bool = True,
        dtype: str = "bfloat16",
        device: str | None = None,
    ) -> None:
        if privacy_filter_src is None:
            privacy_filter_src = os.environ.get(
                "PRIVACY_FILTER_SRC",
                str(Path.home() / "home_ai" / "projects" / "privacy-filter" / "src"),
            )
        if privacy_filter_src and Path(privacy_filter_src).is_dir() and privacy_filter_src not in sys.path:
            sys.path.insert(0, privacy_filter_src)
        import torch
        from privacy_filter.detectors.hf import HFTokenClassifier  # type: ignore

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._detector = HFTokenClassifier(
            name_or_path=model_name,
            local_files_only=local_files_only,
            device=resolved_device,
            dtype=dtype,
            o_bias=o_bias,
            decoding="viterbi",
            expand_to_words=True,
        )

    def detect_spans(self, row: dict[str, Any]) -> list[tuple[int, int, str]]:
        text = row["source_text"]
        raw = self._detector.detect(text)
        mapped: list[tuple[int, int, str]] = []
        for sp in raw:
            tgt = self._LABEL_MAP.get(sp.label)
            if tgt is not None:
                mapped.append((int(sp.start), int(sp.end), tgt))
        # Merge adjacent same-type spans (e.g. FIRSTNAME + LASTNAME, STREET + BUILDINGNUMBER)
        mapped.sort(key=lambda x: (x[0], x[1]))
        merged: list[tuple[int, int, str]] = []
        for s, e, lbl in mapped:
            if merged and merged[-1][2] == lbl and 0 <= s - merged[-1][1] <= 3:
                gap = text[merged[-1][1] : s]
                if gap and all(ch in " ,-\t" for ch in gap):
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e), lbl)
                    continue
            merged.append((s, e, lbl))
        return merged

    def __call__(self, row: dict[str, Any]) -> str:
        return _spans_to_proxy_output(row["source_text"], self.detect_spans(row))


class AnonimizadorBaseline:
    """Adapter wrapping our real Anonimizador (`privacy-filter`) GLiNER+rules pipeline and default config."""

    _LABEL_MAP = {
        "PERSON": "PERSON",
        "ORG": "COMPANY",
        "ADDRESS": "ADDRESS",
        "CITY": "CITY",
        "ZIPCODE": "ZIPCODE",
        "NIF": "NIF",
        "NIE": "NIE",
        "CIF": "CIF",
        "NSS": "NSS",
        "IBAN": "IBAN",
        "BANKACCOUNT": "BANKACCOUNT",
        "BIC": "BIC",
        "PHONE": "PHONE",
        "EMAIL": "EMAIL",
        "URL": "URL",
        "IP": "IP",
        "PLATE": "PLATE",
        "DOB": "DOB",
        "ID_NUMBER": "OTHER_ID",
        "CREDITCARD": "CARD",
        "CARD": "CARD",
        "PASSPORT": "PASSPORT",
        "STATE": "STATE",
    }

    def __init__(
        self,
        privacy_filter_src: str | None = None,
        config_path: str | None = None,
        *,
        device: str | None = None,
        local_files_only: bool | None = None,
    ) -> None:
        if privacy_filter_src is None:
            privacy_filter_src = os.environ.get(
                "PRIVACY_FILTER_SRC",
                str(Path.home() / "home_ai" / "projects" / "privacy-filter" / "src"),
            )
        if privacy_filter_src and Path(privacy_filter_src).is_dir() and privacy_filter_src not in sys.path:
            sys.path.insert(0, privacy_filter_src)
        from privacy_filter.config import load_config  # type: ignore
        from privacy_filter.pipeline import Redactor  # type: ignore

        self._cfg = load_config(config_path)
        if device is not None:
            self._cfg["model"]["device"] = device
        if local_files_only is not None:
            self._cfg["model"]["local_files_only"] = local_files_only
        self._redactor = Redactor(self._cfg)

    def detect_spans(self, row: dict[str, Any]) -> list[tuple[int, int, str]]:
        det = self._redactor.detect(row["source_text"])
        return [
            (int(sp.start), int(sp.end), self._LABEL_MAP.get(sp.label, sp.label))
            for sp in det.spans
        ]

    def __call__(self, row: dict[str, Any]) -> str:
        return _spans_to_proxy_output(row["source_text"], self.detect_spans(row))


# ---------------------------------------------------------------------------
# Model backends (`transformers` default with left-padded batching, optional `vllm`)
# ---------------------------------------------------------------------------

def is_peft_adapter_dir(model_id: str) -> bool:
    """Return True if `model_id` is a local PEFT adapter directory (adapter_config.json without config.json)."""
    p = Path(model_id)
    return p.is_dir() and (p / "adapter_config.json").is_file() and not (p / "config.json").is_file()


def load_and_merge_peft_adapter(
    base_model: Any,
    adapter_dir: str,
    torch_mod: Any,
    *,
    peft_model_cls: Any = None,
    get_peft_state_dict_fn: Any = None,
    load_saved_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> tuple[Any, int, int]:
    """Load a PEFT LoRA adapter onto `base_model`, verify every saved tensor matches, and merge into base weights.

    Follows Halo 1.3.0 `adapter_merge.py` safety checks: refuses unmatched/reshaped adapter keys and
    copies any tensor silently skipped by PEFT/transformers checkpoint key renames before merging.
    """
    if peft_model_cls is None or get_peft_state_dict_fn is None:
        from peft import PeftModel  # type: ignore
        from peft.utils import get_peft_model_state_dict  # type: ignore

        peft_model_cls = peft_model_cls or PeftModel
        get_peft_state_dict_fn = get_peft_state_dict_fn or get_peft_model_state_dict

    adapter_path = Path(adapter_dir)
    if load_saved_fn is not None:
        saved = load_saved_fn(adapter_path)
    else:
        st_path = adapter_path / "adapter_model.safetensors"
        bin_path = adapter_path / "adapter_model.bin"
        if st_path.is_file():
            from safetensors.torch import load_file  # type: ignore

            saved = load_file(str(st_path))
        elif bin_path.is_file():
            saved = torch_mod.load(str(bin_path), map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin found in {adapter_dir}")

    if not saved:
        raise RuntimeError(f"PEFT adapter {adapter_dir} contains 0 weight tensors.")

    peft_model = peft_model_cls.from_pretrained(base_model, adapter_dir)
    live = dict(peft_model.named_parameters(remove_duplicate=False))
    targets = get_peft_state_dict_fn(peft_model, state_dict=live, save_embedding_layers=True)

    unmatched = sorted(set(saved.keys()) - set(targets.keys()))
    reshaped = sorted(k for k in (set(saved.keys()) & set(targets.keys())) if saved[k].shape != targets[k].shape)
    if unmatched or reshaped:
        raise RuntimeError(
            f"PEFT adapter {adapter_dir} key/shape mismatch against {type(base_model).__name__}: "
            f"unmatched={len(unmatched)} ({unmatched[:3]}), reshaped={len(reshaped)} ({reshaped[:3]})"
        )

    copied = 0
    with torch_mod.no_grad():
        for k, tensor in saved.items():
            tgt = targets[k]
            src_t = tensor.to(device=tgt.device, dtype=tgt.dtype)
            if not torch_mod.equal(tgt, src_t):
                tgt.copy_(src_t)
                copied += 1

    merged = peft_model.merge_and_unload()
    print(
        f"[eval] Loaded & merged PEFT adapter {adapter_dir}: "
        f"{len(saved)} tensors verified ({copied} copied) -> {type(merged).__name__}",
        file=sys.stderr,
        flush=True,
    )
    return merged, len(saved), copied


class TransformersPredictor:
    """Plain `transformers` predictor compatible with Ministral 3 composite VLMs, causal LMs, and PEFT LoRA adapters.

    Uses left-padded batched generation and `add_special_tokens=False` to match Halo 1.3.0
    training prompt tokenization (exact single BOS).
    """

    def __init__(
        self,
        model_id: str,
        *,
        base_model_id: str | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        gen_seed: int = 0,
        device_map: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.set_seed(gen_seed)

        self.is_peft_adapter = is_peft_adapter_dir(model_id)
        self.adapter_tensor_count = 0
        self.adapter_copied_count = 0
        if self.is_peft_adapter:
            adapter_cfg = json.loads((Path(model_id) / "adapter_config.json").read_text(encoding="utf-8"))
            resolved_base = base_model_id or adapter_cfg.get("base_model_name_or_path")
            if not resolved_base:
                raise ValueError(
                    f"PEFT adapter {model_id} has no base_model_name_or_path in adapter_config.json; pass --base-model."
                )
            self.base_model_id = str(resolved_base)
            tok_source = (
                model_id
                if ((Path(model_id) / "tokenizer_config.json").is_file() or (Path(model_id) / "tokenizer.json").is_file())
                else self.base_model_id
            )
        else:
            self.base_model_id = base_model_id or model_id
            tok_source = model_id

        self.tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        cfg = AutoConfig.from_pretrained(self.base_model_id, trust_remote_code=False)
        model_type = getattr(cfg, "model_type", "")
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        cls = AutoModelForCausalLM
        if model_type in ("mistral3", "pixtral"):
            from transformers import AutoModelForImageTextToText

            cls = AutoModelForImageTextToText

        try:
            base_model = cls.from_pretrained(self.base_model_id, dtype=dtype, device_map=device_map)
        except TypeError:
            base_model = cls.from_pretrained(self.base_model_id, torch_dtype=dtype, device_map=device_map)

        if self.is_peft_adapter:
            self.model, self.adapter_tensor_count, self.adapter_copied_count = load_and_merge_peft_adapter(
                base_model, model_id, torch
            )
        else:
            self.model = base_model
        self.model.eval()
        self._bos_checked = False

    def set_seed(self, gen_seed: int) -> None:
        self._torch.manual_seed(gen_seed)
        if self._torch.cuda.is_available():
            self._torch.cuda.manual_seed_all(gen_seed)

    def merge_peft_adapter_inplace(self, adapter_dir: str) -> tuple[int, int]:
        """Merge a PEFT LoRA adapter in-place onto the already-loaded base model (1x load for paired eval)."""
        from transformers import AutoTokenizer

        if not is_peft_adapter_dir(adapter_dir):
            raise ValueError(f"Expected a PEFT adapter directory at {adapter_dir!r} (adapter_config.json without config.json).")
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

        adapter_path = Path(adapter_dir)
        if (adapter_path / "tokenizer_config.json").is_file() or (adapter_path / "tokenizer.json").is_file():
            tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=False)
            tok.padding_side = "left"
            if tok.pad_token_id is None and tok.eos_token_id is not None:
                tok.pad_token = tok.eos_token
            self.tokenizer = tok

        self.model, self.adapter_tensor_count, self.adapter_copied_count = load_and_merge_peft_adapter(
            self.model, adapter_dir, self._torch
        )
        self.model.eval()
        self.is_peft_adapter = True
        self._bos_checked = False
        return self.adapter_tensor_count, self.adapter_copied_count

    def predict_messages_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        max_new_tokens: int | None = None,
    ) -> list[str]:
        if not messages_list:
            return []
        prompts = [render_messages_for_eval(self.tokenizer, msgs) for msgs in messages_list]
        inputs = tokenize_prompts_batch(self.tokenizer, prompts)
        if not self._bos_checked and getattr(self.tokenizer, "bos_token_id", None) is not None:
            bos_id = int(self.tokenizer.bos_token_id)
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            first_seq = [int(t) for t in inputs["input_ids"][0].tolist() if pad_id is None or int(t) != int(pad_id)]
            bos_count = first_seq.count(bos_id)
            print(
                f"[eval] Single-BOS check on first prompt: len={len(first_seq)}, "
                f"bos_id={bos_id}, bos_count={bos_count}, first_3_ids={first_seq[:3]}",
                file=sys.stderr,
                flush=True,
            )
            self._bos_checked = True
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens) if max_new_tokens is not None else self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = 0.95
        else:
            gen_kwargs["do_sample"] = False

        with self._torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        gen_only = out_ids[:, input_len:]
        return self.tokenizer.batch_decode(gen_only, skip_special_tokens=True)

    def predict_raw_batch(self, rows: list[dict[str, Any]]) -> list[str]:
        messages = [build_messages(row["source_text"]) for row in rows]
        return self.predict_messages_batch(messages)

    def predict_batch(self, rows: list[dict[str, Any]]) -> list[str]:
        outputs = self.predict_raw_batch(rows)
        return [prepare_proxy_output(row["source_text"], output) for row, output in zip(rows, outputs)]

    def __call__(self, row: dict[str, Any]) -> str:
        return self.predict_batch([row])[0]


def build_vllm_token_prompts(tokenizer: Any, prompts: list[str]) -> list[dict[str, list[int]]]:
    """Tokenize chat-templated prompts with `add_special_tokens=False` to prevent vLLM double-BOS."""
    return [
        {"prompt_token_ids": tokenizer(p, add_special_tokens=False)["input_ids"]}
        for p in prompts
    ]


class VLLMPredictor:
    """Optional batched vLLM predictor for `vllm-0.32.0-1.3.0` containers.

    Tokenizes prompts with `add_special_tokens=False` and passes `TokensPrompt` /
    `prompt_token_ids` to `llm.generate` so Ministral 3 never receives a double BOS.
    """

    def __init__(
        self,
        model_id: str,
        *,
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        gen_seed: int = 0,
        config_format: str = "auto",
    ) -> None:
        from vllm import LLM, SamplingParams  # type: ignore
        try:
            from vllm.inputs import TokensPrompt  # type: ignore
        except ImportError:
            TokensPrompt = None  # type: ignore
        from transformers import AutoTokenizer

        self._SamplingParams = SamplingParams
        self._TokensPrompt = TokensPrompt
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.llm = LLM(model=model_id, config_format=config_format)
        self.set_seed(gen_seed)

    def set_seed(self, gen_seed: int) -> None:
        self.params = self._SamplingParams(
            temperature=self.temperature,
            top_p=0.95 if self.temperature > 0.0 else 1.0,
            max_tokens=self.max_new_tokens,
            seed=gen_seed,
        )

    def predict_messages_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        max_new_tokens: int | None = None,
    ) -> list[str]:
        if not messages_list:
            return []
        prompts = [render_messages_for_eval(self.tokenizer, msgs) for msgs in messages_list]
        tok_dicts = build_vllm_token_prompts(self.tokenizer, prompts)
        inputs = (
            [self._TokensPrompt(prompt_token_ids=d["prompt_token_ids"]) for d in tok_dicts]
            if self._TokensPrompt is not None
            else tok_dicts
        )
        params = self.params
        if max_new_tokens is not None and max_new_tokens != self.max_new_tokens:
            params = self._SamplingParams(
                temperature=self.temperature,
                top_p=0.95 if self.temperature > 0.0 else 1.0,
                max_tokens=int(max_new_tokens),
                seed=self.params.seed,
            )
        outputs = self.llm.generate(inputs, params)
        return [o.outputs[0].text for o in outputs]

    def predict_raw_batch(self, rows: list[dict[str, Any]]) -> list[str]:
        messages = [build_messages(row["source_text"]) for row in rows]
        return self.predict_messages_batch(messages)

    def predict_batch(self, rows: list[dict[str, Any]]) -> list[str]:
        outputs = self.predict_raw_batch(rows)
        return [prepare_proxy_output(row["source_text"], output) for row, output in zip(rows, outputs)]

    def __call__(self, row: dict[str, Any]) -> str:
        return self.predict_batch([row])[0]


# ---------------------------------------------------------------------------
# Frontier Round-Trip Utility Hook (H1: json_mode=False, error-safe, leak guard)
# ---------------------------------------------------------------------------

@dataclass
class FrontierRoundTripResult:
    frontier_reply: str
    restored_reply: str
    outbound_zero_leak: bool
    roundtrip_clean: bool
    stray_placeholders: list[str]
    unmapped_placeholders: list[str]
    restored_entity_count: int
    blocked_due_to_leak: bool = False
    error: str | None = None


def run_frontier_roundtrip(
    *,
    frontier: str,
    frontier_model: str | None,
    anonymized_prompt: str,
    vault: dict[str, dict[str, Any]],
    breakdown: RewardBreakdown,
    allow_leaked_outbound: bool = False,
) -> FrontierRoundTripResult:
    """Send ONLY the anonymized text to a frontier model (plain text, json_mode=False), then de-anonymize."""
    outbound_zero_leak = not breakdown.leaked_mentions and not breakdown.leaked_structured_ids

    if frontier == "mock":
        phs = extract_placeholders(anonymized_prompt)
        if not phs:
            frontier_reply = "Verified: no personal identifiers present; all amounts and legal clauses confirmed."
        else:
            refs = ", ".join(phs)
            frontier_reply = f"Acknowledged request regarding {refs}. Confirmed figures and next steps for {phs[0]}."
    else:
        if not outbound_zero_leak and not allow_leaked_outbound:
            return FrontierRoundTripResult(
                frontier_reply="",
                restored_reply="",
                outbound_zero_leak=False,
                roundtrip_clean=False,
                stray_placeholders=[],
                unmapped_placeholders=[],
                restored_entity_count=0,
                blocked_due_to_leak=True,
                error="blocked_leaked_outbound_prompt",
            )

        from datagen.generate_unstructured import PROVIDERS, call_openai_compatible

        if frontier not in PROVIDERS:
            raise ValueError(f"Unsupported --frontier provider {frontier!r}; expected mock or {sorted(PROVIDERS)}")
        prov = PROVIDERS[frontier]
        api_key = os.environ.get(prov.env_var, "").strip()
        if not api_key:
            raise RuntimeError(f"--frontier {frontier} requires {prov.env_var} in environment.")
        model = frontier_model or prov.default_model
        try:
            frontier_reply = call_openai_compatible(
                provider=prov,
                model=model,
                api_key=api_key,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer the user's request concisely in plain text. Preserve every [TYPE_N] "
                            "placeholder exactly as written without altering brackets or indices."
                        ),
                    },
                    {"role": "user", "content": anonymized_prompt},
                ],
                temperature=0.0,
                max_tokens=1024,
                json_mode=False,
            )
        except Exception as exc:
            return FrontierRoundTripResult(
                frontier_reply="",
                restored_reply="",
                outbound_zero_leak=outbound_zero_leak,
                roundtrip_clean=False,
                stray_placeholders=[],
                unmapped_placeholders=[],
                restored_entity_count=0,
                blocked_due_to_leak=False,
                error=f"frontier_api_error:{type(exc).__name__}:{exc}",
            )

    rt = deanonymize(frontier_reply, vault)
    return FrontierRoundTripResult(
        frontier_reply=frontier_reply,
        restored_reply=rt.text,
        outbound_zero_leak=outbound_zero_leak,
        roundtrip_clean=rt.clean,
        stray_placeholders=rt.stray_placeholders,
        unmapped_placeholders=rt.unmapped_placeholders,
        restored_entity_count=rt.replaced_count,
    )


# ---------------------------------------------------------------------------
# Slice loading & evaluation aggregation (H4: fixed --data-seed)
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_eval_slices(
    *,
    slices: list[str],
    data_seed: int,
    limit: int | None,
    dataset_dir: Path | None,
    input_jsonl: Path | None,
    ocr_rate: float = 0.25,
) -> dict[str, list[dict[str, Any]]]:
    """Load requested evaluation slices deterministically from `--data-seed` or disk."""
    if input_jsonl is not None:
        rows = load_jsonl(input_jsonl)
        if limit is not None:
            rows = rows[:limit]
        return {input_jsonl.stem: rows}

    default_sizes = {
        "heldout-biz-es": 250,
        "adversarial-nonpii": 150,
        "fresh": 300,
    }
    loaded: dict[str, list[dict[str, Any]]] = {}
    for sname in slices:
        if dataset_dir is not None and (dataset_dir / f"{sname}.jsonl").is_file():
            rows = load_jsonl(dataset_dir / f"{sname}.jsonl")
            if limit is not None:
                rows = rows[:limit]
            loaded[sname] = rows
            continue

        n = limit if limit is not None else default_sizes.get(sname, 100)
        slice_seed = data_seed + SPLIT_SEED_OFFSETS.get(sname, 0)
        if sname == "fresh":
            loaded[sname] = generate_fresh(n=n, seed=slice_seed, ocr_rate=ocr_rate)
        elif sname in ("heldout-biz-es", "adversarial-nonpii", "train"):
            loaded[sname] = generate_split(sname, n=n, seed=slice_seed, ocr_rate=ocr_rate)
        else:
            raise ValueError(f"Unknown slice {sname!r} and no {sname}.jsonl found in {dataset_dir}")
    return loaded


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}

    latencies = [r["latency_ms"] for r in records]
    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted)
    p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))
    p95 = lat_sorted[p95_idx]

    summary: dict[str, Any] = {
        "n": n,
        "mean_reward": round(sum(r["reward"]["total_reward"] for r in records) / n, 4),
        "clean_proxy_rate": round(sum(1 for r in records if r["reward"]["clean_proxy"]) / n, 4),
        "zero_leak_rate": round(
            sum(
                1
                for r in records
                if not r["reward"]["leaked_mentions"] and not r["reward"]["leaked_structured_ids"]
            )
            / n,
            4,
        ),
        "hard_id_leak_rate": round(
            sum(1 for r in records if r["reward"]["leaked_structured_ids"]) / n,
            4,
        ),
        "mean_leak_score": round(sum(r["reward"]["leak_score"] for r in records) / n, 4),
        "mean_coref_f1": round(sum(r["reward"]["coref_score"] for r in records) / n, 4),
        "mean_preservation": round(sum(r["reward"]["preservation_score"] for r in records) / n, 4),
        "mean_vault_score": round(sum(r["reward"]["vault_score"] for r in records) / n, 4),
        "mean_vault_binding": round(sum(r["reward"]["vault_binding_score"] for r in records) / n, 4),
        "vault_valid_rate": round(
            sum(
                1
                for r in records
                if r["reward"]["valid_xml"]
                and r["reward"]["valid_json"]
                and r["reward"]["is_bijection"]
                and not r["reward"]["parse_errors"]
            )
            / n,
            4,
        ),
        "roundtrip_clean_rate": round(sum(1 for r in records if r["reward"]["roundtrip_clean"]) / n, 4),
        "hard_gate_rate": round(sum(1 for r in records if r["reward"]["hard_gate_triggered"]) / n, 4),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
    }

    rt_recs = [r["frontier_roundtrip"] for r in records if r.get("frontier_roundtrip") is not None]
    if rt_recs:
        m = len(rt_recs)
        summary["frontier_roundtrip"] = {
            "n": m,
            "outbound_zero_leak_rate": round(sum(1 for x in rt_recs if x["outbound_zero_leak"]) / m, 4),
            "restored_clean_rate": round(sum(1 for x in rt_recs if x["roundtrip_clean"]) / m, 4),
            "blocked_due_to_leak_count": sum(1 for x in rt_recs if x.get("blocked_due_to_leak")),
            "error_count": sum(1 for x in rt_recs if x.get("error")),
            "avg_restored_entities": round(sum(x["restored_entity_count"] for x in rt_recs) / m, 2),
        }

    return summary


def evaluate(
    *,
    predictor: Callable[[dict[str, Any]], str],
    slices_data: dict[str, list[dict[str, Any]]],
    batch_size: int = 8,
    frontier: str | None = None,
    frontier_model: str | None = None,
    allow_leaked_outbound: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run batched predictor + deterministic 4-axis scorer (+ optional frontier round-trip)."""
    all_records: list[dict[str, Any]] = []
    per_slice: dict[str, Any] = {}
    predict_raw_batch = getattr(predictor, "predict_raw_batch", None)
    predict_batch = predict_raw_batch or getattr(predictor, "predict_batch", None)
    bs = max(1, int(batch_size))

    for sname, rows in slices_data.items():
        slice_records: list[dict[str, Any]] = []

        for start in range(0, len(rows), bs):
            chunk = rows[start : start + bs]
            if callable(predict_batch):
                t0 = time.perf_counter()
                outputs = predict_batch(chunk)
                batch_s = time.perf_counter() - t0
                per_item_ms = (batch_s * 1000.0) / max(len(chunk), 1)
                latencies = [per_item_ms] * len(chunk)
                print(
                    f"[eval] slice={sname} {min(start + len(chunk), len(rows))}/{len(rows)} "
                    f"({batch_s:.1f}s, {per_item_ms:.0f}ms/item)",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                outputs = []
                latencies = []
                for row in chunk:
                    t0 = time.perf_counter()
                    outputs.append(predictor(row))
                    latencies.append((time.perf_counter() - t0) * 1000.0)

            for row, raw_output, elapsed_ms in zip(chunk, outputs, latencies, strict=True):
                model_out = prepare_proxy_output(row["source_text"], raw_output)
                bd = score_proxy_output(row["source_text"], model_out, row["mentions"])
                rec: dict[str, Any] = {
                    "id": row["id"],
                    "slice": sname,
                    "template": row.get("template"),
                    "language": row.get("language"),
                    "ocr_noise": row.get("ocr_noise", False),
                    "latency_ms": round(elapsed_ms, 3),
                    "reward": bd.to_dict(),
                    "model_output": model_out,
                }
                if predict_raw_batch is not None:
                    from reward.score_rollouts import round2_output_violations
                    rec["raw_output_policy_violations"] = round2_output_violations(row["source_text"], raw_output)

                if frontier is not None:
                    parsed = parse_proxy_output(model_out)
                    if parsed.is_valid:
                        frt = run_frontier_roundtrip(
                            frontier=frontier,
                            frontier_model=frontier_model,
                            anonymized_prompt=parsed.anonymized,
                            vault=parsed.vault,
                            breakdown=bd,
                            allow_leaked_outbound=allow_leaked_outbound,
                        )
                        rec["frontier_roundtrip"] = {
                            "outbound_zero_leak": frt.outbound_zero_leak,
                            "roundtrip_clean": frt.roundtrip_clean,
                            "stray_placeholders": frt.stray_placeholders,
                            "unmapped_placeholders": frt.unmapped_placeholders,
                            "restored_entity_count": frt.restored_entity_count,
                            "blocked_due_to_leak": frt.blocked_due_to_leak,
                            "error": frt.error,
                            "restored_reply": frt.restored_reply,
                        }
                    else:
                        rec["frontier_roundtrip"] = {
                            "outbound_zero_leak": False,
                            "roundtrip_clean": False,
                            "stray_placeholders": [],
                            "unmapped_placeholders": [],
                            "restored_entity_count": 0,
                            "blocked_due_to_leak": False,
                            "error": "invalid_proxy_output",
                            "restored_reply": "",
                        }

                slice_records.append(rec)
                all_records.append(rec)

        per_slice[sname] = aggregate_metrics(slice_records)

    report = {
        "overall": aggregate_metrics(all_records),
        "slices": per_slice,
    }
    return report, all_records


def _build_predictor(args: argparse.Namespace, gen_seed: int) -> tuple[str, Callable[[dict[str, Any]], str]]:
    if args.baseline:
        if args.baseline == "mock":
            return "baseline:mock", predict_mock
        if args.baseline == "regex":
            return "baseline:regex", predict_regex
        if args.baseline == "presidio":
            return "baseline:presidio", PresidioBaseline()
        if args.baseline == "gliner":
            return "baseline:gliner", GLiNERBaseline()
        raise ValueError(f"Unknown baseline: {args.baseline}")

    if not args.model:
        raise ValueError("Specify either `--model <hub_id_or_path>` or `--baseline mock|regex|presidio|gliner`.")

    backend = args.backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401
            backend = "vllm"
        except ImportError:
            backend = "transformers"

    if backend == "transformers":
        return f"transformers:{args.model}", TransformersPredictor(
            args.model,
            base_model_id=getattr(args, "base_model", None),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            gen_seed=gen_seed,
        )
    if backend == "vllm":
        return f"vllm:{args.model}", VLLMPredictor(
            args.model,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            gen_seed=gen_seed,
            config_format=args.vllm_config_format,
        )
    raise ValueError(f"Unknown backend: {backend}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="One-command offline & round-trip evaluator for Local Round-Trip Privacy Proxy."
    )
    parser.add_argument("--model", type=str, default=None, help="HF model ID or local checkpoint / PEFT LoRA adapter path")
    parser.add_argument("--base-model", type=str, default=None, help="Optional base model override when --model is a PEFT LoRA adapter directory")
    parser.add_argument(
        "--backend",
        choices=("transformers", "vllm", "auto"),
        default="transformers",
        help="Inference backend (default: transformers inside Halo 1.3.0 image)",
    )
    parser.add_argument(
        "--vllm-config-format",
        choices=("auto", "mistral"),
        default="auto",
        help="Explicit vLLM config_format (use 'mistral' for Ministral 3 checkpoints with params.json)",
    )
    parser.add_argument(
        "--baseline",
        choices=("mock", "regex", "presidio", "gliner"),
        default=None,
        help="Run a non-LLM baseline instead of --model",
    )
    parser.add_argument(
        "--slices",
        type=str,
        default=DEFAULT_SLICES,
        help=f"Comma-separated slices or 'all' (default: {DEFAULT_SLICES})",
    )
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Optional dir with <slice>.jsonl files")
    parser.add_argument("--input-jsonl", type=Path, default=None, help="Optional single JSONL file to evaluate")
    parser.add_argument("--data-seed", "--seed", dest="data_seed", type=int, default=0, help="Fixed dataset seed matching build_sets.py (default: 0)")
    parser.add_argument("--gen-seed", "--sample-seed", dest="gen_seed", type=int, default=0, help="Generation RNG seed (never changes evaluated item IDs)")
    parser.add_argument("--gen-seeds", type=str, default=None, help="Optional comma-separated generation seeds (e.g. '0,1,2') for stability eval on identical items")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for left-padded generation (default: 8)")
    parser.add_argument("--limit", type=int, default=None, help="Max items per slice")
    parser.add_argument("--ocr-rate", type=float, default=0.25, help="OCR noise fraction for generated slices")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Max new tokens for LLM generation")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature (0.0 greedy; use e.g. 0.2 with --gen-seeds 0,1,2)")
    parser.add_argument(
        "--frontier",
        choices=("mock", "nebius", "mistral", "openrouter", "openai"),
        default=None,
        help="Optional end-to-end round-trip utility hook",
    )
    parser.add_argument("--frontier-model", type=str, default=None, help="Optional frontier model override")
    parser.add_argument("--allow-leaked-outbound", action="store_true", help="Allow sending leaked synthetic prompts to live frontier APIs")
    parser.add_argument("--output-json", type=Path, default=None, help="Write aggregate metrics JSON to path")
    parser.add_argument("--predictions-jsonl", type=Path, default=None, help="Write per-item predictions JSONL")
    parser.add_argument(
        "--compare-adapter",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter dir to merge in-place onto the loaded base --model for a paired eval pass",
    )
    parser.add_argument("--compare-output-json", type=Path, default=None, help="Aggregate metrics JSON path for --compare-adapter pass")
    parser.add_argument("--compare-predictions-jsonl", type=Path, default=None, help="Per-item predictions JSONL path for --compare-adapter pass")
    parser.add_argument(
        "--general-check-json",
        type=Path,
        default=None,
        help="Optional path to write 20-prompt general-capability sanity check JSON (reuses loaded model)",
    )
    parser.add_argument(
        "--general-check-max-new-tokens",
        type=int,
        default=512,
        help="Max new tokens for --general-check-json prompts (default: 512)",
    )
    args = parser.parse_args(argv)

    slice_list = [s.strip() for s in args.slices.split(",") if s.strip()]
    if slice_list == ["all"]:
        slice_list = ["heldout-biz-es", "adversarial-nonpii", "fresh"]

    gen_seeds = (
        [int(x.strip()) for x in args.gen_seeds.split(",") if x.strip()]
        if args.gen_seeds
        else [args.gen_seed]
    )

    slices_data = load_eval_slices(
        slices=slice_list,
        data_seed=args.data_seed,
        limit=args.limit,
        dataset_dir=args.dataset_dir,
        input_jsonl=args.input_jsonl,
        ocr_rate=args.ocr_rate,
    )
    evaluated_item_ids = {s: [r["id"] for r in rows] for s, rows in slices_data.items()}

    system_label, predictor = _build_predictor(args, gen_seeds[0])

    seed_reports: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    for gs in gen_seeds:
        if hasattr(predictor, "set_seed") and callable(getattr(predictor, "set_seed")):
            predictor.set_seed(gs)  # type: ignore[attr-defined]
        rep, recs = evaluate(
            predictor=predictor,
            slices_data=slices_data,
            batch_size=args.batch_size,
            frontier=args.frontier,
            frontier_model=args.frontier_model,
            allow_leaked_outbound=args.allow_leaked_outbound,
        )
        rep["gen_seed"] = gs
        seed_reports.append(rep)
        for rec in recs:
            rec["gen_seed"] = gs
            all_records.append(rec)

    if len(seed_reports) == 1:
        report = seed_reports[0]
    else:
        rewards = [r["overall"]["mean_reward"] for r in seed_reports]
        cleans = [r["overall"]["clean_proxy_rate"] for r in seed_reports]
        report = {
            "overall": {
                "n_per_seed": seed_reports[0]["overall"]["n"],
                "gen_seeds": gen_seeds,
                "mean_reward": round(statistics.mean(rewards), 4),
                "std_reward": round(statistics.stdev(rewards), 4) if len(rewards) > 1 else 0.0,
                "clean_proxy_rate": round(statistics.mean(cleans), 4),
                "std_clean_proxy_rate": round(statistics.stdev(cleans), 4) if len(cleans) > 1 else 0.0,
            },
            "by_gen_seed": seed_reports,
        }

    report["system"] = system_label
    report["data_seed"] = args.data_seed
    report["gen_seeds"] = gen_seeds
    report["temperature"] = args.temperature
    report["batch_size"] = args.batch_size
    report["frontier"] = args.frontier
    report["item_counts"] = {s: len(ids) for s, ids in evaluated_item_ids.items()}

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.predictions_jsonl is not None:
        args.predictions_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_jsonl.open("w", encoding="utf-8") as fh:
            for rec in all_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.compare_adapter:
        if not hasattr(predictor, "merge_peft_adapter_inplace"):
            raise RuntimeError("--compare-adapter requires the transformers predictor backend.")
        n_tensors, n_copied = predictor.merge_peft_adapter_inplace(args.compare_adapter)  # type: ignore[attr-defined]
        cmp_seed_reports: list[dict[str, Any]] = []
        cmp_all_records: list[dict[str, Any]] = []
        for gs in gen_seeds:
            if hasattr(predictor, "set_seed") and callable(getattr(predictor, "set_seed")):
                predictor.set_seed(gs)  # type: ignore[attr-defined]
            rep_c, recs_c = evaluate(
                predictor=predictor,
                slices_data=slices_data,
                batch_size=args.batch_size,
                frontier=args.frontier,
                frontier_model=args.frontier_model,
                allow_leaked_outbound=args.allow_leaked_outbound,
            )
            rep_c["gen_seed"] = gs
            cmp_seed_reports.append(rep_c)
            for rec in recs_c:
                rec["gen_seed"] = gs
                cmp_all_records.append(rec)

        if len(cmp_seed_reports) == 1:
            cmp_report = cmp_seed_reports[0]
        else:
            rewards_c = [r["overall"]["mean_reward"] for r in cmp_seed_reports]
            cleans_c = [r["overall"]["clean_proxy_rate"] for r in cmp_seed_reports]
            cmp_report = {
                "overall": {
                    "n_per_seed": cmp_seed_reports[0]["overall"]["n"],
                    "gen_seeds": gen_seeds,
                    "mean_reward": round(statistics.mean(rewards_c), 4),
                    "std_reward": round(statistics.stdev(rewards_c), 4) if len(rewards_c) > 1 else 0.0,
                    "clean_proxy_rate": round(statistics.mean(cleans_c), 4),
                    "std_clean_proxy_rate": round(statistics.stdev(cleans_c), 4) if len(cleans_c) > 1 else 0.0,
                },
                "by_gen_seed": cmp_seed_reports,
            }
        cmp_report["system"] = f"transformers:{args.compare_adapter}"
        cmp_report["base_model"] = args.model
        cmp_report["adapter_merge"] = {
            "adapter_dir": args.compare_adapter,
            "tensors_verified": n_tensors,
            "tensors_copied": n_copied,
        }
        cmp_report["data_seed"] = args.data_seed
        cmp_report["gen_seeds"] = gen_seeds
        cmp_report["temperature"] = args.temperature
        cmp_report["batch_size"] = args.batch_size
        cmp_report["frontier"] = args.frontier
        cmp_report["item_counts"] = {s: len(ids) for s, ids in evaluated_item_ids.items()}

        if args.compare_output_json is not None:
            args.compare_output_json.parent.mkdir(parents=True, exist_ok=True)
            args.compare_output_json.write_text(json.dumps(cmp_report, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.compare_predictions_jsonl is not None:
            args.compare_predictions_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with args.compare_predictions_jsonl.open("w", encoding="utf-8") as fh:
                for rec in cmp_all_records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        report["compare_adapter_report"] = cmp_report
        if args.output_json is not None:
            args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.general_check_json is not None:
        from eval.general_check import run_general_capability_check

        print("[eval] Running 20-prompt general-capability sanity check (no proxy system prompt)...", file=sys.stderr, flush=True)
        gen_report = run_general_capability_check(
            predictor,
            max_new_tokens=args.general_check_max_new_tokens,
            batch_size=max(args.batch_size, 20),
        )
        gen_report["system"] = system_label
        args.general_check_json.parent.mkdir(parents=True, exist_ok=True)
        args.general_check_json.write_text(json.dumps(gen_report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["general_check"] = {
            "n": gen_report["n"],
            "spurious_tag_count": gen_report["spurious_tag_count"],
            "spurious_placeholder_count": gen_report["spurious_placeholder_count"],
            "spurious_any_count": gen_report["spurious_any_count"],
            "non_empty_count": gen_report["non_empty_count"],
            "objective_passed": gen_report["objective_passed"],
            "objective_total": gen_report["objective_total"],
            "latency_total_ms": gen_report["latency_total_ms"],
        }
        if args.output_json is not None:
            args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
