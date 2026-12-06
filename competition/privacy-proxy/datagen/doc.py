"""Coreference-aware document builder emitting <anonymized> + <vault> proxy rows.

Unlike flat NER tagging, every mention belongs to a named ``entity_id`` cluster
(e.g. ``person_1`` for both "Juan García López" and "el Sr. García"). The builder
emits exact mention offsets, indexed placeholders, a reversible JSON vault, chat
messages using the fixed privacy-proxy system prompt, and full traceability
metadata.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from proxy.parser import format_proxy_output
from proxy.prompts import CRITICAL_ENTITY_TYPES, LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT, build_messages, normalize_entity_type


@dataclass
class EntitySpec:
    entity_id: str
    entity_type: str
    canonical: str
    gender: str | None = None   # "M" | "F" | "N" | None
    number: str | None = None   # "SG" | "PL" | None


@dataclass
class _Segment:
    text: str
    entity: EntitySpec | None = None


class ProxyDocBuilder:
    """Incrementally constructs a prompt + document with linked coreference spans."""

    def __init__(self) -> None:
        self._segments: list[_Segment] = []
        self._entities: dict[str, EntitySpec] = {}

    def register(
        self,
        entity_id: str,
        entity_type: str,
        canonical: str,
        gender: str | None = None,
        number: str | None = None,
    ) -> EntitySpec:
        norm_type = normalize_entity_type(entity_type)
        spec = EntitySpec(
            entity_id=entity_id,
            entity_type=norm_type,
            canonical=canonical,
            gender=gender,
            number=number,
        )
        self._entities[entity_id] = spec
        return spec

    def text(self, s: str) -> "ProxyDocBuilder":
        if s:
            self._segments.append(_Segment(text=s, entity=None))
        return self

    def nl(self, n: int = 1) -> "ProxyDocBuilder":
        return self.text("\n" * n)

    def mention(
        self,
        entity_id: str,
        surface_text: str,
        entity_type: str | None = None,
        canonical: str | None = None,
        gender: str | None = None,
        number: str | None = None,
    ) -> "ProxyDocBuilder":
        """Append a sensitive mention linked to ``entity_id``."""
        if entity_id not in self._entities:
            if entity_type is None:
                raise ValueError(f"Unregistered entity_id {entity_id!r} requires entity_type")
            self.register(
                entity_id=entity_id,
                entity_type=entity_type,
                canonical=canonical or surface_text,
                gender=gender,
                number=number,
            )
        spec = self._entities[entity_id]
        self._segments.append(_Segment(text=surface_text, entity=spec))
        return self

    def build(
        self,
        *,
        item_id: str,
        language: str,
        domain: str,
        template: str,
        split: str,
        source: str,
        generator_model: str,
        seed: int,
        ocr_noise: bool = False,
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        """Materialize the source text, anonymized target, vault, mentions, and messages."""
        segments = self._segments
        if ocr_noise:
            noise_rng = rng or random.Random(seed ^ 0x5F3759DF)
            segments = _apply_ocr_noise(segments, noise_rng)

        type_counters: dict[str, int] = {}
        entity_to_placeholder: dict[str, str] = {}
        vault: dict[str, dict[str, Any]] = {}
        mentions: list[dict[str, Any]] = []

        src_parts: list[str] = []
        anon_parts: list[str] = []
        src_offset = 0

        for seg in segments:
            if seg.entity is None:
                src_parts.append(seg.text)
                anon_parts.append(seg.text)
                src_offset += len(seg.text)
                continue

            spec = seg.entity
            if spec.entity_id not in entity_to_placeholder:
                idx = type_counters.get(spec.entity_type, 0) + 1
                type_counters[spec.entity_type] = idx
                ph = f"[{spec.entity_type}_{idx}]"
                entity_to_placeholder[spec.entity_id] = ph
                entry: dict[str, Any] = {
                    "canonical": spec.canonical,
                    "aliases": [],
                    "type": spec.entity_type,
                }
                if spec.gender is not None:
                    entry["gender"] = spec.gender
                if spec.number is not None:
                    entry["number"] = spec.number
                vault[ph] = entry
            else:
                ph = entity_to_placeholder[spec.entity_id]

            alias_list: list[str] = vault[ph]["aliases"]
            if seg.text not in alias_list:
                alias_list.append(seg.text)

            start = src_offset
            end = src_offset + len(seg.text)
            src_parts.append(seg.text)
            anon_parts.append(ph)
            src_offset = end

            mentions.append({
                "start": start,
                "end": end,
                "text": seg.text,
                "entity_id": spec.entity_id,
                "type": spec.entity_type,
                "placeholder": ph,
                "critical": spec.entity_type in CRITICAL_ENTITY_TYPES,
            })

        # Guarantee canonical is listed first in aliases when it appears in text or as canonical reference
        for ph, entry in vault.items():
            if not entry["aliases"]:
                entry["aliases"].append(entry["canonical"])

        source_text = "".join(src_parts)
        anonymized_text = "".join(anon_parts)
        assistant_output = format_proxy_output(anonymized_text, vault)

        return {
            "id": item_id,
            "source_text": source_text,
            "anonymized": anonymized_text,
            "vault": vault,
            "mentions": mentions,
            "messages": build_messages(
                source_text, assistant_output, system_prompt=LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT
            ),
            "language": language,
            "domain": domain,
            "template": template,
            "split": split,
            "source": source,
            "generator_model": generator_model,
            "seed": seed,
            "ocr_noise": ocr_noise,
        }


_ACCENT_STRIP = str.maketrans("áéíóúÁÉÍÓÚ", "aeiouAEIOU")


def _apply_ocr_noise(segments: list[_Segment], rng: random.Random) -> list[_Segment]:
    """Inject realistic PDF/OCR artifacts (whitespace + light char noise) preserving span boundaries."""
    out: list[_Segment] = []
    for seg in segments:
        t = seg.text
        if seg.entity is None:
            # Mild whitespace / separator jitter on non-PII text
            if rng.random() < 0.25 and ": " in t:
                t = t.replace(": ", " : ", 1)
            if rng.random() < 0.20 and "  " not in t and " " in t:
                parts = t.split(" ", 2)
                if len(parts) >= 2:
                    t = parts[0] + "  " + " ".join(parts[1:])
            # Character-level OCR artifacts: occasional accent loss or m->rn confusion on non-PII prose
            if rng.random() < 0.22 and any(ch in t for ch in "áéíóú"):
                t = t.translate(_ACCENT_STRIP)
            if rng.random() < 0.12 and "m" in t and len(t) > 12:
                idx = t.find("m")
                if idx > 0 and t[idx - 1].isalpha() and (idx + 1 < len(t) and t[idx + 1].isalpha()):
                    t = t[:idx] + "rn" + t[idx + 1 :]
        else:
            # Structured IDs: OCR column splits / space jitter (canonical stays clean in vault)
            etype = seg.entity.entity_type
            if etype in ("NIF", "NIE", "CIF") and len(t) >= 8 and rng.random() < 0.40:
                if rng.random() < 0.5:
                    t = t[:-1] + " " + t[-1]
                else:
                    t = t[:4] + " " + t[4:]
            elif etype == "IBAN" and " " in t and rng.random() < 0.35:
                t = t.replace(" ", "  ", 1)
            elif etype == "PHONE" and " " in t and rng.random() < 0.35:
                t = t.replace(" ", "-", 1)
        out.append(_Segment(text=t, entity=seg.entity))
    return out
