"""Deterministic 4-component RL reward verifier for the Local Round-Trip Privacy Proxy."""
from __future__ import annotations

from .scorer import (
    WEIGHT_COREF,
    WEIGHT_LEAK,
    WEIGHT_PRESERVATION,
    WEIGHT_VAULT,
    RewardBreakdown,
    score_proxy_output,
)

__all__ = [
    "RewardBreakdown",
    "WEIGHT_COREF",
    "WEIGHT_LEAK",
    "WEIGHT_PRESERVATION",
    "WEIGHT_VAULT",
    "score_proxy_output",
]
