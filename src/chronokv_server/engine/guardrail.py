from __future__ import annotations

import math
from collections.abc import Sequence

from chronokv_server.contracts import ChronoKVMode

_BRIDGE_RATIO: dict[ChronoKVMode, float] = {
    ChronoKVMode.FAST: 0.05,
    ChronoKVMode.BALANCED: 0.15,
    ChronoKVMode.EXACT: 0.0,
}


def route_execution(mode: ChronoKVMode | str, n_selected: int, short_context_threshold: int) -> str:
    """Pick the execution path. Fast/balanced never fall back to raw text above the threshold."""
    resolved = ChronoKVMode(mode)
    if n_selected < 0:
        raise ValueError(f"n_selected must be >= 0, got {n_selected}")
    if resolved is ChronoKVMode.EXACT:
        return "raw_exact_mode"
    if n_selected <= short_context_threshold:
        return "raw_short_bypass"
    return "chronokv_bridge"


def bridge_ratio_for(mode: ChronoKVMode | str) -> float:
    return _BRIDGE_RATIO[ChronoKVMode(mode)]


def top_k_pages(scores: Sequence[float], k: int) -> list[int]:
    """Indices of the k highest scores, highest first. Ties keep the lower index first."""
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if any(math.isnan(s) for s in scores):
        raise ValueError("scores must not contain NaN")
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order[:k]
