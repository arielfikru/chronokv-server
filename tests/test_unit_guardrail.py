from __future__ import annotations

import pytest

from chronokv_server.contracts import ChronoKVMode
from chronokv_server.engine.guardrail import bridge_ratio_for, route_execution, top_k_pages


def test_threshold_boundary_four_bypasses_five_bridges() -> None:
    assert route_execution(ChronoKVMode.BALANCED, 4, 4) == "raw_short_bypass"
    assert route_execution(ChronoKVMode.BALANCED, 5, 4) == "chronokv_bridge"
    assert route_execution(ChronoKVMode.FAST, 4, 4) == "raw_short_bypass"
    assert route_execution(ChronoKVMode.FAST, 5, 4) == "chronokv_bridge"


def test_exact_mode_is_raw_regardless_of_k() -> None:
    assert route_execution(ChronoKVMode.EXACT, 6, 4) == "raw_exact_mode"
    assert route_execution(ChronoKVMode.EXACT, 0, 4) == "raw_exact_mode"
    assert route_execution("exact", 100, 4) == "raw_exact_mode"


def test_threshold_is_configurable() -> None:
    assert route_execution(ChronoKVMode.BALANCED, 6, 6) == "raw_short_bypass"
    assert route_execution(ChronoKVMode.BALANCED, 7, 6) == "chronokv_bridge"
    assert route_execution(ChronoKVMode.BALANCED, 1, 0) == "chronokv_bridge"
    assert route_execution(ChronoKVMode.BALANCED, 0, 0) == "raw_short_bypass"


def test_string_mode_is_accepted() -> None:
    assert route_execution("balanced", 5, 4) == "chronokv_bridge"
    assert bridge_ratio_for("fast") == pytest.approx(0.05)


def test_bridge_ratio_values() -> None:
    assert bridge_ratio_for(ChronoKVMode.FAST) == pytest.approx(0.05)
    assert bridge_ratio_for(ChronoKVMode.BALANCED) == pytest.approx(0.15)
    assert bridge_ratio_for(ChronoKVMode.EXACT) == 0.0


def test_invalid_mode_and_negative_count_raise() -> None:
    with pytest.raises(ValueError):
        route_execution("turbo", 3, 4)
    with pytest.raises(ValueError):
        bridge_ratio_for("turbo")
    with pytest.raises(ValueError):
        route_execution(ChronoKVMode.BALANCED, -1, 4)


def test_top_k_orders_highest_first() -> None:
    assert top_k_pages([0.1, 0.9, 0.5, 0.7], 2) == [1, 3]


def test_top_k_ties_keep_lower_index_first() -> None:
    assert top_k_pages([0.5, 0.9, 0.5, 0.5], 3) == [1, 0, 2]


def test_top_k_larger_than_page_count_returns_all_pages() -> None:
    assert top_k_pages([0.2, 0.8], 6) == [1, 0]


def test_top_k_zero_and_empty_scores() -> None:
    assert top_k_pages([0.2, 0.8], 0) == []
    assert top_k_pages([], 3) == []


def test_top_k_rejects_negative_k_and_nan() -> None:
    with pytest.raises(ValueError):
        top_k_pages([0.2], -1)
    with pytest.raises(ValueError):
        top_k_pages([0.2, float("nan")], 1)
