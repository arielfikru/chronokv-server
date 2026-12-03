from __future__ import annotations

import pytest

from chronokv_server.store.lru import LRUByteCache


def _filled(max_bytes: int, *keys: str, size: int = 3) -> LRUByteCache[str]:
    cache: LRUByteCache[str] = LRUByteCache(max_bytes)
    for key in keys:
        assert cache.put(key, key.upper(), size)
    return cache


def test_eviction_order_is_least_recently_inserted_first() -> None:
    cache = _filled(9, "a", "b", "c")
    assert cache.total_bytes == 9

    assert cache.put("d", "D", 3)
    assert "a" not in cache
    assert "b" in cache and "c" in cache and "d" in cache

    assert cache.put("e", "E", 3)
    assert "b" not in cache
    assert "c" in cache and "d" in cache and "e" in cache
    assert cache.total_bytes == 9


def test_put_evicts_as_many_entries_as_needed() -> None:
    cache = _filled(9, "a", "b", "c")
    assert cache.put("big", "BIG", 8)
    assert len(cache) == 1
    assert "big" in cache
    assert cache.total_bytes == 8


def test_get_refreshes_recency() -> None:
    cache = _filled(9, "a", "b", "c")
    assert cache.get("a") == "A"

    assert cache.put("d", "D", 3)
    assert "a" in cache
    assert "b" not in cache


def test_get_miss_returns_default_and_keeps_bytes() -> None:
    cache = _filled(9, "a")
    assert cache.get("missing") is None
    assert cache.get("missing", "fallback") == "fallback"
    assert cache.total_bytes == 3


def test_contains_does_not_refresh_recency() -> None:
    cache = _filled(9, "a", "b", "c")
    assert "a" in cache

    assert cache.put("d", "D", 3)
    assert "a" not in cache


def test_reput_same_key_replaces_byte_count() -> None:
    cache = _filled(10, "a")
    assert cache.put("a", "A2", 6)
    assert len(cache) == 1
    assert cache.total_bytes == 6
    assert cache.get("a") == "A2"

    assert cache.put("a", "A3", 2)
    assert cache.total_bytes == 2


def test_reput_same_key_refreshes_recency() -> None:
    cache = _filled(9, "a", "b", "c")
    assert cache.put("a", "A2", 3)

    assert cache.put("d", "D", 3)
    assert "a" in cache
    assert "b" not in cache


def test_reput_that_grows_evicts_other_entries_not_itself() -> None:
    cache = _filled(9, "a", "b", "c")
    assert cache.put("b", "B2", 6)
    assert "a" not in cache
    assert cache.get("b") == "B2"
    assert cache.total_bytes == 9


def test_clear_resets_bytes_and_entries() -> None:
    cache = _filled(9, "a", "b", "c")
    cache.clear()
    assert len(cache) == 0
    assert cache.total_bytes == 0
    assert "a" not in cache

    assert cache.put("d", "D", 9)
    assert cache.total_bytes == 9


def test_oversize_item_is_rejected_without_evicting_anything() -> None:
    cache = _filled(10, "a", "b")
    assert cache.put("huge", "HUGE", 11) is False
    assert "huge" not in cache
    assert "a" in cache and "b" in cache
    assert cache.total_bytes == 6


def test_oversize_reput_drops_the_previous_value() -> None:
    cache = _filled(10, "a", "b")
    assert cache.put("a", "A2", 11) is False
    assert "a" not in cache
    assert "b" in cache
    assert cache.total_bytes == 3


def test_exact_fit_is_stored() -> None:
    cache: LRUByteCache[str] = LRUByteCache(10)
    assert cache.put("a", "A", 4)
    assert cache.put("b", "B", 6)
    assert cache.total_bytes == 10
    assert cache.put("c", "C", 10)
    assert "a" not in cache and "b" not in cache
    assert cache.total_bytes == 10


def test_zero_byte_item_never_triggers_eviction() -> None:
    cache = _filled(9, "a", "b", "c")
    assert cache.put("z", "Z", 0)
    assert len(cache) == 4
    assert cache.total_bytes == 9


def test_pop_returns_value_and_releases_bytes() -> None:
    cache = _filled(9, "a", "b")
    assert cache.pop("a") == "A"
    assert "a" not in cache
    assert cache.total_bytes == 3
    assert cache.pop("a") is None
    assert cache.pop("a", "gone") == "gone"
    assert cache.total_bytes == 3


def test_negative_sizes_are_rejected() -> None:
    with pytest.raises(ValueError):
        LRUByteCache(-1)
    cache: LRUByteCache[str] = LRUByteCache(10)
    with pytest.raises(ValueError):
        cache.put("a", "A", -1)
    assert len(cache) == 0
