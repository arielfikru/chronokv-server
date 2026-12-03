from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable
from typing import Any, Generic, TypeVar

V = TypeVar("V")


class LRUByteCache(Generic[V]):
    """LRU cache whose budget is the sum of caller-supplied byte sizes.

    An item larger than max_bytes is rejected: put returns False, any previous
    value under that key is dropped, and no other entry is evicted. Storing it
    and evicting down to budget would flush the whole cache for an item that
    cannot stay anyway.
    """

    def __init__(self, max_bytes: int) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        self._max_bytes = max_bytes
        self._entries: OrderedDict[Hashable, tuple[V, int]] = OrderedDict()
        self._total_bytes = 0

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the value and mark it most recently used; a miss does not change recency."""
        entry = self._entries.get(key)
        if entry is None:
            return default
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, key: Hashable, value: V, nbytes: int) -> bool:
        """Insert or replace a value, evicting from the LRU end. Returns False if nbytes > max_bytes."""
        if nbytes < 0:
            raise ValueError("nbytes must be >= 0")
        self.pop(key)
        if nbytes > self._max_bytes:
            return False
        self._entries[key] = (value, nbytes)
        self._total_bytes += nbytes
        while self._total_bytes > self._max_bytes:
            _, (_, evicted_bytes) = self._entries.popitem(last=False)
            self._total_bytes -= evicted_bytes
        return True

    def pop(self, key: Hashable, default: Any = None) -> Any:
        entry = self._entries.pop(key, None)
        if entry is None:
            return default
        self._total_bytes -= entry[1]
        return entry[0]

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries
