"""Document loaders, token-level page chunking, and page content hashing."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import io
import json
import os
from typing import Any

from chronokv import encode_text, sanitize_page_tokens

_TEXT_EXTENSIONS = frozenset({".txt", ".md"})


def load_text(data: bytes | str, filename: str) -> str:
    """Return the text of a .txt or .md upload.

    Extension match is case-insensitive. Raises ValueError for any other extension
    and for bytes that are not valid UTF-8 (UnicodeDecodeError is a ValueError).
    """
    suffix = os.path.splitext(filename)[1].lower()
    if suffix not in _TEXT_EXTENSIONS:
        raise ValueError(f"unsupported text extension {suffix!r} for {filename!r}")
    if isinstance(data, str):
        return data
    return data.decode("utf-8")


def load_pdf(data: bytes) -> str:
    """Join the text of every PDF page with blank lines.

    A page without a text layer (scanned image) contributes an empty string.
    A zero-page PDF returns "". Malformed bytes raise pypdf.errors.PdfReadError.
    """
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PDF support requires pypdf; install with `pip install 'chronokv-server[pdf]'`"
        ) from exc
    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_token_ids(raw_ids: Sequence[int], tokenizer: Any, page_size: int) -> list[list[int]]:
    """Split token ids into pages of at most page_size tokens.

    Each page is the raw slice of page_size - len(sep_ids) tokens run through
    sanitize_page_tokens, which strips pad/eos ids and appends the "\\n\\n" separator.
    Empty input returns []: zero pages, not a separator-only page.
    Raises ValueError when page_size leaves no room for a body token beside the separator.
    """
    sep_len = len(encode_text("\n\n", tokenizer))
    body_len = page_size - sep_len
    if body_len < 1:
        raise ValueError(f"page_size={page_size} must exceed the {sep_len}-token page separator")
    ids = [int(t) for t in raw_ids]
    return [
        sanitize_page_tokens(ids[start : start + body_len], tokenizer, max_len=page_size, ensure_sep=True)
        for start in range(0, len(ids), body_len)
    ]


def content_hash(ids: Sequence[int]) -> str:
    """SHA-256 hex digest of the JSON token-id list, stable across processes."""
    return hashlib.sha256(json.dumps([int(t) for t in ids]).encode()).hexdigest()
