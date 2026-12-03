from __future__ import annotations

import hashlib
import io

from chronokv import MockTokenizer, encode_text, get_forbidden_page_token_ids
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from chronokv_server.ingest.chunking import chunk_token_ids, content_hash, load_pdf, load_text

PAGE_SIZE = 64


def _make_pdf(page_texts: list[str]) -> bytes:
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(612, 792)
        font = writer._add_object(
            DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _tokens_with_forbidden(tok: MockTokenizer, n_words: int = 300) -> list[int]:
    text = " ".join(f"word {i}." for i in range(n_words))
    ids = encode_text(text, tok)
    return ids[:50] + [tok.pad_token_id, tok.eos_token_id] + ids[50:]


def test_markdown_and_text_load() -> None:
    assert load_text(b"# Title\n\nBody\n", "notes.md") == "# Title\n\nBody\n"
    assert load_text("plain text", "a.TXT") == "plain text"


@pytest.mark.parametrize("filename", ["doc.pdf", "doc.docx", "README"])
def test_unknown_extension_rejected(filename: str) -> None:
    with pytest.raises(ValueError):
        load_text(b"data", filename)


def test_invalid_utf8_rejected() -> None:
    with pytest.raises(ValueError):
        load_text(b"\xff\xfe\x00", "bad.txt")


def test_empty_inputs() -> None:
    tok = MockTokenizer(vocab_size=2048)
    assert load_text(b"", "empty.md") == ""
    assert load_text("", "empty.txt") == ""
    assert chunk_token_ids([], tok, PAGE_SIZE) == []


def test_pdf_text_generated_in_test_is_joined_by_blank_line() -> None:
    pdf = _make_pdf(["Alpha page", "Beta page"])
    assert load_pdf(pdf) == "Alpha page\n\nBeta page"


def test_chunks_fit_page_size_and_exclude_forbidden_ids() -> None:
    tok = MockTokenizer(vocab_size=2048)
    forbidden = get_forbidden_page_token_ids(tok)
    pages = chunk_token_ids(_tokens_with_forbidden(tok), tok, PAGE_SIZE)
    assert len(pages) > 3
    for page in pages:
        assert 1 <= len(page) <= PAGE_SIZE
        assert not set(page) & forbidden
        assert tok.decode(page).endswith("\n\n")


def test_page_size_without_room_for_body_raises() -> None:
    tok = MockTokenizer(vocab_size=2048)
    sep_len = len(encode_text("\n\n", tok))
    with pytest.raises(ValueError):
        chunk_token_ids([5, 6, 7], tok, sep_len)


def test_content_hash_matches_json_sha256() -> None:
    assert content_hash([1, 2, 3]) == hashlib.sha256(b"[1, 2, 3]").hexdigest()


def test_identical_input_gives_identical_hashes() -> None:
    tok = MockTokenizer(vocab_size=2048)
    ids = _tokens_with_forbidden(tok)
    first = [content_hash(p) for p in chunk_token_ids(ids, tok, PAGE_SIZE)]
    second = [content_hash(p) for p in chunk_token_ids(ids, tok, PAGE_SIZE)]
    assert first == second


def test_one_token_edit_changes_only_its_page_hash() -> None:
    tok = MockTokenizer(vocab_size=2048)
    ids = _tokens_with_forbidden(tok)
    body_len = PAGE_SIZE - len(encode_text("\n\n", tok))
    edit_idx = 2 * body_len + 3
    edited = list(ids)
    edited[edit_idx] = 1000 if ids[edit_idx] != 1000 else 1001

    before = [content_hash(p) for p in chunk_token_ids(ids, tok, PAGE_SIZE)]
    after = [content_hash(p) for p in chunk_token_ids(edited, tok, PAGE_SIZE)]

    assert len(before) == len(after)
    changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    assert changed == [edit_idx // body_len]
