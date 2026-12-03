from __future__ import annotations

from pathlib import Path

import pytest
import torch
from chronokv import PageRecord

from chronokv_server.store import ckv_format
from chronokv_server.store.ckv_format import read_ckv, write_ckv
from helpers_mock import make_mock_system, make_page_record

TEXT = "Travel reimbursement cap is 2500 USD per quarter for senior staff. " * 3


@pytest.fixture(scope="module")
def record() -> PageRecord:
    sys_ckv, _cfg, tok = make_mock_system(page_size=64)
    rec = make_page_record(sys_ckv, tok, TEXT, page_id=7, version_id=3, arrival_ts=(11, 22))
    rec.mutated_span_ranges = [(3, 9), (20, 31)]
    return rec


def _assert_same_record(got: PageRecord, want: PageRecord) -> None:
    assert got.page_id == want.page_id
    assert got.version_id == want.version_id
    assert got.arrival_ts == want.arrival_ts
    assert got.mutated_span_ranges == want.mutated_span_ranges
    assert got.bf16_kv is None
    assert got.bge_keys.dtype == want.bge_keys.dtype == torch.bfloat16
    assert got.bge_keys.shape == want.bge_keys.shape
    assert torch.equal(got.bge_keys, want.bge_keys)

    gp, wp = got.packed_kv, want.packed_kv
    assert gp.token_ids == wp.token_ids
    assert gp.valid_len == wp.valid_len
    assert gp.nbytes_kv_packed == wp.nbytes_kv_packed
    assert gp.layer_offsets == wp.layer_offsets
    assert gp.k_bits == wp.k_bits == 4
    assert gp.v_bits == wp.v_bits == 2
    assert gp.k_group_size == wp.k_group_size
    assert gp.v_group_size == wp.v_group_size
    assert gp.k_numel == wp.k_numel
    assert gp.v_numel == wp.v_numel
    assert gp.k_codes_shape == wp.k_codes_shape
    assert gp.v_codes_shape == wp.v_codes_shape
    assert gp.k_orig_shape == wp.k_orig_shape
    assert gp.v_orig_shape == wp.v_orig_shape
    assert torch.equal(gp.layer_blobs, wp.layer_blobs)
    for name in ("k_packed", "k_scale", "k_min", "v_packed", "v_scale", "v_min"):
        got_t, want_t = getattr(gp, name), getattr(wp, name)
        assert got_t.shape == want_t.shape, name
        assert got_t.dtype == want_t.dtype, name
        assert torch.equal(got_t, want_t), name


def test_roundtrip_is_bit_exact(tmp_path: Path, record: PageRecord) -> None:
    path = tmp_path / "blobs" / "page.ckv"
    write_ckv(path, record)
    _assert_same_record(read_ckv(path), record)


def test_restored_tensors_are_views_of_layer_blobs(tmp_path: Path, record: PageRecord) -> None:
    path = tmp_path / "page.ckv"
    write_ckv(path, record)
    got = read_ckv(path).packed_kv
    lb = got.layer_blobs
    o1, o2, o3, o4, o5, o6 = got.layer_offsets

    assert lb is not None
    assert got.k_scale.data_ptr() == lb.data_ptr()
    assert got.k_min.data_ptr() == lb.data_ptr() + o1
    assert got.v_scale.data_ptr() == lb.data_ptr() + o2
    assert got.v_min.data_ptr() == lb.data_ptr() + o3
    assert got.k_packed.data_ptr() == lb.data_ptr() + o4
    assert got.v_packed.data_ptr() == lb.data_ptr() + o5
    assert got.k_scale.untyped_storage().data_ptr() == lb.untyped_storage().data_ptr()
    assert got.k_packed.shape == (lb.shape[0], o5 - o4)
    assert got.v_packed.shape == (lb.shape[0], o6 - o5)


def test_bad_magic_raises_value_error(tmp_path: Path, record: PageRecord) -> None:
    path = tmp_path / "page.ckv"
    write_ckv(path, record)
    raw = bytearray(path.read_bytes())
    raw[:4] = b"XXXX"
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="bad magic"):
        read_ckv(path)


def test_payload_cut_short_raises_value_error(tmp_path: Path, record: PageRecord) -> None:
    path = tmp_path / "page.ckv"
    write_ckv(path, record)
    raw = path.read_bytes()
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="truncated"):
        read_ckv(path)


@pytest.mark.parametrize("keep", [0, 6, 9, 100])
def test_header_cut_short_raises_value_error(tmp_path: Path, record: PageRecord, keep: int) -> None:
    path = tmp_path / "page.ckv"
    write_ckv(path, record)
    path.write_bytes(path.read_bytes()[:keep])
    with pytest.raises(ValueError):
        read_ckv(path)


def test_trailing_bytes_raise_value_error(tmp_path: Path, record: PageRecord) -> None:
    path = tmp_path / "page.ckv"
    write_ckv(path, record)
    path.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="trailing"):
        read_ckv(path)


def test_success_leaves_no_tmp_file(tmp_path: Path, record: PageRecord) -> None:
    path = tmp_path / "blobs" / "page.ckv"
    write_ckv(path, record)
    assert path.is_file()
    assert list(tmp_path.rglob("*.tmp")) == []


def test_failed_replace_removes_tmp_and_creates_no_target(
    tmp_path: Path, record: PageRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "page.ckv"

    def _fail_replace(src: str, dst: str) -> None:
        raise OSError("simulated rename failure")

    monkeypatch.setattr(ckv_format.os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated"):
        write_ckv(path, record)
    assert not path.exists()
    assert list(tmp_path.rglob("*.tmp")) == []


def test_file_size_is_payload_plus_small_header(tmp_path: Path, record: PageRecord) -> None:
    path = tmp_path / "page.ckv"
    write_ckv(path, record)
    payload = record.packed_kv.layer_blobs.nbytes + record.bge_keys.nbytes
    assert path.stat().st_size <= payload + 16384


def test_write_rejects_record_without_layer_blobs(tmp_path: Path) -> None:
    sys_ckv, _cfg, tok = make_mock_system(page_size=64)
    rec = make_page_record(sys_ckv, tok, TEXT)
    rec.packed_kv.layer_blobs = None
    with pytest.raises(ValueError, match="layer_blobs"):
        write_ckv(tmp_path / "page.ckv", rec)
    assert not (tmp_path / "page.ckv").exists()
