"""CKV1 page files: magic, JSON header, then raw layer_blobs and bge_keys bytes.

Restored scale, min and packed tensors are views into the single layer_blobs buffer; the H2D path relies on it.
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import torch

from chronokv import BitPackedKVPage, PageRecord

MAGIC = b"CKV1"
_LEN_FMT = struct.Struct("<I")
_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_DTYPE_NAMES: dict[torch.dtype, str] = {v: k for k, v in _DTYPES.items()}


def write_ckv(path: Path, record: PageRecord) -> None:
    page = record.packed_kv
    if page.layer_blobs is None or page.layer_offsets is None:
        raise ValueError("CKV1 persists only the layer-major layer_blobs form")
    if record.bf16_kv is not None:
        raise ValueError("CKV1 does not persist bf16_kv; encode with store_bf16=False")
    for name, tensor in (
        ("k_scale", page.k_scale),
        ("k_min", page.k_min),
        ("v_scale", page.v_scale),
        ("v_min", page.v_min),
    ):
        if tensor.dtype != torch.float16:
            raise ValueError(f"{name} must be float16 for CKV1, got {tensor.dtype}")
    bge_dtype_name = _DTYPE_NAMES.get(record.bge_keys.dtype)
    if bge_dtype_name is None:
        raise ValueError(f"unsupported bge_keys dtype {record.bge_keys.dtype}")

    layer_blobs = page.layer_blobs.detach().cpu().contiguous()
    bge_bytes = record.bge_keys.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
    header: dict[str, Any] = {
        "page_id": int(record.page_id),
        "version_id": int(record.version_id),
        "arrival_ts": [int(x) for x in record.arrival_ts],
        "mutated_span_ranges": [[int(a), int(b)] for a, b in record.mutated_span_ranges],
        "token_ids": [int(t) for t in page.token_ids],
        "valid_len": int(page.valid_len),
        "nbytes_kv_packed": int(page.nbytes_kv_packed),
        "layer_offsets": [int(x) for x in page.layer_offsets],
        "layer_blob_shape": list(layer_blobs.shape),
        "bge_keys_shape": list(record.bge_keys.shape),
        "bge_keys_dtype": bge_dtype_name,
        "k": _side_header(
            page.k_scale, page.k_min, page.k_numel, page.k_codes_shape, page.k_orig_shape,
            page.k_bits, page.k_group_size,
        ),
        "v": _side_header(
            page.v_scale, page.v_min, page.v_numel, page.v_codes_shape, page.v_orig_shape,
            page.v_bits, page.v_group_size,
        ),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) >= 2**32:
        raise ValueError("CKV1 header exceeds uint32 length")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            f.write(MAGIC)
            f.write(_LEN_FMT.pack(len(header_bytes)))
            f.write(header_bytes)
            f.write(layer_blobs.view(torch.uint8).reshape(-1).numpy())
            f.write(bge_bytes.numpy())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_ckv(path: Path) -> PageRecord:
    with path.open("rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path}: not a CKV1 file (bad magic)")
        len_raw = f.read(_LEN_FMT.size)
        if len(len_raw) != _LEN_FMT.size:
            raise ValueError(f"{path}: truncated CKV1 header length")
        (header_len,) = _LEN_FMT.unpack(len_raw)
        header_raw = f.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"{path}: truncated CKV1 header")
        try:
            header = json.loads(header_raw)
            lb_shape = tuple(int(x) for x in header["layer_blob_shape"])
            bge_shape = tuple(int(x) for x in header["bge_keys_shape"])
            bge_dtype = _DTYPES[header["bge_keys_dtype"]]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{path}: malformed CKV1 header") from exc
        lb_nbytes = math.prod(lb_shape)
        bge_nbytes = math.prod(bge_shape) * torch.empty((), dtype=bge_dtype).element_size()

        layer_buf = _read_exact(f, lb_nbytes, path, "layer_blobs")
        bge_buf = _read_exact(f, bge_nbytes, path, "bge_keys")
        if f.read(1):
            raise ValueError(f"{path}: trailing bytes after CKV1 payload")

    layer_blobs = torch.frombuffer(layer_buf, dtype=torch.uint8).view(lb_shape)
    bge_keys = torch.frombuffer(bge_buf, dtype=bge_dtype).view(bge_shape)
    try:
        return _decode(header, layer_blobs, bge_keys)
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError(f"{path}: inconsistent CKV1 header") from exc


def _side_header(
    scale: torch.Tensor,
    zero: torch.Tensor,
    numel: int,
    codes_shape: tuple[int, ...],
    orig_shape: tuple[int, ...],
    bits: int,
    group_size: int,
) -> dict[str, Any]:
    return {
        "scale_shape": list(scale.shape),
        "min_shape": list(zero.shape),
        "numel": int(numel),
        "codes_shape": [int(x) for x in codes_shape],
        "orig_shape": [int(x) for x in orig_shape],
        "bits": int(bits),
        "group_size": int(group_size),
    }


def _read_exact(f: Any, nbytes: int, path: Path, what: str) -> bytearray:
    buf = bytearray(nbytes)
    if f.readinto(buf) != nbytes:
        raise ValueError(f"{path}: truncated CKV1 {what} payload")
    return buf


def _decode(header: dict[str, Any], layer_blobs: torch.Tensor, bge_keys: torch.Tensor) -> PageRecord:
    o1, o2, o3, o4, o5, o6 = (int(x) for x in header["layer_offsets"])
    k_meta = header["k"]
    v_meta = header["v"]
    k_scale_shape = tuple(k_meta["scale_shape"])
    k_min_shape = tuple(k_meta["min_shape"])
    v_scale_shape = tuple(v_meta["scale_shape"])
    v_min_shape = tuple(v_meta["min_shape"])

    page = BitPackedKVPage(
        k_packed=layer_blobs[:, o4:o5],
        k_scale=layer_blobs[:, 0:o1].view(torch.float16).view(k_scale_shape),
        k_min=layer_blobs[:, o1:o2].view(torch.float16).view(k_min_shape),
        k_numel=int(k_meta["numel"]),
        k_codes_shape=tuple(k_meta["codes_shape"]),
        k_orig_shape=tuple(k_meta["orig_shape"]),
        k_bits=int(k_meta["bits"]),
        k_group_size=int(k_meta["group_size"]),
        v_packed=layer_blobs[:, o5:o6],
        v_scale=layer_blobs[:, o2:o3].view(torch.float16).view(v_scale_shape),
        v_min=layer_blobs[:, o3:o4].view(torch.float16).view(v_min_shape),
        v_numel=int(v_meta["numel"]),
        v_codes_shape=tuple(v_meta["codes_shape"]),
        v_orig_shape=tuple(v_meta["orig_shape"]),
        v_bits=int(v_meta["bits"]),
        v_group_size=int(v_meta["group_size"]),
        token_ids=[int(t) for t in header["token_ids"]],
        valid_len=int(header["valid_len"]),
        nbytes_kv_packed=int(header["nbytes_kv_packed"]),
        layer_blobs=layer_blobs,
        layer_offsets=(o1, o2, o3, o4, o5, o6),
    )
    return PageRecord(
        page_id=int(header["page_id"]),
        packed_kv=page,
        bge_keys=bge_keys,
        version_id=int(header["version_id"]),
        arrival_ts=(int(header["arrival_ts"][0]), int(header["arrival_ts"][1])),
        mutated_span_ranges=[(int(a), int(b)) for a, b in header["mutated_span_ranges"]],
    )
