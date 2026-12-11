# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Optional, lazily imported framework bridge for dense checkpoint tensors."""

import mmap
import sys

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("Install torch to use DataShoal's PyTorch tensor adapter") from exc


_DTYPE_NAMES = {
    "F4": "float4_e2m1fn_x2",
    "BOOL": "bool",
    "I8": "int8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "U8": "uint8",
    "U16": "uint16",
    "U32": "uint32",
    "U64": "uint64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
    "C64": "complex64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "F8_E8M0": "float8_e8m0fnu",
    "F8_E4M3FNUZ": "float8_e4m3fnuz",
    "F8_E5M2FNUZ": "float8_e5m2fnuz",
}
_DTYPES = {wire: getattr(torch, name) for wire, name in _DTYPE_NAMES.items() if hasattr(torch, name)}
_WIRE = {dtype: name for name, dtype in _DTYPES.items()}


def supports_dtype(dtype):
    return dtype in _WIRE


def describe_tensor(tensor):
    if sys.byteorder != "little":
        raise ValueError("The PyTorch adapter requires a little-endian host")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Expected a TensorData buffer or a dense PyTorch tensor")
    if tensor.layout != torch.strided or tensor.device.type == "meta" or tensor.dtype not in _WIRE:
        raise ValueError("Unsupported PyTorch tensor dtype, layout, or device")
    dtype = _WIRE[tensor.dtype]
    shape = tuple(tensor.shape)
    if dtype == "F4":
        if not shape:
            raise ValueError("Packed FP4 requires a trailing dimension")
        shape = (*shape[:-1], shape[-1] * 2)
    return dtype, shape


def _flat_bytes(source):
    flat = source.reshape(-1)
    if flat.numel() <= 1:
        # PyTorch calls a tensor of at most one element contiguous whatever its
        # strides, and keeps them, but a byte view needs a unit stride. Such a
        # tensor reads at most its first element, so restriding cannot leave it.
        flat = flat.as_strided((flat.numel(),), (1,))
    return flat.view(torch.uint8)


def write_tensor(file, tensor, nbytes, limits, *, mapped=False):
    # PyTorch exposes no Python buffer for Tensor. Copy through a bounded, writable
    # CPU byte buffer via its public API, without NumPy or raw pointer access.
    if tensor.numel() * tensor.element_size() != nbytes:
        raise ValueError("PyTorch tensor changed size during serialization")
    if nbytes > limits.max_materialized_bytes and (
        not tensor.is_contiguous() or tensor.is_conj() or tensor.is_neg()
    ):
        raise ValueError("Copying this PyTorch tensor exceeds max_materialized_bytes")
    source = tensor.detach().resolve_conj().resolve_neg().contiguous()
    try:
        src = _flat_bytes(source)
    except RuntimeError as exc:
        if "version counter" not in str(exc) or nbytes > limits.max_materialized_bytes:
            raise
        with torch.inference_mode(False):
            src = _flat_bytes(source.clone())
    if src.numel() != nbytes:
        raise ValueError("PyTorch tensor changed size during serialization")
    if not src.numel():
        return
    if mapped:
        # The caller reserved these disk blocks before exposing writable mappings.
        start = file.tell()
        position = 0
        while position < nbytes:
            offset = start + position
            aligned = offset - offset % mmap.ALLOCATIONGRANULARITY
            prefix = offset - aligned
            count = min(nbytes - position, min(8 << 20, limits.max_chunk_bytes) - prefix)
            if count <= 0:
                break
            region = mmap.mmap(file.fileno(), prefix + count, access=mmap.ACCESS_WRITE, offset=aligned)
            target = torch.frombuffer(region, dtype=torch.uint8, count=count, offset=prefix)
            target.copy_(src[position : position + count])
            del target, region
            position += count
        file.seek(start + position)
        src = src[position:]
        if not src.numel():
            return
    scratch = bytearray(min(8 << 20, limits.max_chunk_bytes, src.numel()))
    dest = torch.frombuffer(scratch, dtype=torch.uint8)
    view = memoryview(scratch)
    for start in range(0, src.numel(), len(scratch)):
        part = src[start : start + len(scratch)]
        dest[: part.numel()].copy_(part)
        file.write(view[: part.numel()])


def load_tensor(archive, name, device):
    if sys.byteorder != "little":
        raise ValueError("The PyTorch adapter requires a little-endian host")
    info = archive.wire.tensors[name]
    if info.dtype not in _DTYPES:
        raise ValueError(f"PyTorch adapter does not support {info.dtype}. Use archive.read() for raw bytes.")
    dtype = _DTYPES[info.dtype]
    shape = info.shape
    if info.dtype == "F4":
        if not shape or shape[-1] % 2:
            raise ValueError("Packed FP4 requires an even trailing dimension")
        shape = (*shape[:-1], shape[-1] // 2)
    if device is not None and torch.device(device).type == "meta":
        with archive._lease():
            return torch.empty(shape, device=device, dtype=dtype)
    if info.nbytes > archive._limits.max_materialized_bytes:
        raise ValueError("Tensor exceeds max_materialized_bytes. Use chunks() or readinto().")
    buf = archive._bytes(info.begin, info.nbytes, mutable=True)
    if not buf:
        return torch.empty(shape, device=device, dtype=dtype)
    return torch.frombuffer(buf, dtype=dtype).reshape(shape).to(device)
