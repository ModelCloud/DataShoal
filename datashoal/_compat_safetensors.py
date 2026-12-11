# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""``safetensors.safe_open`` spelling over DataShoal's targeted, validated mappings."""

import sys
from typing import Dict, List, Optional

import torch

from .safetensors import _DEFAULT_LIMITS, TensorLimits
from .tensor_layout import layout as parse_safetensors
from .torch_ranges import TensorRef, _load_one


class _SafeTensorsSlice:
    """``safe_open(...).get_slice(name)`` equivalent."""

    def __init__(self, ref: TensorRef, device: torch.device, *, limits=None):
        self._ref = ref
        self._device = device
        self._limits = _DEFAULT_LIMITS if limits is None else limits

    def get_shape(self) -> List[int]:
        return list(self._ref.wire.shape)

    def get_dtype(self) -> str:
        return self._ref.wire.dtype

    def __getitem__(self, index) -> torch.Tensor:
        leading = index[0] if isinstance(index, tuple) and index else index
        rest = index[1:] if isinstance(index, tuple) else ()
        shape = self._ref.shape
        if (
            shape
            and (type(leading) is int or isinstance(leading, slice))
            and all(
                type(part) is int or isinstance(part, slice) or part is None or part is Ellipsis
                for part in rest
            )
            and sum(part is Ellipsis for part in rest) <= 1
        ):
            if sum(part is not None and part is not Ellipsis for part in rest) >= len(shape):
                raise IndexError(f"too many indices for tensor of dimension {len(shape)}")
            if type(leading) is int:
                start = leading + shape[0] if leading < 0 else leading
                if not 0 <= start < shape[0]:
                    raise IndexError(f"index {leading} is out of bounds for dimension 0 with size {shape[0]}")
                row = _load_one(self._ref, self._device, rows=(start, start + 1), limits=self._limits)
                return row[(0, *rest)] if rest else row.squeeze(0)
            if leading.step in (None, 1):
                start, stop, _ = leading.indices(shape[0])
                stop = max(start, stop)
                rows = _load_one(self._ref, self._device, rows=(start, stop), limits=self._limits)
                return rows[(slice(None), *rest)] if rest else rows
        return _load_one(self._ref, self._device, limits=self._limits)[index]


class SafeTensorsHandle:
    """``safetensors.safe_open`` replacement: validated, targeted, lifetime-bound.

    Every ``get_tensor`` maps only that tensor's bytes; a CPU tensor >= 1 MiB is
    a zero-copy view whose mapping is released when the tensor is freed, smaller
    tensors and non-CPU reads are owning copies. Closing the handle releases
    nothing that is still in use, because nothing whole-file is held.
    """

    def __init__(self, path, framework: str = "pt", device="cpu", *, limits=None):
        if framework not in ("pt", "torch", "pytorch"):
            raise ValueError(f"safe_open supports framework='pt' only, got {framework!r}.")
        if limits is not None and not isinstance(limits, TensorLimits):
            raise TypeError("limits must be a TensorLimits instance")
        if isinstance(device, int) and not isinstance(device, bool):
            device = torch.device("cuda", device)
        self._device = torch.device(device)
        self._limits = _DEFAULT_LIMITS if limits is None else limits
        if sys.byteorder != "little":
            raise RuntimeError("safetensors data is little-endian; big-endian hosts are not supported.")
        self._layout = parse_safetensors(path, limits=self._limits)

    def __enter__(self) -> "SafeTensorsHandle":
        return self

    def __exit__(self, *exc) -> None:
        return None

    def keys(self) -> List[str]:
        """Tensor names, sorted like ``safetensors.safe_open.keys()``."""
        return sorted(self._layout.wire.tensors)

    def offset_keys(self) -> List[str]:
        """Tensor names in payload order, like ``safetensors.safe_open.offset_keys()``."""
        tensors = self._layout.wire.tensors
        return sorted(tensors, key=lambda name: tensors[name].begin)

    def metadata(self) -> Optional[Dict[str, str]]:
        metadata = self._layout.wire.metadata
        return None if metadata is None else dict(metadata)

    def _ref(self, name: str) -> TensorRef:
        layout = self._layout
        return TensorRef(name, layout.path, layout.wire.tensors[name], layout.identity, self._limits, layout)

    def get_tensor(self, name: str) -> torch.Tensor:
        return _load_one(self._ref(name), self._device, limits=self._limits)

    def get_slice(self, name: str) -> _SafeTensorsSlice:
        return _SafeTensorsSlice(self._ref(name), self._device, limits=self._limits)
