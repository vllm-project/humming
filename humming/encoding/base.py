import abc
from typing import TYPE_CHECKING

import torch

from humming import dtypes
from humming.config.enum import WeightEncoding
from humming.device import current_device

if TYPE_CHECKING:
    from humming.config import LayerConfig


class WeightEncodingSpec(abc.ABC):
    """A stored weight format that the kernel decodes into codes of ``code_dtype``.

    An encoded layer keeps ``b_dtype == code_dtype``, so dequantization, weight scales and
    MMA selection are those of the plain dtype. The encoding owns only the storage:
    ``storage_bits`` per weight, the repack into the kernel layout, and the kernel's
    ``WeightDecoder`` (``include/humming/encoding``), which expands the stored units in
    registers into the words that the plain ``code_dtype`` layout loads.
    """

    encoding: WeightEncoding
    code_dtype: dtypes.DataType
    storage_bits: int

    def check(self, config: "LayerConfig") -> None:
        """Assert that the kernel decoder supports ``config``."""
        name = self.encoding.value
        assert config.b_dtype == self.code_dtype, f"{name} weights require b_dtype {self.code_dtype}"
        # Decoders run in the 16-bit activation register path.
        is_16_bit_activation = config.a_dtype in (dtypes.float16, dtypes.bfloat16)
        assert is_16_bit_activation, f"{name} weights require 16-bit activations"
        assert not current_device.is_ppu, f"{name} weights are not supported on PPU"

    @abc.abstractmethod
    def random_weight(self, shape: tuple[int, ...], shape_k: int, device: torch.device | str) -> torch.Tensor:
        """A random stored weight ``[*shape, K * storage_bits / 32]`` int32."""

    @abc.abstractmethod
    def decode_codes(self, weight: torch.Tensor) -> torch.Tensor:
        """The integer codes ``[..., K]`` of a stored weight ``[..., K * storage_bits / 32]``."""

    @abc.abstractmethod
    def repack(self, weight: torch.Tensor, padded_shape_n: int) -> torch.Tensor:
        """Repack a stored weight ``[E?, N, K * storage_bits / 32]`` into the kernel layout."""

    @abc.abstractmethod
    def expand_repacked(self, repacked: torch.Tensor) -> torch.Tensor:
        """Emulate the kernel decoder: the plain ``code_dtype`` kernel-layout words of ``repacked``.

        For any stored weight ``w``, ``expand_repacked(repack(w, N))`` must equal the
        ``transform_humming_weight`` repack of ``decode_codes(w)``.
        """
