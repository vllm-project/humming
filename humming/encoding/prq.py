"""PRQ: FP4 E2M1 weights stored as pseudo-random seeds (arXiv 2612.11878).

A PRQ2 seed (16 bits) expands into eight E2M1 codes and a PRQ3 seed (12 bits)
into four: the codes are the nibbles, least significant first, of the 32-bit
LCG word ``1664525 * seed + 1013904223``, of which PRQ3 keeps the low 16 bits.
Each row stores its seeds as a little-endian byte stream: PRQ2 as uint16
seeds, PRQ3 as 24-bit containers of two seeds (``even | odd << 12``).
"""

import torch

from humming import dtypes
from humming.config.enum import WeightEncoding
from humming.encoding.base import WeightEncodingSpec

LCG_MUL = 1664525
LCG_ADD = 1013904223


class PrqEncoding(WeightEncodingSpec):
    code_dtype = dtypes.float4e2m1

    def __init__(self, encoding: WeightEncoding, seed_bits: int, codes_per_seed: int):
        self.encoding = encoding
        self.seed_bits = seed_bits
        self.codes_per_seed = codes_per_seed
        self.storage_bits = seed_bits // codes_per_seed

    def check(self, config) -> None:
        super().check(config)
        assert not config.has_zero_point, "PRQ weights do not support zero points"
        # Seeds cannot encode zeros, so the stored weight must need no K padding.
        assert (config.shape_k - config.pad_shape_k) % 32 == 0, "PRQ weights require K divisible by 32"

    def unpack_seeds(self, weight: torch.Tensor) -> torch.Tensor:
        """int64 seeds ``[..., K / codes_per_seed]`` of a stored seed stream."""
        data = weight.contiguous().view(torch.uint8).to(torch.int64)
        if self.seed_bits == 16:
            data = data.unflatten(-1, (-1, 2))
            return data[..., 0] | (data[..., 1] << 8)
        data = data.unflatten(-1, (-1, 3))
        container = data[..., 0] | (data[..., 1] << 8) | (data[..., 2] << 16)
        return torch.stack((container & 0xFFF, container >> 12), -1).flatten(-2)

    def pack_seeds(self, seeds: torch.Tensor) -> torch.Tensor:
        """Pack seeds ``[..., S]`` into the int32 seed stream ``[..., S * seed_bits / 32]``."""
        seeds = seeds.to(torch.int64)
        if self.seed_bits == 16:
            data = torch.stack((seeds & 0xFF, seeds >> 8), -1)
        else:
            container = seeds[..., 0::2] | (seeds[..., 1::2] << 12)
            data = torch.stack((container & 0xFF, (container >> 8) & 0xFF, container >> 16), -1)
        return data.flatten(-2).to(torch.uint8).contiguous().view(torch.int32)

    def random_weight(self, shape, shape_k, device):
        num_seeds = shape_k // self.codes_per_seed
        return self.pack_seeds(torch.randint(0, 1 << self.seed_bits, (*shape, num_seeds), device=device))

    def decode_codes(self, weight):
        words = (LCG_MUL * self.unpack_seeds(weight) + LCG_ADD) & 0xFFFFFFFF
        shifts = torch.arange(self.codes_per_seed, device=words.device) * 4
        return ((words.unsqueeze(-1) >> shifts) & 0xF).flatten(-2).to(torch.uint8)

    def repack(self, weight, padded_shape_n):
        """Group the seeds by the lane quads that expand them.

        Like other weights, the result holds one unit per 16 K and 64 N. The kernel
        gives each lane the E2M1 word of rows (g, g + 8) and K pairs (2t, 2t + 8) of
        every 16 x 16 fragment, with g = lane / 4 and t = lane % 4. Every lane of a
        quad needs the same seeds, so a unit stores per g the seeds of its four
        fragments f and four registers r = (row half, K half). PRQ3 lanes with t / 2 = h
        need only the seeds 2 * (K half) + h, so they are split by h.
        """
        is_moe = weight.ndim == 3
        weight = weight if is_moe else weight.unsqueeze(0)
        seeds = self.unpack_seeds(weight)
        num_experts, shape_n, num_seeds = seeds.shape
        seeds = torch.nn.functional.pad(seeds, (0, 0, 0, padded_shape_n - shape_n))
        shape_k = num_seeds * self.codes_per_seed
        assert shape_k % 32 == 0, "PRQ weights require K divisible by 32"
        # Rows n = 64 * block + 16 * f + 8 * row_half + g.
        seeds = seeds.view(num_experts, padded_shape_n // 64, 4, 2, 8, shape_k // 16, -1)
        if self.seed_bits == 16:
            # Seeds k = 2 * chunk + k_half -> [E, chunk, block, g, f, row_half, k_half].
            seeds = seeds.permute(0, 5, 1, 4, 2, 3, 6)
        else:
            # Seeds k = 4 * chunk + 2 * k_half + h -> [E, chunk, block, g, h, f, row_half, k_half].
            seeds = seeds.unflatten(-1, (2, 2)).permute(0, 5, 1, 4, 7, 2, 3, 6)
        repacked = self.pack_seeds(seeds.reshape(num_experts, shape_k // 16, -1))
        return repacked if is_moe else repacked.squeeze(0)

    def expand_repacked(self, repacked):
        seeds = self.unpack_seeds(repacked)
        if self.seed_bits == 16:
            seeds = seeds.unflatten(-1, (-1, 8, 1, 4, 4)).expand(*seeds.shape[:-1], -1, 8, 4, 4, 4)
        else:
            # [block, g, t / 2, f, r] -> lanes t = 2 * (t / 2) + t % 2.
            seeds = seeds.unflatten(-1, (-1, 8, 2, 1, 4, 4)).expand(*seeds.shape[:-1], -1, 8, 2, 2, 4, 4)
            seeds = seeds.flatten(-4, -3)
        # seeds: [..., block, g, t, f, r]; lane t takes byte t (PRQ2) or t % 2 (PRQ3) of each word.
        lane_t = torch.arange(4, device=seeds.device).view(4, 1, 1)
        byte_index = lane_t if self.seed_bits == 16 else lane_t % 2
        words = (LCG_MUL * seeds + LCG_ADD) & 0xFFFFFFFF
        pairs = (words >> (8 * byte_index)) & 0xFF
        # Register r keeps its even K code in nibble r and its odd K code in nibble r + 4.
        shifts = 4 * torch.arange(4, device=seeds.device)
        expanded = (((pairs & 0xF) << shifts) | ((pairs >> 4) << (shifts + 16))).sum(-1).flatten(-4)
        return torch.where(expanded >= 1 << 31, expanded - (1 << 32), expanded).to(torch.int32)


PRQ2 = PrqEncoding(WeightEncoding.PRQ2, seed_bits=16, codes_per_seed=8)
PRQ3 = PrqEncoding(WeightEncoding.PRQ3, seed_bits=12, codes_per_seed=4)
