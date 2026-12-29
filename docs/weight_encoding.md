# Weight Encodings

A weight encoding is a stored weight format that the kernel decodes into codes of a plain weight dtype. `LayerConfig.weight_encoding` selects it; `b_dtype` stays the dtype of the decoded codes. Dequantization, weight scales, exponent offsets and MMA selection are therefore those of `b_dtype`, and an encoding only owns how the codes are stored.

| Encoding | Codes | Stored bits per weight | Stored unit |
|---|---|---|---|
| `none` | `b_dtype` | `b_dtype.num_bits` | packed codes |
| `prq2` | `float4e2m1` | 2 | 16-bit seed per 8 K |
| `prq3` | `float4e2m1` | 3 | 12-bit seed per 4 K |

## Data Path

1. **Python.** `humming.encoding.WEIGHT_ENCODINGS` maps each `WeightEncoding` to a `WeightEncodingSpec`. `LayerConfig.weight_storage_bits` comes from the spec and sizes the weight tensor, its padding, the SMEM stages and the tuning estimates of weight traffic. `transform_humming_tensors` calls `spec.repack` in place of the plain weight repack.
2. **Global to shared memory.** The loader copies the stored bytes unchanged; strides and TMA boxes use `kWeightStorageBits`.
3. **Shared memory to registers.** `S2RMemoryLoaderB::load_encoded` loads each lane's stored units and calls `WeightDecoder<kWeightEncoding>::decode`, which writes the words that the plain `b_dtype` path would have loaded into `regs_qb`. From there the mainloop is unchanged, so one decoder serves mma.sync (SM80/89/120), WGMMA RS (SM90) and the UMMA dequant path (SM100).

Native dequantization is off for encoded weights, so decoders emit the interleaved software-dequant layout. Encodings run with FP16/BF16 activations.

## Layout Contract

With 16-bit activations, a weight block covers 64 N x 16 K, its four 16 x 16 fragments f holding rows `64 * block + 16 * f + 8 * row_half + g`. Lane `4 * g + t` dequantizes, of every fragment, rows `g` and `g + 8` at K pairs `2t` and `2t + 8`.

An encoded block stores `storage_bits * 128` bytes. A `WeightDecoder` defines:

- `kStorageBits`: must equal `LayerConfig::kWeightStorageBits`.
- `kLaneBytes` and `lane_byte_offset(lane_id)`: the bytes a lane loads from its block. They are fragment-major, so a warp covering half of the block's N loads the first or second half.
- `decode<kNumWords>(units, words, lane_id)`: the plain words of the loaded fragments.

`WeightEncodingSpec.repack` must produce this layout, and `expand_repacked` emulates `decode` in PyTorch. `test_decoder_matches_plain_layout` checks every registered encoding: expanding the repacked units must equal the plain repack of `decode_codes`, bit for bit.

## Example: PRQ

PRQ ([arXiv 2612.11878](https://arxiv.org/abs/2612.11878)) derives FP4 codes from a seed `s` as the nibbles, least significant first, of `1664525 * s + 1013904223`. PRQ3 keeps the low 16 bits. A lane's E2M1 word of a fragment holds its register `r = (row half, K half)` in nibbles `r` (even K) and `r + 4` (odd K). That K pair is byte `t` (PRQ2) or byte `t % 2` (PRQ3) of the LCG word of the seed covering it.

- Every lane of a quad needs the same seeds, so the repack stores per `g` the seeds of the four fragments and four registers. Each lane loads them without shuffles and expands its own byte of each word: 4 IMADs and a few PRMT/LOP3 per fragment.
- A PRQ3 seed covers 4 K, so lanes with `t / 2 = h` need only half of the seeds, and the repack splits them by `h`.
- Seeds cannot encode zeros, so K must be a multiple of 32 without padding. Padded N rows are fine.

## Adding an Encoding

1. Add the name to `WeightEncoding` in `humming/config/enum.py` and `include/humming/utils/enum.cuh`.
2. Subclass `WeightEncodingSpec` in `humming/encoding/` and register it in `WEIGHT_ENCODINGS`. Give `code_dtype`, `storage_bits`, the constraints in `check`, and `random_weight`, `decode_codes`, `repack` and `expand_repacked`.
3. Specialize `WeightDecoder` in `include/humming/encoding/` and include its header from `decoder.cuh`.
4. Add kernel cases to `tests/kernels/humming/test_weight_encoding.py`. The layout test covers the new spec automatically.

## Formats and Extensions

Many low-bit formats fit the same contract, decoding stored units into codes or values in registers:

| Family | Examples | Decode | Needs beyond this contract |
|---|---|---|---|
| Computed codes | PRQ, QTIP 1MAD/3INST, EXL3 | a few IMADs per unit | FP16 output codes for QTIP/EXL3; a sliding bit window for trellis indices |
| Small lookup tables | Rubin LUT-B (3-bit index into 8 E4M3 values per 8 N x 64 K tile), NF4, any4 | table lookup, e.g. `PRMT` over an 8-entry byte table | a per-tile or per-row table tensor |
| Small vector codebooks | QuIP# E8P, IQ2_XXS, AQLM 2x8 | codebook lookup with sign bits | a 1-8 KiB codebook staged in SMEM |

Plain scalar formats such as GSQ's 2-bit grid or ternary weights already map to integer `b_dtype` weights and need no encoding.

Decode placement is the main performance lever:

- **Registers** (current): no extra SMEM traffic, but every lane of a quad and every warp sharing an N slice repeats the decode. It is cheapest while weight bandwidth bounds the GEMM.
- **SMEM transcode** (not implemented): a producer would decode once per CTA into the plain `b_dtype` SMEM layout. That amortizes expensive decoders over M and enables SS MMAs: for example, folding PRQ's signed E4M3 scales into the code signs gives NVFP4 for native block-scaled UMMA.
- **Native**: Rubin decodes LUT-B inside `tcgen05.mma` with the table in TMEM.

Tuning estimates of weight traffic use `weight_storage_bits`; a decode cost per encoding is not modeled yet.
