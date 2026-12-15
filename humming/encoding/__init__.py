from humming.config.enum import WeightEncoding
from humming.encoding.base import WeightEncodingSpec
from humming.encoding.prq import PRQ2, PRQ3

WEIGHT_ENCODINGS: dict[WeightEncoding, WeightEncodingSpec] = {spec.encoding: spec for spec in (PRQ2, PRQ3)}


def get_weight_encoding(encoding: WeightEncoding | str) -> WeightEncodingSpec | None:
    """The spec of a weight encoding, or None for plain ``b_dtype`` weights."""
    return WEIGHT_ENCODINGS.get(WeightEncoding(encoding))


__all__ = ["WEIGHT_ENCODINGS", "WeightEncoding", "WeightEncodingSpec", "get_weight_encoding"]
