"""nepbpe -- a from-scratch BPE tokenizer for Nepali (Devanagari).

Two variants share one training core and one interface:

* :mod:`nepbpe.byte_level` -- GPT-2 style byte-level BPE (Radford et al., 2019).
* :mod:`nepbpe.akshara`    -- akshara-aware BPE whose atomic units are Devanagari
  orthographic syllables, so no merge can ever split a matra from its base
  consonant or break a conjunct.

The BPE algorithm itself follows Sennrich et al. (2016).

Nothing in this package wraps an existing tokenizer library. The only third-party
import in the core is ``regex`` (for Unicode property classes in pre-tokenization).
"""

from nepbpe.base import (
    DEFAULT_SPECIAL_TOKENS,
    BaseTokenizer,
    TrainingMetadata,
)
from nepbpe.akshara import AksharaBPE
from nepbpe.byte_level import ByteLevelBPE
from nepbpe.config import TokenizerConfig
from nepbpe.egc import EGCBPE
from nepbpe.ospe import OSPEBPE

__all__ = [
    "AksharaBPE",
    "BaseTokenizer",
    "ByteLevelBPE",
    "EGCBPE",
    "DEFAULT_SPECIAL_TOKENS",
    "TokenizerConfig",
    "TrainingMetadata",
    "OSPEBPE",
    "load_tokenizer",
]

__version__ = "0.2.0"


def load_tokenizer(path: str):
    """Load a saved tokenizer of either variant, dispatching on ``variant``."""
    import json

    with open(path, "r", encoding="utf-8") as fh:
        variant = json.load(fh)["config"]["variant"]
    if variant == "byte_level":
        return ByteLevelBPE.load(path)
    if variant == "akshara":
        return AksharaBPE.load(path)
    if variant == "egc":
        return EGCBPE.load(path)
    if variant == "ospe":
        return OSPEBPE.load(path)
    raise ValueError(f"unknown tokenizer variant in {path!r}: {variant!r}")
