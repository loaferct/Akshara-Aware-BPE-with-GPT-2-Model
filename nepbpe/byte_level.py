"""Variant A -- byte-level BPE (the baseline the akshara variant must beat).

Following GPT-2 (Radford et al., 2019), the base alphabet is the 256 possible
UTF-8 byte values. This buys an unconditional **zero-UNK guarantee**: every byte
of every valid UTF-8 string maps to a base symbol, so no input is unrepresentable
and no ``<|unk|>`` is ever emitted.

The cost is severe for Devanagari. Every code point in the Devanagari block
(U+0900-U+097F) encodes to **three** UTF-8 bytes, so a single akshara such as
"क्षि" -- four code points -- arrives at the trainer as twelve separate symbols.
Before merges converge, Nepali text is fragmented roughly 3x harder than Latin
text is, and the merge budget has to be spent re-learning the script's own
composition rules from scratch. That fragmentation is what shows up as high
fertility in the results table, and it is precisely what Variant B removes by
starting from aksharas instead of bytes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from nepbpe.config import TokenizerConfig
from nepbpe.core import BPETokenizer


class ByteLevelBPE(BPETokenizer):
    """GPT-2 style byte-level BPE."""

    variant = "byte_level"

    def __init__(self, config: Optional[TokenizerConfig] = None) -> None:
        super().__init__(config or TokenizerConfig(variant="byte_level"))
        #: byte value -> token id; filled by :meth:`_build_base_vocab`.
        self._byte_ids: List[int] = []

    def _build_base_vocab(self, word_freqs: Dict[str, int]) -> None:
        """Register all 256 byte values as base symbols.

        Registered unconditionally rather than only for bytes observed in the
        corpus: the zero-UNK guarantee has to hold for *any* future input, not
        only for text resembling the training data.
        """
        self._byte_ids = [self._register(bytes([b])) for b in range(256)]

    def _base_symbol_ids(self, pretoken: str) -> List[int]:
        byte_ids = self._byte_ids
        return [byte_ids[b] for b in pretoken.encode("utf-8")]

    def _restore_runtime_state(self) -> None:
        """Rebuild ``_byte_ids`` after deserialisation."""
        self._byte_ids = [self._token_to_id[bytes([b])] for b in range(256)]

    def byte_fallback_rate(self, text: str) -> float:
        """Always 1.0: this variant represents everything as bytes by design.

        Present so the harness can call the same method on both variants.
        """
        return 1.0

    def byte_fallback_counts(self, text: str) -> Tuple[int, int]:
        """``(devanagari_units, units_spelled_in_bytes)``.

        Every akshara goes through the byte path here, so the two counts are equal
        and the rate is 1.0 by construction. Reporting it explicitly, rather than
        leaving the cell blank, is what makes the byte-fallback column comparable
        between the two variants.
        """
        from nepbpe.devanagari import contains_devanagari, segment_aksharas
        from nepbpe.pretokenize import normalize

        units = sum(
            1
            for unit in segment_aksharas(normalize(text, self.config.normalization))
            if contains_devanagari(unit)
        )
        return units, units
