"""Unicode extended-grapheme-cluster BPE with universal byte fallback.

This is the matched generic-Unicode control requested by the revision protocol.
It changes only the protected base-unit segmenter: ``regex``'s ``\\X`` implements
Unicode extended grapheme clusters.  Corpus exposure, NFC policy,
pre-tokenization, inventory cap, byte fallback, merge trainer, tie-breaking, and
special-token accounting remain shared with the akshara condition.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import regex

from nepbpe.config import TokenizerConfig
from nepbpe.core import BPETokenizer
from nepbpe.devanagari import contains_devanagari

_EGC_RE = regex.compile(r"\X")


def segment_egcs(text: str) -> List[str]:
    """Return Unicode extended grapheme clusters losslessly."""
    return _EGC_RE.findall(text)


class EGCBPE(BPETokenizer):
    """BPE whose protected Devanagari base symbols are Unicode EGCs."""

    variant = "egc"

    def __init__(self, config: Optional[TokenizerConfig] = None) -> None:
        super().__init__(config or TokenizerConfig(variant="egc"))
        self._byte_ids: List[int] = []
        self.egc_inventory: Dict[str, int] = {}
        self._inventory_coverage: Optional[float] = None
        self._inventory_source_sha256: str = ""

    def _build_base_vocab(self, word_freqs: Dict[str, int]) -> None:
        if self.config.base_inventory_path:
            raise ValueError(
                "external inventories currently apply to orthographic-syllable "
                "conditions, not the Unicode-EGC control"
            )
        counts: Dict[str, int] = {}
        for word, freq in word_freqs.items():
            for unit in segment_egcs(word):
                if contains_devanagari(unit):
                    counts[unit] = counts.get(unit, 0) + freq

        kept = [
            unit
            for unit, count in counts.items()
            if count >= self.config.akshara_min_frequency
        ]
        kept.sort(key=lambda unit: (-counts[unit], unit))
        available = self.config.vocab_size - len(self.config.special_tokens) - 256
        cap = min(self.config.max_base_aksharas or available, available)
        kept = kept[:cap]

        self._byte_ids = [self._register(bytes([byte])) for byte in range(256)]
        self.egc_inventory = {
            unit: self._register(unit.encode("utf-8")) for unit in kept
        }
        total = sum(counts.values())
        covered = sum(counts[unit] for unit in kept)
        self._inventory_coverage = covered / total if total else None

    def _base_symbol_ids(self, pretoken: str) -> List[int]:
        out: List[int] = []
        for unit in segment_egcs(pretoken):
            token_id = self.egc_inventory.get(unit)
            if token_id is not None:
                out.append(token_id)
            else:
                out.extend(self._byte_ids[byte] for byte in unit.encode("utf-8"))
        return out

    def _restore_runtime_state(self) -> None:
        self._byte_ids = [self._token_to_id[bytes([byte])] for byte in range(256)]
        self._inventory_source_sha256 = self.metadata.base_inventory_source_sha256

    def byte_fallback_counts(self, text: str) -> Tuple[int, int]:
        from nepbpe.pretokenize import normalize

        seen = 0
        missed = 0
        for unit in segment_egcs(normalize(text, self.config.normalization)):
            if contains_devanagari(unit):
                seen += 1
                missed += int(unit not in self.egc_inventory)
        return seen, missed

    def byte_fallback_rate(self, text: str) -> float:
        seen, missed = self.byte_fallback_counts(text)
        return missed / seen if seen else 0.0
