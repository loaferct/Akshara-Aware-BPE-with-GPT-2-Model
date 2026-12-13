"""Variant B -- akshara-aware BPE.

The atomic symbols handed to BPE are Devanagari *aksharas* (orthographic
syllables) rather than bytes or code points. Two consequences follow, and they are
the substance of the akshara claim:

1. **Covered-akshara integrity holds by construction.** Every inventory symbol is
   a complete akshara and a merge only concatenates existing symbols. No learned
   merge can therefore split an in-inventory unit. Out-of-inventory units take the
   explicitly measured byte-fallback path and may contain internal boundaries.

2. **The merge budget starts much further along.** Byte-level BPE must spend early
   merges rediscovering that these three bytes form one Devanagari code point and
   that this code point attaches to that one. Here that structure is given, so
   merges go straight to morphology and frequent word pieces.

**Script tiering** (spec 3.4). Devanagari runs take the akshara path. Latin,
digits and punctuation take the byte path, as do any aksharas absent from the
trained base inventory -- correct but expensive, and measured as the byte-fallback
rate rather than quietly ignored.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from nepbpe.config import TokenizerConfig
from nepbpe.core import BPETokenizer
from nepbpe.devanagari import contains_devanagari, segment_aksharas


def harvest_from_word_freqs(word_freqs: Dict[str, int]) -> Dict[str, int]:
    """Devanagari unit -> occurrence count, weighted by pre-token frequency.

    This is the harvest :meth:`AksharaBPE._build_base_vocab` ranks the inventory
    from; it is a pure function so that ``scripts/derive_inventory_cap.py`` uses
    exactly the same counts as training does.
    """
    counts: Dict[str, int] = {}
    for word, freq in word_freqs.items():
        for unit in segment_aksharas(word):
            if contains_devanagari(unit):
                counts[unit] = counts.get(unit, 0) + freq
    return counts


class AksharaBPE(BPETokenizer):
    """BPE whose base alphabet is a harvested inventory of aksharas plus bytes."""

    variant = "akshara"

    def __init__(self, config: Optional[TokenizerConfig] = None) -> None:
        super().__init__(config or TokenizerConfig(variant="akshara"))
        self._byte_ids: List[int] = []
        #: akshara surface string -> token id.
        self.akshara_inventory: Dict[str, int] = {}
        self._inventory_coverage: Optional[float] = None
        self._inventory_source_sha256: str = ""
        self._inventory_rule_record: Dict = {}

    # ------------------------------------------------------------------
    # Base inventory
    # ------------------------------------------------------------------

    def _build_base_vocab(self, word_freqs: Dict[str, int]) -> None:
        """Harvest the akshara inventory, then register bytes and aksharas.

        Harvesting runs off the pre-token frequency dictionary rather than off a
        second pass over the raw corpus. The two are equivalent -- pre-tokenization
        is lossless, so every akshara occurrence survives into some pre-token, and
        weighting each type by its pre-token count reproduces the corpus counts
        exactly -- but this way training needs only a single corpus pass, which
        matters at multi-GB scale. (:func:`nepbpe.devanagari.harvest_aksharas`
        exposes the direct-from-corpus version for inspection and testing.)
        """
        cfg = self.config

        counts = harvest_from_word_freqs(word_freqs)
        self._inventory_rule_record = {}

        if cfg.base_inventory_path:
            with open(cfg.base_inventory_path, encoding="utf-8") as fh:
                raw_inventory = json.load(fh)
            units = (
                raw_inventory.get("units")
                if isinstance(raw_inventory, dict)
                else raw_inventory
            )
            if not isinstance(units, list) or not all(isinstance(x, str) for x in units):
                raise ValueError(
                    "base_inventory_path must contain a JSON string list or an "
                    "object with a string-list 'units' field"
                )
            # Preserve the declared frequency order while rejecting duplicates,
            # empty strings, and non-Devanagari entries.
            kept = []
            seen = set()
            for unit in units:
                if unit and contains_devanagari(unit) and unit not in seen:
                    kept.append(unit)
                    seen.add(unit)
            self._inventory_source_sha256 = hashlib.sha256(
                Path(cfg.base_inventory_path).read_bytes()
            ).hexdigest()
        else:
            kept = [a for a, c in counts.items() if c >= cfg.akshara_min_frequency]
            # Deterministic order: most frequent first, ties broken lexicographically.
            # Frequency-first keeps the common aksharas at low ids, which is also what
            # makes the ``max_base_aksharas`` cap discard the least useful entries.
            kept.sort(key=lambda a: (-counts[a], a))
        # The base alphabet itself must fit inside the requested vocabulary.
        # Without this guard an unlimited inventory on a highly diverse corpus
        # can overshoot ``vocab_size`` before BPE learns a single merge.
        available = cfg.vocab_size - len(cfg.special_tokens) - 256
        if cfg.inventory_cap_rule:
            from nepbpe.inventory_rule import apply_config_rule

            kept, self._inventory_rule_record = apply_config_rule(
                counts, cfg, akshara_min_frequency=cfg.akshara_min_frequency
            )
        cap = min(cfg.max_base_aksharas or available, available)
        kept = kept[:cap]

        # Bytes are registered first so that byte ids are identical across both
        # variants at the same special-token configuration, which keeps the two
        # id spaces comparable when inspecting merges.
        self._byte_ids = [self._register(bytes([b])) for b in range(256)]

        self.akshara_inventory = {}
        for akshara in kept:
            self.akshara_inventory[akshara] = self._register(akshara.encode("utf-8"))

        total_occurrences = sum(counts.values())
        # An externally declared inventory may deliberately contain transfer
        # units absent from the shared merge-training corpus. They reserve base
        # slots but contribute zero to this corpus-specific coverage measure.
        covered = sum(counts.get(a, 0) for a in kept)
        self._inventory_coverage = (covered / total_occurrences) if total_occurrences else None

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------

    def _base_symbol_ids(self, pretoken: str) -> List[int]:
        inventory = self.akshara_inventory
        byte_ids = self._byte_ids
        out: List[int] = []
        for unit in segment_aksharas(pretoken):
            tid = inventory.get(unit)
            if tid is not None:
                out.append(tid)
            else:
                # Fallback tier: spell the unit out in bytes. Correct for any
                # input (preserving zero-UNK) but costs several tokens per unit.
                out.extend(byte_ids[b] for b in unit.encode("utf-8"))
        return out

    def _restore_runtime_state(self) -> None:
        self._byte_ids = [self._token_to_id[bytes([b])] for b in range(256)]
        self._inventory_source_sha256 = self.metadata.base_inventory_source_sha256

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    def byte_fallback_rate(self, text: str) -> float:
        """Fraction of Devanagari units in ``text`` that miss the inventory.

        Reported in the results table: it is the price the akshara design pays for
        a bounded base alphabet, and hiding it would overstate the variant.
        """
        seen, missed = self.byte_fallback_counts(text)
        return (missed / seen) if seen else 0.0

    def byte_fallback_counts(self, text: str) -> Tuple[int, int]:
        """``(devanagari_units, units_that_fell_back)`` for ``text``."""
        from nepbpe.pretokenize import normalize

        inventory = self.akshara_inventory
        seen = 0
        missed = 0
        for unit in segment_aksharas(normalize(text, self.config.normalization)):
            if contains_devanagari(unit):
                seen += 1
                if unit not in inventory:
                    missed += 1
        return seen, missed
