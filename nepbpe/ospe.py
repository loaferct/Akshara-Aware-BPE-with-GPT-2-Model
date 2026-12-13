"""Controlled OSPE-style orthographic-syllable pair encoding.

The verified public description of OSPE is: segment into script-specific
orthographic syllables, then apply frequency-based pair merges.  This class uses
that design through the project's shared trainer.  For an isolated comparison it
also retains universal byte fallback, the shared NFC policy, and the shared
pre-tokenizer.  Those controls are deliberate adaptations, so results from this
class must be called ``OSPE-style`` rather than a bit-for-bit reproduction of the
2023 IEEE implementation.
"""

from __future__ import annotations

from typing import Optional

from nepbpe.akshara import AksharaBPE
from nepbpe.config import TokenizerConfig


class OSPEBPE(AksharaBPE):
    """Orthographic-syllable pair encoding under the common BPE interface."""

    variant = "ospe"

    def __init__(self, config: Optional[TokenizerConfig] = None) -> None:
        super().__init__(
            config
            or TokenizerConfig(
                variant="ospe", akshara_min_frequency=1, max_base_aksharas=0
            )
        )
