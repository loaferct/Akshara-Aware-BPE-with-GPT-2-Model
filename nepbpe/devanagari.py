"""Devanagari script knowledge: character classes, akshara segmentation, integrity.

An *akshara* (orthographic syllable) is the unit a Nepali reader perceives as one
written sign. It is a base consonant or independent vowel, optionally carrying a
nukta, optionally joined to further consonants by virama (halant) into a conjunct,
and optionally followed by dependent vowel signs (matras) and by nasal/aspiration
marks (anusvara, chandrabindu, visarga).

Segmenting on aksharas -- rather than on code points or UTF-8 bytes -- is what
makes Variant B conjunct-safe by construction: if the atomic symbols handed to BPE
are whole aksharas, no merge can ever produce a token that severs a matra from its
base consonant.

Code point ranges follow the Unicode Devanagari block (U+0900-U+097F) plus the
Devanagari Extended usage of ZWJ/ZWNJ. Ranges are written out explicitly rather
than derived from ``unicodedata`` categories because the Unicode general category
of, for example, U+0903 DEVANAGARI SIGN VISARGA (Mc, a *spacing* combining mark)
does not by itself tell you it must not begin a token.
"""

from __future__ import annotations

from typing import List, Set

import regex as re

# --------------------------------------------------------------------------
# Character classes
# --------------------------------------------------------------------------

#: U+0900-U+097F, the main Devanagari block.
DEVANAGARI_BLOCK = (0x0900, 0x097F)

#: Independent (full) vowel letters, which can start an akshara on their own.
INDEPENDENT_VOWELS = "ऄ-औॠॡॲ-ॷ"

#: Consonant letters, including the nukta-composed forms U+0958-U+095F and the
#: Devanagari Extended consonants U+0979-U+097F.
CONSONANTS = "क-हक़-य़ॹ-ॿ"

#: Dependent vowel signs (matras). These are meaningless without a base and must
#: never begin a token -- that is exactly what the conjunct-integrity metric checks.
MATRAS = "ऺऻा-ौॎॏॕ-ॗॢॣ"

#: U+094D DEVANAGARI SIGN VIRAMA (halant): kills the inherent vowel and joins
#: consonants into conjuncts.
VIRAMA = "्"

#: U+093C DEVANAGARI SIGN NUKTA: modifies the preceding consonant.
NUKTA = "़"

#: Anusvara, chandrabindu, visarga, inverted chandrabindu, plus Vedic tone marks.
#: All attach to the akshara they follow.
SIGNS = "ऀ-ः॑-॔"

#: U+200C ZERO WIDTH NON-JOINER and U+200D ZERO WIDTH JOINER.
#:
#: These carry orthographic intent in Devanagari and are therefore preserved
#: verbatim, never stripped:
#:   * ``C + virama + ZWNJ + C`` requests the *explicit halant* form (the two
#:     consonants stay visually separate and therefore belong to two aksharas).
#:   * ``C + virama + ZWJ  + C`` requests the *joined/half* form.
#: Both controls stay attached to the material on their left.  ZWJ can continue a
#: conjunct; ZWNJ terminates it after the explicit-halant form.  Neither control
#: is emitted as a unit of its own.
ZWNJ = "‌"
ZWJ = "‍"
ZERO_WIDTH = ZWNJ + ZWJ

#: Devanagari digits U+0966-U+096F.
DEVANAGARI_DIGITS = "०-९"

#: Danda, double danda, and the abbreviation/high-spacing dot signs. These are
#: punctuation: they form their own units and never join an akshara.
DEVANAGARI_PUNCT = "।॥॰ॱ"

#: U+093D DEVANAGARI SIGN AVAGRAHA -- behaves as a standalone sign.
AVAGRAHA = "ऽ"

#: Any character that must attach to something on its *left*. A token that begins
#: with one of these has been cut out of the middle of an akshara.
_DEPENDENT_CHARS: Set[str] = set()
for _rng in (MATRAS, SIGNS):
    _i = 0
    while _i < len(_rng):
        if _i + 2 < len(_rng) and _rng[_i + 1] == "-":
            for _cp in range(ord(_rng[_i]), ord(_rng[_i + 2]) + 1):
                _DEPENDENT_CHARS.add(chr(_cp))
            _i += 3
        else:
            _DEPENDENT_CHARS.add(_rng[_i])
            _i += 1
_DEPENDENT_CHARS.add(VIRAMA)
_DEPENDENT_CHARS.add(NUKTA)

#: Frozen view used by :func:`is_dependent_char`.
DEPENDENT_CHARS = frozenset(_DEPENDENT_CHARS)


# --------------------------------------------------------------------------
# Akshara segmentation
# --------------------------------------------------------------------------

# An akshara is:
#     (independent vowel | consonant nukta?)          -- the base
#     (virama ZWJ? consonant nukta?)*                 -- conjunct continuation
#     (virama [ZWJ|ZWNJ]?)?                           -- trailing explicit halant
#     matra*                                          -- dependent vowel signs
#     sign*                                           -- anusvara / visarga / etc.
#     [ZWJ|ZWNJ]*                                     -- trailing joiner control
#
# The trailing joiner clause matters for input like "राष्ट्र<ZWNJ>पति", where the
# ZWNJ follows a complete consonant rather than a virama. Without it the joiner
# would be segmented as a unit of its own, putting a token boundary in front of a
# zero-width control that is orthographically part of the akshara to its left.
_AKSHARA_PATTERN = (
    rf"(?:[{INDEPENDENT_VOWELS}]|[{CONSONANTS}][{NUKTA}]?)"
    # ZWNJ deliberately does not occur in this continuation clause: it blocks
    # conjunct formation.  It is consumed by the trailing-halant clause below,
    # after which the next consonant begins a new akshara.  This matches UAX #29
    # extended grapheme clusters for sequences such as ``क्‌ष``.
    rf"(?:[{VIRAMA}][{ZWJ}]?[{CONSONANTS}][{NUKTA}]?)*"
    rf"(?:[{VIRAMA}][{ZERO_WIDTH}]?)?"
    rf"[{MATRAS}]*"
    rf"[{SIGNS}]*"
    rf"[{ZERO_WIDTH}]*"
)

# Fallbacks keep segmentation *total* and lossless: Devanagari digits and
# punctuation stand alone, and any leftover character (including a stray combining
# mark in malformed input, or a non-Devanagari character) becomes its own unit.
_SEGMENT_RE = re.compile(
    rf"{_AKSHARA_PATTERN}"
    rf"|[{DEVANAGARI_DIGITS}]"
    rf"|[{DEVANAGARI_PUNCT}{AVAGRAHA}]"
    rf"|.",
    re.DOTALL,
)

_DEVANAGARI_CHAR_RE = re.compile(rf"[{chr(DEVANAGARI_BLOCK[0])}-{chr(DEVANAGARI_BLOCK[1])}]")


def segment_aksharas(text: str) -> List[str]:
    """Split ``text`` into aksharas (and single units for everything else).

    The segmentation is **lossless**: ``"".join(segment_aksharas(t)) == t`` for
    every string ``t``. This is asserted in the test suite, because losing a
    character here would silently break round-trip fidelity downstream.
    """
    return _SEGMENT_RE.findall(text)


def akshara_boundaries(text: str) -> List[int]:
    """Character offsets at which ``text`` may be cut without breaking an akshara.

    Returns offsets starting at 0 and excluding ``len(text)``, matching the
    convention of ``EvaluableTokenizer.token_boundaries``.
    """
    bounds: List[int] = []
    pos = 0
    for unit in segment_aksharas(text):
        bounds.append(pos)
        pos += len(unit)
    return bounds


def contains_devanagari(text: str) -> bool:
    """True if ``text`` contains at least one character in the Devanagari block."""
    return _DEVANAGARI_CHAR_RE.search(text) is not None


_CONJUNCT_RE = re.compile(rf"[{VIRAMA}][{ZERO_WIDTH}]?[{CONSONANTS}]")


def is_conjunct(unit: str) -> bool:
    """True if ``unit`` is a Devanagari conjunct akshara.

    A conjunct contains a virama followed, *inside the same unit*, by a
    consonant, with at most one ZWJ/ZWNJ in between: ``क्ष``, ``ष्ट्र``, ``त्र``
    and the half-form ``क्‍ष`` (ZWJ) are conjuncts. A final halant with nothing
    after it (``क्``) is not, and neither are ``कि`` or ``ॐ``.

    ``conjunct_integrity`` in :mod:`nepbpe.metrics` measures boundaries inside
    *any* akshara and has no conjunct notion of its own, so this is the only
    definition in the project. It is applied to units produced by
    :func:`segment_aksharas`; since the segmenter ends an akshara at
    ``virama + ZWNJ``, the explicit-halant form ``क्‌ष`` arrives as two units
    and neither is a conjunct.
    """
    return _CONJUNCT_RE.search(unit) is not None


def is_dependent_char(ch: str) -> bool:
    """True if ``ch`` must attach to a base on its left (matra, virama, sign...)."""
    return ch in DEPENDENT_CHARS


def harvest_aksharas(corpus_iter, min_frequency: int = 1, progress: bool = False):
    """Build the base akshara inventory from a corpus, with type frequencies.

    Run *before* BPE training (spec 3.4) so the inventory covers as much of the
    training distribution as possible; whatever is left over falls back to bytes
    at encode time and is reported as the byte-fallback rate.

    Returns a ``dict`` mapping akshara string -> occurrence count, containing only
    units that are Devanagari (others are handled by the fallback path).
    """
    from collections import Counter

    counts: Counter = Counter()
    iterator = corpus_iter
    if progress:
        from tqdm import tqdm

        iterator = tqdm(corpus_iter, desc="harvest aksharas", unit="line")
    for line in iterator:
        for unit in segment_aksharas(line):
            if _DEVANAGARI_CHAR_RE.search(unit) is not None:
                counts[unit] += 1
    if min_frequency > 1:
        counts = Counter({k: v for k, v in counts.items() if v >= min_frequency})
    return dict(counts)
