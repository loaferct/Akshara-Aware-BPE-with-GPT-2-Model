"""Pre-tokenization: cutting text into units that merges may never cross.

BPE (Sennrich et al., 2016) merges the most frequent adjacent symbol pair. Without
a pre-tokenization step it happily learns merges that span whitespace and word
boundaries, which wrecks both interpretability and downstream behaviour. GPT-2
(Radford et al., 2019) fixed this with a regex that carves text into word-like
chunks; we keep that idea but make the pattern script-aware.

The default pattern separates Devanagari runs, other-script (Latin) runs, digits,
and punctuation into distinct pre-token classes. That matters for code-mixed
Nepali-English text: with GPT-2's ``\\p{L}+`` a string like "नेपालKathmandu" becomes
one pre-token spanning two scripts, which then forces the akshara path and the
byte path into the same merge chain.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Dict, Iterable, Iterator, List, Optional

import regex as re

#: GPT-2's original pattern (Radford et al., 2019), kept for comparison runs.
GPT2_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?\p{L}+"
    r"| ?\p{N}+"
    r"| ?[^\s\p{L}\p{N}]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

#: Devanagari letters and combining marks, plus ZWJ (U+200D) and ZWNJ (U+200C),
#: which carry conjunct intent and must stay inside the run they join.
#:
#: The ``&&`` set intersection requires the ``regex`` module's V1 behaviour, which
#: the pattern below enables inline with ``(?V1)``.
_DEV_LETTER = "[[\\p{Devanagari}&&[\\p{L}\\p{M}]]‌‍]"

#: Project default. Alternation order matters: numbers are tried before letters so
#: Devanagari digits (U+0966-U+096F) are classed as numbers rather than swept into
#: a Devanagari word run, and the danda (U+0964) falls through to punctuation.
#: Letters of every *other* script. Devanagari is subtracted deliberately.
#:
#: Without the subtraction this alternative silently breaks aksharas apart. Once a
#: non-Devanagari letter starts a ``\p{L}+`` run, the run keeps consuming
#: Devanagari *consonants* (they are ``\p{L}``) but stops dead at the first matra
#: (``\p{M}``) -- so "महŒवपूर्ण", a real mojibake spelling of महत्वपूर्ण found in
#: this corpus, pre-tokenizes as "मह" | "Œवप" | "ूर्ण", cutting the matra off its
#: base consonant *before* BPE ever runs. No merge rule can repair that, so the
#: akshara variant's conjunct-integrity guarantee depends on this subtraction.
_OTHER_LETTER = "[\\p{L}--[\\p{Devanagari}]]"

DEVANAGARI_AWARE_PATTERN = (
    r"(?V1)"
    r"'s|'t|'re|'ve|'m|'ll|'d"
    # Use every Unicode Number (N), not only decimal digits (Nd).  The narrower
    # class made the regex silently omit fractions such as ½ and ¾ because the
    # punctuation alternative also excludes all numbers.  A tokenizer regex
    # must be total: dropping one character corrupts round-trip and every later
    # byte offset in the document.
    r"| ?\p{N}+"
    rf"| ?{_DEV_LETTER}+"
    rf"| ?{_OTHER_LETTER}+"
    r"| ?[^\s\p{L}\p{N}]+"
    r"|\s+(?!\S)"
    r"|\s+"
    # Defensive totality fallback for any code point not covered by a Unicode
    # class above. Newlines are already consumed by the whitespace alternatives.
    r"|."
)

_COMPILED: Dict[str, "re.Pattern"] = {}


def compile_pattern(pattern: str) -> "re.Pattern":
    """Compile and memoise a pre-tokenization pattern."""
    compiled = _COMPILED.get(pattern)
    if compiled is None:
        compiled = re.compile(pattern)
        _COMPILED[pattern] = compiled
    return compiled


def normalize(text: str, form: str = "NFC") -> str:
    """Apply Unicode normalization (spec 2: NFC before any processing).

    NFC composes, for example, U+0928 U+093C (NA + NUKTA) into U+0929 where a
    precomposed form exists, so the same visual akshara is not learned twice under
    two different code point sequences.

    ZWJ (U+200D) and ZWNJ (U+200C) are deliberately **not** stripped: NFC leaves
    them alone, and they select between the joined and explicit-halant renderings
    of a conjunct. Removing them would change the text.
    """
    if form == "none":
        return text
    return unicodedata.normalize(form, text)


def pretokenize(text: str, pattern: str = DEVANAGARI_AWARE_PATTERN) -> List[str]:
    """Split ``text`` into pre-tokens.

    The split is lossless -- ``"".join(pretokenize(t)) == t`` -- which is what
    makes end-to-end round-trip fidelity possible.
    """
    return compile_pattern(pattern).findall(text)


def build_word_frequencies(
    corpus_iter: Iterable[str],
    pattern: str = DEVANAGARI_AWARE_PATTERN,
    normalization: str = "NFC",
    min_frequency: int = 1,
    progress: bool = False,
) -> Dict[str, int]:
    """Fold a corpus into a pre-token -> count dictionary.

    This is the key efficiency *and* determinism structure of the whole trainer
    (spec 3.2): BPE cost then scales with the number of unique pre-token **types**
    rather than with corpus length, and iteration order is under our control
    instead of being inherited from the order documents happened to arrive in.
    """
    counts: Counter = Counter()
    compiled = compile_pattern(pattern)
    iterator: Iterable[str] = corpus_iter
    if progress:
        from tqdm import tqdm

        iterator = tqdm(corpus_iter, desc="pre-tokenize", unit="doc")
    for line in iterator:
        counts.update(compiled.findall(normalize(line, normalization)))
    if min_frequency > 1:
        return {k: v for k, v in counts.items() if v >= min_frequency}
    return dict(counts)


# --------------------------------------------------------------------------
# Parallel pre-tokenization
# --------------------------------------------------------------------------
# Pre-tokenizing several GB of text is embarrassingly parallel: each worker folds
# its own chunk into a local Counter and the parent sums them. Summing Counters is
# associative and commutative over integers, so the result does not depend on the
# number of workers or on completion order -- determinism is preserved.

_WORKER_PATTERN: Optional[str] = None
_WORKER_NORM: str = "NFC"


def _worker_init(pattern: str, normalization: str) -> None:
    global _WORKER_PATTERN, _WORKER_NORM
    _WORKER_PATTERN = pattern
    _WORKER_NORM = normalization
    compile_pattern(pattern)


def _worker_count(chunk: List[str]) -> Counter:
    assert _WORKER_PATTERN is not None
    compiled = compile_pattern(_WORKER_PATTERN)
    local: Counter = Counter()
    for line in chunk:
        local.update(compiled.findall(normalize(line, _WORKER_NORM)))
    return local


def _chunked(iterable: Iterable[str], size: int) -> Iterator[List[str]]:
    chunk: List[str] = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def build_word_frequencies_parallel(
    corpus_iter: Iterable[str],
    pattern: str = DEVANAGARI_AWARE_PATTERN,
    normalization: str = "NFC",
    min_frequency: int = 1,
    num_workers: int = 0,
    chunk_size: int = 2000,
    progress: bool = False,
) -> Dict[str, int]:
    """Multiprocess version of :func:`build_word_frequencies`.

    Falls back to the serial path when only one worker is available.
    """
    import multiprocessing as mp
    import os

    if num_workers <= 0:
        num_workers = os.cpu_count() or 1
    if num_workers == 1:
        return build_word_frequencies(
            corpus_iter, pattern, normalization, min_frequency, progress
        )

    counts: Counter = Counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=num_workers, initializer=_worker_init, initargs=(pattern, normalization)
    ) as pool:
        results = pool.imap_unordered(_worker_count, _chunked(corpus_iter, chunk_size))
        if progress:
            from tqdm import tqdm

            results = tqdm(results, desc=f"pre-tokenize x{num_workers}", unit="chunk")
        for local in results:
            counts.update(local)

    if min_frequency > 1:
        return {k: v for k, v in counts.items() if v >= min_frequency}
    return dict(counts)
