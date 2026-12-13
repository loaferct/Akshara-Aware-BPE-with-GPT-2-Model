"""Intrinsic tokenizer metrics, script-aware where Devanagari demands it.

Every metric here takes an object satisfying ``EvaluableTokenizer``, so our
from-scratch variants, SentencePiece, HuggingFace tokenizers and tiktoken all go
through identical measurement code. Where a baseline cannot supply what a metric
needs (faithful token offsets, for instance), the metric returns ``None`` and the
harness reports N/A rather than substituting a guess.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from collections import Counter
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from nepbpe.devanagari import contains_devanagari, segment_aksharas
from nepbpe.pretokenize import normalize


# --------------------------------------------------------------------------
# Compression / fertility
# --------------------------------------------------------------------------


def count_words(text: str) -> int:
    """Whitespace-delimited word count, the denominator of fertility."""
    return len(text.split())


def corpus_counts(tokenizer, documents: Iterable[str]) -> Dict[str, int]:
    """Single pass collecting the raw quantities the ratio metrics need."""
    n_tokens = 0
    n_words = 0
    n_chars = 0
    n_bytes = 0
    n_docs = 0
    for doc in documents:
        n_tokens += len(tokenizer.encode(doc))
        n_words += count_words(doc)
        n_chars += len(doc)
        n_bytes += len(doc.encode("utf-8"))
        n_docs += 1
    return {
        "tokens": n_tokens,
        "words": n_words,
        "chars": n_chars,
        "bytes": n_bytes,
        "documents": n_docs,
    }


def fertility(counts: Dict[str, int]) -> Optional[float]:
    """Mean subword tokens per whitespace word. Lower is better.

    The headline metric: it is what determines how much of a model's context
    window a given amount of Nepali actually consumes.
    """
    return counts["tokens"] / counts["words"] if counts["words"] else None


def bytes_per_token(counts: Dict[str, int]) -> Optional[float]:
    return counts["bytes"] / counts["tokens"] if counts["tokens"] else None


def chars_per_token(counts: Dict[str, int]) -> Optional[float]:
    return counts["chars"] / counts["tokens"] if counts["tokens"] else None


def normalized_sequence_length(
    counts: Dict[str, int], reference_counts: Dict[str, int]
) -> Optional[float]:
    """Sequence length relative to a fixed reference tokenizer.

    NSL < 1 means this tokenizer encodes the same text in fewer tokens than the
    reference. The reference is stated explicitly in the results table, since NSL
    is meaningless without it.
    """
    ref = reference_counts["tokens"]
    return counts["tokens"] / ref if ref else None


# --------------------------------------------------------------------------
# Nepali-specific metrics
# --------------------------------------------------------------------------


def token_parity(
    tokenizer, nepali_lines: Sequence[str], english_lines: Sequence[str]
) -> Optional[Dict[str, float]]:
    """Tokens(Nepali) / tokens(English) over aligned sentence pairs.

    Quantifies the penalty a Nepali speaker pays against an English speaker for the
    same content: at parity 3.0, the same message costs three times the context and
    (on per-token pricing) three times as much. Reported as the mean of per-pair
    ratios, which weights every sentence pair equally, alongside the corpus-level
    ratio of totals.
    """
    if len(nepali_lines) != len(english_lines):
        raise ValueError("parallel sides are not aligned")
    ratios: List[float] = []
    total_npi = 0
    total_eng = 0
    for npi, eng in zip(nepali_lines, english_lines):
        n = len(tokenizer.encode(npi))
        e = len(tokenizer.encode(eng))
        total_npi += n
        total_eng += e
        if e:
            ratios.append(n / e)
    if not ratios:
        return None
    mean = sum(ratios) / len(ratios)
    variance = sum((r - mean) ** 2 for r in ratios) / len(ratios)
    return {
        "parity_mean": mean,
        "parity_std": math.sqrt(variance),
        "parity_corpus": total_npi / total_eng if total_eng else float("nan"),
        "pairs": float(len(ratios)),
    }


def _akshara_index(text: str) -> Tuple[List[int], List[bool]]:
    """Byte offsets of akshara starts and whether each unit is Devanagari."""
    starts: List[int] = []
    is_dev: List[bool] = []
    offset = 0
    for unit in segment_aksharas(text):
        starts.append(offset)
        is_dev.append(contains_devanagari(unit))
        offset += len(unit.encode("utf-8"))
    return starts, is_dev


def _metric_source_text(tokenizer, text: str) -> str:
    """Return the surface whose byte offsets a tokenizer reports.

    ``BPETokenizer.token_boundaries`` operates after its configured Unicode
    normalization. External wrappers report offsets against their original input.
    Normalizing only our own source here prevents false boundary violations on
    canonically equivalent, non-NFC input.
    """
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    config = getattr(inner, "config", None)
    form = getattr(config, "normalization", "none")
    return normalize(text, form) if form != "none" else text


def conjunct_integrity(tokenizer, documents: Iterable[str]) -> Optional[Dict[str, float]]:
    """Measure token-boundary validity and whole-akshara preservation.

    A token that begins partway through an akshara has severed a matra from its
    base consonant, or cut a virama-joined conjunct in half. Formally: segment the
    text into aksharas, take the byte offsets at which the tokenizer starts each
    token, and count the ones that are not akshara starts.

    Boundaries are compared in byte space because a byte-level tokenizer can place
    a boundary in the middle of a character -- which is a violation to be counted,
    not an inconvenience to be smoothed over.

    ``integrity`` is the legacy token-level measure: the fraction of token starts
    inside Devanagari text that coincide with an akshara start. Because that value
    depends partly on token granularity, the result also contains
    ``akshara_preservation``: the fraction of Devanagari aksharas with no token
    boundary anywhere in their interior. The latter has an akshara denominator
    and cannot reward a tokenizer merely for producing fewer tokens.

    Returns ``None`` when the tokenizer cannot report faithful offsets. The
    token-level denominator includes only tokens that begin inside Devanagari text
    so Latin and punctuation cannot dilute it.

    When the tokenizer exposes an akshara inventory, violations are additionally
    split by cause. This matters for interpreting the akshara variant: its design
    claim is that *merges* never split an akshara, while the byte-fallback tier
    unavoidably does. Attributing each violation to one or the other turns that
    claim into something the harness checks rather than something the reader has
    to take on trust -- ``violations_from_merges`` should be exactly 0.
    """
    inventory = getattr(tokenizer, "akshara_inventory", None)
    if inventory is None:
        inner = getattr(tokenizer, "tokenizer", None)
        inventory = getattr(inner, "akshara_inventory", None)

    dev_tokens = 0
    violations = 0
    from_fallback = 0
    dev_aksharas = 0
    split_aksharas = 0
    for doc in documents:
        bounds = tokenizer.token_boundaries(doc)
        if bounds is None:
            return None
        source = _metric_source_text(tokenizer, doc)
        starts, is_dev = _akshara_index(source)
        if not starts:
            continue
        units = segment_aksharas(source)
        source_bytes = len(source.encode("utf-8"))
        ends = starts[1:] + [source_bytes]
        unique_bounds = sorted(set(bounds))

        # Unit-level preservation: one akshara counts once even when several byte
        # fragments begin inside it.
        for start, end, unit_is_dev in zip(starts, ends, is_dev):
            if not unit_is_dev:
                continue
            dev_aksharas += 1
            pos = bisect_right(unique_bounds, start)
            if pos < len(unique_bounds) and unique_bounds[pos] < end:
                split_aksharas += 1

        for offset in bounds:
            idx = bisect_right(starts, offset) - 1
            if idx < 0 or not is_dev[idx]:
                continue
            dev_tokens += 1
            if offset != starts[idx]:
                violations += 1
                if inventory is not None and units[idx] not in inventory:
                    from_fallback += 1
    if dev_tokens == 0:
        return None
    result = {
        "devanagari_tokens": float(dev_tokens),
        "violations": float(violations),
        "violation_rate": violations / dev_tokens,
        "integrity": 1.0 - violations / dev_tokens,
        "devanagari_aksharas": float(dev_aksharas),
        "split_aksharas": float(split_aksharas),
        "akshara_split_rate": split_aksharas / dev_aksharas,
        "akshara_preservation": 1.0 - split_aksharas / dev_aksharas,
    }
    if inventory is not None:
        result["violations_from_byte_fallback"] = float(from_fallback)
        result["violations_from_merges"] = float(violations - from_fallback)
    return result


def byte_fallback_rate(tokenizer, documents: Iterable[str]) -> Optional[float]:
    """Fraction of Devanagari aksharas the tokenizer has to spell out in bytes.

    Only variants that expose an akshara inventory can answer this directly. For
    the byte-level variant everything is bytes by construction, so the honest
    answer is 1.0; for external baselines whose internals we do not model, it is
    ``None``.
    """
    fn: Optional[Callable] = getattr(tokenizer, "byte_fallback_counts", None)
    if fn is not None:
        seen = 0
        missed = 0
        for doc in documents:
            s, m = fn(doc)
            seen += s
            missed += m
        return (missed / seen) if seen else 0.0
    rate_fn = getattr(tokenizer, "byte_fallback_rate", None)
    if rate_fn is not None:
        return rate_fn("".join(documents))
    return None


# --------------------------------------------------------------------------
# Distributional metrics
# --------------------------------------------------------------------------


def token_distribution(tokenizer, documents: Iterable[str]) -> Counter:
    """Token id -> occurrence count on the evaluation set."""
    counts: Counter = Counter()
    for doc in documents:
        counts.update(tokenizer.encode(doc))
    return counts


def vocabulary_utilization(counts: Counter, vocab_size: int) -> Optional[float]:
    """Fraction of the vocabulary that is used at least once.

    Low utilisation means the vocabulary budget is being spent on tokens the target
    language never triggers -- the usual failure mode of a large multilingual vocab
    evaluated on one language.
    """
    return len(counts) / vocab_size if vocab_size else None


def renyi_efficiency(counts: Counter, alpha: float = 2.5) -> Optional[float]:
    """Renyi entropy of the token distribution, normalised by log(observed types).

    Following Zouhar et al. (2023), who find Renyi efficiency at alpha=2.5
    correlates with downstream quality better than raw compression does. Values
    near 1 indicate a distribution that spreads mass evenly rather than piling it
    onto a handful of tokens.
    """
    total = sum(counts.values())
    if total == 0 or len(counts) < 2:
        return None
    probs = [c / total for c in counts.values()]
    if abs(alpha - 1.0) < 1e-9:
        entropy = -sum(p * math.log(p) for p in probs)
    else:
        entropy = math.log(sum(p**alpha for p in probs)) / (1.0 - alpha)
    return entropy / math.log(len(counts))


def zipf_curve(counts: Counter, max_points: int = 5000) -> Tuple[List[int], List[int]]:
    """Rank/frequency pairs for the Zipf plot, thinned logarithmically."""
    freqs = sorted(counts.values(), reverse=True)
    if len(freqs) <= max_points:
        return list(range(1, len(freqs) + 1)), freqs
    ranks = sorted(
        {
            int(round(10 ** (i * math.log10(len(freqs)) / (max_points - 1))))
            for i in range(max_points)
        }
    )
    ranks = [r for r in ranks if 1 <= r <= len(freqs)]
    return ranks, [freqs[r - 1] for r in ranks]


# --------------------------------------------------------------------------
# Throughput
# --------------------------------------------------------------------------


def throughput(
    tokenizer, documents: Sequence[str], runs: int = 3
) -> Dict[str, float]:
    """Encode and decode speed, mean +/- std over ``runs`` repetitions.

    The first run is discarded as a warm-up so that lazily built caches and JIT
    work in the wrapped libraries are not charged to the measurement.
    """
    total_bytes = sum(len(d.encode("utf-8")) for d in documents)
    encode_times: List[float] = []
    decode_times: List[float] = []
    encoded: List[List[int]] = []
    n_tokens = 0

    for run in range(runs + 1):
        start = time.perf_counter()
        encoded = [tokenizer.encode(d) for d in documents]
        elapsed = time.perf_counter() - start
        if run:
            encode_times.append(elapsed)
        n_tokens = sum(len(e) for e in encoded)

        start = time.perf_counter()
        for ids in encoded:
            tokenizer.decode(ids)
        elapsed = time.perf_counter() - start
        if run:
            decode_times.append(elapsed)

    def stats(times: List[float]) -> Tuple[float, float]:
        mean = sum(times) / len(times)
        var = sum((t - mean) ** 2 for t in times) / len(times)
        return mean, math.sqrt(var)

    enc_mean, enc_std = stats(encode_times)
    dec_mean, dec_std = stats(decode_times)
    mb = total_bytes / 1e6
    return {
        "encode_mb_per_s": mb / enc_mean if enc_mean else float("nan"),
        "encode_mb_per_s_std": (mb / enc_mean**2) * enc_std if enc_mean else float("nan"),
        "encode_tokens_per_s": n_tokens / enc_mean if enc_mean else float("nan"),
        "decode_mb_per_s": mb / dec_mean if dec_mean else float("nan"),
        "decode_tokens_per_s": n_tokens / dec_mean if dec_mean else float("nan"),
        "throughput_runs": float(runs),
    }


def roundtrip_ok(tokenizer, documents: Iterable[str]) -> Optional[float]:
    """Fraction satisfying the tokenizer's declared normalization policy.

    For an NFC-configured tokenizer the contract is
    ``decode(encode(x)) == NFC(x)``; for an identity/no-normalization tokenizer it
    is exact source reconstruction.  Raw-surface fidelity is available separately
    through :func:`raw_roundtrip_ok`.  Keeping the two distinct prevents canonical
    composition from being mislabeled as data loss.
    """
    total = 0
    ok = 0
    for doc in documents:
        total += 1
        try:
            expected = _metric_source_text(tokenizer, doc)
            ok += int(tokenizer.decode(tokenizer.encode(doc)) == expected)
        except Exception:
            pass
    return ok / total if total else None


def raw_roundtrip_ok(tokenizer, documents: Iterable[str]) -> Optional[float]:
    """Fraction satisfying byte-for-byte source-surface reconstruction."""
    total = 0
    ok = 0
    for doc in documents:
        total += 1
        try:
            ok += int(tokenizer.decode(tokenizer.encode(doc)) == doc)
        except Exception:
            pass
    return ok / total if total else None
