"""Domain-block merge schedule for akshara BPE.

Standard BPE on a mixed corpus spends its merge budget where the *pooled* counts
are largest, so the biggest domain (for this corpus, news) dictates the
vocabulary and smaller Nepali domains -- web, encyclopedic, code-mixed text --
pay for it in tokens per unit. This trainer spends a shared core of merges on
patterns every domain needs, then hands the rest of the budget to domains in
blocks, each learned on that domain's counts **with every earlier merge already
applied**.

The design is **one trainer holding every domain's words at once**, not a series
of warm-started runs. Pair counts are kept per domain (plus a pooled total), and
every merge is applied to every domain's words. Sequential consistency therefore
holds by construction: at encode time ``_encode_pretoken`` applies merges in one
global rank order, which is exactly the order in which they were applied here.
The allocation policy only decides *which priority queue is popped next*:

* ``pooled``          -- the pooled heap; standard BPE on the concatenation.
* ``min_normalized``  -- ``min_d count_d(p) / N_d``, an exact ``Fraction``, for
                         a shared core that favours pairs every domain uses.
* ``domain:<d>``      -- one domain's heap, inside that domain's block.

Allocation after the core: ``equal`` and ``temperature`` fixed quotas run in
``domain_order``; ``need_based`` repeatedly gives a mini-block to the domain with
the worst tokens per unit; ``parallel_equal`` is a *negative control* that learns
each block independently from the core state and concatenates them, which
produces dead merges.

**Determinism.** Word types are the sorted union across domains; every heap is
keyed ``(-value, packed_pair)`` so ties go to the smallest ``(left, right)``;
need and quota ties go to the lexicographically smallest domain name; affected
words and touched pairs are iterated in sorted order; scores that are ratios are
``fractions.Fraction``. No hash-ordered container influences a decision.

**Pruning.** A pair is removed from every structure only when its *pooled*
count falls below ``min_frequency``. This is exact for the same reason as in
``_learn_merges``: once both symbols exist, no merge can create more
occurrences of ``(a, b)`` (every merge mints a new id), so the pooled count --
and with it every per-domain count, which it bounds -- is non-increasing; a pair
below the threshold can never again be selected by any policy. A domain queue
whose best pair is below ``block_min_pair_count`` marks that domain exhausted
but deletes nothing, because the pooled path may still need the pair.

**Duplicates.** As in the scalar trainer, a pair whose concatenation is already
a token is deleted from all structures and consumes neither a rank nor a slot;
the next best pair is taken. The number skipped is recorded per stage/domain.

**Variant name.** Runs are distinguished by ``config.merge_schedule``, not by a
new variant string: the artifact is an ordinary ``"akshara"`` (or
``"byte_level"``) tokenizer and loads, encodes and evaluates through
:class:`AksharaBPE` (or :class:`ByteLevelBPE`) unchanged. The schedule lives in a
mixin that uses only the variant hooks (``_build_base_vocab``,
``_base_symbol_ids``), so :class:`DomainBlockByteLevelBPE` runs the identical
schedule on a byte base -- the control for what the akshara base contributes.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import json
import time
from collections import Counter
from fractions import Fraction
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from nepbpe.akshara import AksharaBPE
from nepbpe.base import TrainingMetadata, library_versions
from nepbpe.byte_level import ByteLevelBPE
from nepbpe.core import (
    BPETokenizer,
    _CorpusStats,
    _drop_pair,
    _git_commit,
    _peak_rss_bytes,
    _utc_now,
)
from nepbpe.devanagari import contains_devanagari, segment_aksharas
from nepbpe.pretokenize import build_word_frequencies_parallel, normalize, pretokenize


# --------------------------------------------------------------------------
# Priority queues with lazy invalidation
# --------------------------------------------------------------------------


class _LazyQueue:
    """Max-queue over pairs keyed ``(-value, packed)`` with lazy invalidation.

    An entry is current iff ``value_of(packed)`` still equals the recorded value
    and is positive; every change pushes a fresh entry, so the true maximum is
    always present. ``live()`` enumerates current values for rebuilds.
    """

    def __init__(self, value_of: Callable[[int], object], live: Callable[[], Iterable]):
        self.value_of = value_of
        self.live = live
        self.heap: List[Tuple[object, int]] = [(-v, p) for p, v in live()]
        heapq.heapify(self.heap)

    def push(self, packed: int) -> None:
        value = self.value_of(packed)
        if value is not None and value > 0:
            heapq.heappush(self.heap, (-value, packed))

    def peek(self) -> Optional[Tuple[object, int]]:
        heap = self.heap
        while heap:
            neg, packed = heap[0]
            value = self.value_of(packed)
            if value is not None and value > 0 and value == -neg:
                return value, packed
            heapq.heappop(heap)
        return None

    def maybe_rebuild(self, live_pairs: int) -> None:
        if len(self.heap) > 4 * live_pairs + 1024:
            self.heap = [(-v, p) for p, v in self.live()]
            heapq.heapify(self.heap)


# --------------------------------------------------------------------------
# Trainer state
# --------------------------------------------------------------------------


class _State:
    """Everything the schedule mutates, so the parallel control can copy it."""

    def __init__(self) -> None:
        self.vocab: List[bytes] = []
        self.token_to_id: Dict[bytes, int] = {}
        self.merges: Dict[Tuple[int, int], int] = {}
        self.merge_ranks: Dict[Tuple[int, int], int] = {}
        self.rank = 0
        self.words: List[List[int]] = []
        self.freqs: List[Tuple[int, ...]] = []
        self.flags: List[bool] = []
        self.domain_counts: List[Dict[int, int]] = []
        self.pooled: Dict[int, int] = {}
        self.pair_words: Dict[int, Set[int]] = {}
        self.tokens: List[int] = []
        self.tokens_dev: List[int] = []
        self.dev_tracker: Optional["_DevTracker"] = None
        self.provenance: Dict[str, List] = {
            "stage": [],
            "domain": [],
            "mini_block_index": [],
            "count_selected": [],
            "pooled_count_at_selection": [],
            "per_domain_counts_at_selection": [],
        }
        self.duplicates: Counter = Counter()


class _DevTracker:
    """Current segmentation of each domain's *allocation-dev* pre-tokens.

    Used only by ``need_signal: allocation_dev``. Instead of re-encoding the dev
    text after each mini-block, every merge is applied incrementally to the dev
    pre-tokens that contain its pair (a pair -> pre-token index), which yields
    exactly what ``_encode_pretoken`` would: applying merges one at a time in
    rank order is equivalent to repeatedly applying the lowest-rank merge.
    """

    def __init__(
        self,
        base_ids: Callable[[str], List[int]],
        docs_by_domain: Dict[str, Iterable[str]],
        domains: List[str],
        normalization: str,
        pattern: str,
        stride: int,
    ) -> None:
        self.stride = stride
        counters = []
        for d in domains:
            counter: Counter = Counter()
            for doc in docs_by_domain[d]:
                counter.update(pretokenize(normalize(doc, normalization), pattern))
            counters.append(counter)
        union = sorted(set().union(*counters))
        k = len(domains)
        self.seqs: List[List[int]] = []
        self.freqs: List[Tuple[int, ...]] = []
        self.flags: List[bool] = []
        self.index: Dict[int, Set[int]] = {}
        self.tokens = [0] * k
        self.units = [0] * k
        self.tokens_dev = [0] * k
        self.units_dev = [0] * k
        for piece in union:
            ids = base_ids(piece)
            fv = tuple(c.get(piece, 0) for c in counters)
            n_units = len(segment_aksharas(piece))
            dev = contains_devanagari(piece)
            for d in range(k):
                self.tokens[d] += len(ids) * fv[d]
                self.units[d] += n_units * fv[d]
                if dev:
                    self.tokens_dev[d] += len(ids) * fv[d]
                    self.units_dev[d] += n_units * fv[d]
            i = len(self.seqs)
            self.seqs.append(ids)
            self.freqs.append(fv)
            self.flags.append(dev)
            for a, b in zip(ids, ids[1:]):
                self.index.setdefault(a * stride + b, set()).add(i)

    def apply(self, left: int, right: int, new_id: int) -> None:
        stride = self.stride
        for i in sorted(self.index.pop(left * stride + right, ())):
            seq = self.seqs[i]
            merged: List[int] = []
            j = 0
            n = 0
            while j < len(seq):
                if j < len(seq) - 1 and seq[j] == left and seq[j + 1] == right:
                    merged.append(new_id)
                    j += 2
                    n += 1
                else:
                    merged.append(seq[j])
                    j += 1
            self.seqs[i] = merged
            fv = self.freqs[i]
            for d, f in enumerate(fv):
                self.tokens[d] -= n * f
                if self.flags[i]:
                    self.tokens_dev[d] -= n * f
            old = {a * stride + b for a, b in zip(seq, seq[1:])}
            new = {a * stride + b for a, b in zip(merged, merged[1:])}
            for p in old - new:
                bucket = self.index.get(p)
                if bucket is not None:
                    bucket.discard(i)
                    if not bucket:
                        del self.index[p]
            for p in new - old:
                self.index.setdefault(p, set()).add(i)

    def tpu(self, d: int, dev_only: bool) -> Fraction:
        if dev_only:
            return Fraction(self.tokens_dev[d], self.units_dev[d]) if self.units_dev[d] else Fraction(0)
        return Fraction(self.tokens[d], self.units[d]) if self.units[d] else Fraction(0)


# --------------------------------------------------------------------------
# Quota helpers
# --------------------------------------------------------------------------


def equal_quotas(total: int, order: Sequence[str]) -> Dict[str, int]:
    """``floor(total / k)`` each; the remainder one slot each in ``order``."""
    k = len(order)
    base, rem = divmod(total, k)
    return {d: base + (1 if i < rem else 0) for i, d in enumerate(order)}


def temperature_quotas(
    total: int, sizes: Dict[str, int], alpha, order: Sequence[str]
) -> Dict[str, int]:
    """Largest-remainder rounding of ``total * n_d^alpha / sum n^alpha``.

    Weights are converted to exact rationals before rounding so the allocation is
    reproducible; remainder ties go to the lexicographically smaller name.
    """
    weights = {d: Fraction(float(sizes[d]) ** float(alpha)) for d in order}
    norm = sum(weights.values())
    if norm == 0:
        return equal_quotas(total, order)
    exact = {d: total * weights[d] / norm for d in order}
    quotas = {d: int(exact[d]) for d in order}  # floor, values are >= 0
    left = total - sum(quotas.values())
    by_remainder = sorted(order, key=lambda d: (-(exact[d] - quotas[d]), d))
    for d in by_remainder[:left]:
        quotas[d] += 1
    return quotas


def gini(values: Sequence[float]) -> float:
    """Gini coefficient of non-negative values (0 = perfectly equal).

    Sorted-rank formula: ``G = sum_i (2i - n - 1) x_(i) / (n * sum x)`` with
    ``i`` 1-based over the ascending sort.
    """
    xs = sorted(values)
    n = len(xs)
    total = sum(xs)
    if n == 0 or total == 0:
        return 0.0
    return sum((2 * (i + 1) - n - 1) * x for i, x in enumerate(xs)) / (n * total)


# --------------------------------------------------------------------------
# The trainer
# --------------------------------------------------------------------------


class _DomainBlockMixin:
    """The schedule itself; combined with a variant class below."""

    def train(  # type: ignore[override]
        self,
        corpus_iter: Optional[Iterable[str]] = None,
        vocab_size: Optional[int] = None,
        min_frequency: Optional[int] = None,
        special_tokens: Optional[List[str]] = None,
        progress: bool = True,
        domain_corpora: Optional[Dict[str, Iterable[str]]] = None,
        allocation_dev_docs: Optional[Dict[str, Iterable[str]]] = None,
        keep_state: bool = False,
    ) -> None:
        """Train from ``merge_schedule.domains``.

        ``corpus_iter`` is ignored (the ``corpus:`` key is replaced by the
        per-domain files). Tests pass ``domain_corpora`` (and, for
        ``need_signal: allocation_dev``, ``allocation_dev_docs``) as in-memory
        iterables instead of paths. ``keep_state`` retains the final training
        segmentation for the sequential-consistency check.
        """
        from nepbpe.corpus import resolve_corpus

        cfg = self.config
        if vocab_size is not None:
            cfg.vocab_size = vocab_size
        if min_frequency is not None:
            cfg.min_frequency = min_frequency
        if special_tokens is not None:
            cfg.special_tokens = list(special_tokens)
        cfg.validate()
        sched = cfg.merge_schedule
        if not sched:
            raise ValueError(f"{type(self).__name__} requires config.merge_schedule")
        domains = sorted(sched["domains"])

        file_digests: Dict[str, str] = {}
        if domain_corpora is None:
            domain_corpora = {}
            for d in domains:
                path = sched["domains"][d]
                domain_corpora[d] = resolve_corpus(path)
                file_digests[d] = _file_sha256(path)
        if sorted(domain_corpora) != domains:
            raise ValueError("domain_corpora must cover exactly merge_schedule.domains")
        if sched.get("need_signal", "train_counts") == "allocation_dev" and allocation_dev_docs is None:
            allocation_dev_docs = {
                d: resolve_corpus(sched["allocation_dev"][d]) for d in domains
            }
            for d in domains:
                file_digests[f"allocation_dev:{d}"] = _file_sha256(sched["allocation_dev"][d])

        started = time.time()
        self._reset_vocab()

        # -- per-domain pre-token dictionaries --------------------------------
        # Built with min_frequency 1 and filtered on the *pooled* count, so that
        # ``min_pretoken_frequency`` means the same thing as for the
        # concatenated corpus (and two-domain pooled training equals ordinary
        # training on the concatenation).
        stats: Dict[str, _CorpusStats] = {}
        word_freqs: Dict[str, Dict[str, int]] = {}
        for d in domains:
            stats[d] = _CorpusStats()
            word_freqs[d] = build_word_frequencies_parallel(
                stats[d].wrap(domain_corpora[d], cfg.max_train_bytes),
                pattern=cfg.pretokenize_pattern,
                normalization=cfg.normalization,
                min_frequency=1,
                num_workers=cfg.num_workers,
                progress=progress,
            )
        pooled_words: Dict[str, int] = {}
        for d in domains:
            for w, f in word_freqs[d].items():
                pooled_words[w] = pooled_words.get(w, 0) + f
        if cfg.min_pretoken_frequency > 1:
            pooled_words = {
                w: f for w, f in pooled_words.items() if f >= cfg.min_pretoken_frequency
            }
            for d in domains:
                word_freqs[d] = {w: f for w, f in word_freqs[d].items() if w in pooled_words}

        # -- base vocabulary --------------------------------------------------
        self._add_special_tokens(cfg.special_tokens)
        self._build_base_vocab(pooled_words)
        self.num_base_symbols = len(self.vocab) - len(cfg.special_tokens)

        # -- merges -----------------------------------------------------------
        stopped, summary = self._learn_schedule(
            word_freqs, pooled_words, domains, progress, allocation_dev_docs, keep_state
        )
        summary["domain_files_sha256"] = file_digests
        summary["domain_corpus_sha256"] = {d: stats[d].sha256() for d in domains}
        summary["domain_corpus_bytes"] = {d: stats[d].num_bytes for d in domains}
        summary["domain_corpus_lines"] = {d: stats[d].num_lines for d in domains}
        combined = hashlib.sha256(
            json.dumps(summary["domain_corpus_sha256"], sort_keys=True).encode("utf-8")
        ).hexdigest()

        self.metadata = TrainingMetadata(
            variant=cfg.variant,
            final_vocab_size=len(self.vocab),
            num_merges=len(self.merges),
            num_base_symbols=self.num_base_symbols,
            num_special_tokens=len(cfg.special_tokens),
            corpus_bytes=sum(s.num_bytes for s in stats.values()),
            corpus_words=sum(pooled_words.values()),
            corpus_lines=sum(s.num_lines for s in stats.values()),
            # sha256 of the JSON map domain -> sha256 of that domain's text.
            corpus_sha256=combined,
            unique_pretokens=len(pooled_words),
            train_seconds=round(time.time() - started, 3),
            stopped_early_reason=stopped,
            config=cfg.to_dict(),
            library_versions=library_versions(),
            timestamp_utc=_utc_now(),
            akshara_inventory_coverage=getattr(self, "_inventory_coverage", None),
            base_inventory_coverage=getattr(self, "_inventory_coverage", None),
            base_inventory_source_sha256=getattr(self, "_inventory_source_sha256", ""),
            config_sha256=hashlib.sha256(
                json.dumps(cfg.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            code_commit=_git_commit(),
            peak_rss_bytes=_peak_rss_bytes(),
            merge_counts=list(self._merge_counts) if cfg.record_merge_counts else [],
            inventory_rule=dict(getattr(self, "_inventory_rule_record", None) or {}),
            merge_provenance=self._provenance,
            schedule_summary=summary,
        )

    # ------------------------------------------------------------------

    def _learn_schedule(
        self,
        word_freqs: Dict[str, Dict[str, int]],
        pooled_words: Dict[str, int],
        domains: List[str],
        progress: bool,
        allocation_dev_docs: Optional[Dict[str, Iterable[str]]],
        keep_state: bool,
    ) -> Tuple[str, Dict]:
        cfg = self.config
        sched = cfg.merge_schedule
        target = cfg.vocab_size
        min_frequency = cfg.min_frequency
        k = len(domains)
        stride = max(target, len(self.vocab)) + 1
        self._stride = stride

        st = _State()
        st.vocab = self.vocab
        st.token_to_id = self._token_to_id
        st.merges = self.merges
        st.merge_ranks = self.merge_ranks

        # -- word table (sorted union) ----------------------------------------
        units = [0] * k
        units_dev = [0] * k
        st.tokens = [0] * k
        st.tokens_dev = [0] * k
        kept_names: List[str] = []
        for w in sorted(pooled_words):
            ids = self._base_symbol_ids(w)
            fv = tuple(word_freqs[d].get(w, 0) for d in domains)
            n_units = len(segment_aksharas(w))
            dev = contains_devanagari(w)
            for d in range(k):
                st.tokens[d] += len(ids) * fv[d]
                units[d] += n_units * fv[d]
                if dev:
                    st.tokens_dev[d] += len(ids) * fv[d]
                    units_dev[d] += n_units * fv[d]
            if len(ids) < 2:
                continue
            st.words.append(ids)
            st.freqs.append(fv)
            st.flags.append(dev)
            kept_names.append(w)
        for d, name in enumerate(domains):
            if units[d] == 0:
                raise ValueError(f"domain {name!r} has no training text")

        st.domain_counts = [dict() for _ in domains]
        for i, word in enumerate(st.words):
            fv = st.freqs[i]
            total = sum(fv)
            for a, b in zip(word, word[1:]):
                p = a * stride + b
                for d in range(k):
                    if fv[d]:
                        st.domain_counts[d][p] = st.domain_counts[d].get(p, 0) + fv[d]
                st.pooled[p] = st.pooled.get(p, 0) + total
                st.pair_words.setdefault(p, set()).add(i)
        # Exact pruning on the pooled count; see the module docstring.
        if min_frequency > 1:
            for p in sorted(p for p, c in st.pooled.items() if c < min_frequency):
                _drop_pair(p, st.domain_counts, st.pooled, st.pair_words)

        if sched.get("need_signal", "train_counts") == "allocation_dev":
            st.dev_tracker = _DevTracker(
                self._base_symbol_ids,
                allocation_dev_docs or {},
                domains,
                cfg.normalization,
                cfg.pretokenize_pattern,
                stride,
            )

        self._units = units

        # -- queues -----------------------------------------------------------
        core_scoring = sched.get("core_scoring", "pooled")
        queues = self._make_queues(st, domains, units, core_scoring)

        bar = None
        if progress:
            from tqdm import tqdm

            bar = tqdm(total=target - len(st.vocab), desc="learn merges (domain blocks)", unit="merge")

        exhausted_at: Dict[str, int] = {}
        slots: Counter = Counter()
        block_min = int(sched.get("block_min_pair_count", min_frequency))

        def learn(policy: str, quota: int, stage: str, domain: str, block_index: int,
                  state: _State = st, qs: Dict = queues) -> Tuple[int, str]:
            """Learn up to ``quota`` merges from ``policy``; return (learned, stop reason)."""
            learned = 0
            while learned < quota and len(state.vocab) < target:
                chosen = self._take(state, qs, policy, domains, block_min, min_frequency, stage, domain)
                if isinstance(chosen, str):
                    return learned, chosen
                self._merge(state, qs, chosen, policy, domains, stage, domain, block_index, min_frequency)
                learned += 1
                if bar is not None and state is st:
                    bar.update(1)
            return learned, ""

        m_total = target - len(st.vocab)
        shared = min(int(sched.get("shared_core_merges", 0)), m_total)
        core_policy = "pooled" if core_scoring == "pooled" else "min_normalized"
        core_learned, core_reason = learn(core_policy, shared, "core", "", 0)
        slots["core"] += core_learned

        allocation = sched.get("allocation", "need_based")
        order = list(sched.get("domain_order") or domains)
        exhausted: Set[str] = set()
        remaining = target - len(st.vocab)

        def mark_exhausted(d: str) -> None:
            exhausted.add(d)
            exhausted_at.setdefault(d, st.rank)

        if allocation in ("equal", "temperature"):
            sizes = dict(zip(domains, units))
            block_index = 0
            while remaining > 0:
                active = [d for d in order if d not in exhausted]
                if not active:
                    break
                if allocation == "equal":
                    quotas = equal_quotas(remaining, active)
                else:
                    quotas = temperature_quotas(remaining, sizes, sched.get("alpha", 0.5), active)
                for d in active:
                    got, reason = learn(f"domain:{d}", quotas[d], "block", d, block_index)
                    slots[d] += got
                    if reason:
                        mark_exhausted(d)
                    block_index += 1
                remaining = target - len(st.vocab)
        elif allocation == "need_based":
            size = int(sched.get("mini_block_size", 250))
            dev_only = sched.get("need_metric", "tpu") == "tpu_dev"
            use_dev = sched.get("need_signal", "train_counts") == "allocation_dev"
            block_index = 0
            while remaining > 0:
                active = [d for d in domains if d not in exhausted]
                if not active:
                    break
                needs = {}
                for d in active:
                    i = domains.index(d)
                    if use_dev:
                        needs[d] = st.dev_tracker.tpu(i, dev_only)
                    elif dev_only:
                        needs[d] = Fraction(st.tokens_dev[i], units_dev[i]) if units_dev[i] else Fraction(0)
                    else:
                        needs[d] = Fraction(st.tokens[i], units[i])
                chosen = min(active, key=lambda d: (-needs[d], d))
                got, reason = learn(f"domain:{chosen}", min(size, remaining), "block", chosen, block_index)
                slots[chosen] += got
                if reason:
                    mark_exhausted(chosen)
                block_index += 1
                remaining = target - len(st.vocab)
        elif allocation == "parallel_equal":
            self._parallel_blocks(st, queues, domains, order, remaining, block_min,
                                  min_frequency, slots, exhausted_at)
        remaining = target - len(st.vocab)

        # Every domain exhausted (or the control left slots): fall back to pooled.
        fallback, stopped = learn("pooled", remaining, "fallback", "", 0)
        slots["fallback"] += fallback
        if bar is not None:
            bar.close()

        self._merge_counts = list(st.provenance["count_selected"]) if cfg.record_merge_counts else []
        self._provenance = st.provenance
        tpu = {d: st.tokens[i] / units[i] for i, d in enumerate(domains)}
        tpu_dev = {
            d: (st.tokens_dev[i] / units_dev[i]) if units_dev[i] else None
            for i, d in enumerate(domains)
        }
        summary = {
            "domains": domains,
            "allocation": allocation,
            "core_scoring": core_scoring,
            "shared_core_requested": int(sched.get("shared_core_merges", 0)),
            "shared_core_learned": core_learned,
            "core_stop_reason": core_reason,
            "slots": {key: slots[key] for key in sorted(slots)},
            "exhausted_at_rank": {d: exhausted_at[d] for d in sorted(exhausted_at)},
            "duplicates_skipped": {key: st.duplicates[key] for key in sorted(st.duplicates)},
            "units_per_domain": dict(zip(domains, units)),
            "devanagari_units_per_domain": dict(zip(domains, units_dev)),
            "final_train_tokens_per_unit": tpu,
            "final_train_devanagari_tokens_per_unit": tpu_dev,
            "block_min_pair_count": block_min,
        }
        if keep_state:
            self._final_state = {"words": dict(zip(kept_names, [list(w) for w in st.words]))}
        return stopped if len(st.vocab) < target else "", summary

    # ------------------------------------------------------------------

    def _make_queues(self, st: _State, domains: List[str], units: List[int],
                     core_scoring: str) -> Dict[str, _LazyQueue]:
        pooled = st.pooled
        queues: Dict[str, _LazyQueue] = {
            "pooled": _LazyQueue(pooled.get, lambda: pooled.items())
        }
        for i, d in enumerate(domains):
            counts = st.domain_counts[i]

            def value_of(p, counts=counts):
                return counts.get(p) if p in pooled else None

            def live(counts=counts):
                return ((p, c) for p, c in counts.items() if p in pooled and c > 0)

            queues[f"domain:{d}"] = _LazyQueue(value_of, live)
        if core_scoring == "min_normalized":
            dc = st.domain_counts

            def score(p):
                if p not in pooled:
                    return None
                return min(Fraction(dc[i].get(p, 0), units[i]) for i in range(len(dc)))

            queues["min_normalized"] = _LazyQueue(
                score, lambda: ((p, score(p)) for p in list(pooled))
            )
        return queues

    def _take(self, st: _State, queues, policy: str, domains, block_min: int,
              min_frequency: int, stage: str, domain: str):
        """Return the packed pair to merge next, or a stop-reason string."""
        queue = queues[policy]
        stride = self._stride
        while True:
            top = queue.peek()
            if top is None:
                return "no pairs remaining"
            value, packed = top
            pooled = st.pooled.get(packed, 0)
            if policy == "pooled":
                if value < min_frequency:
                    return f"no pair reached min_frequency={min_frequency}"
            elif policy.startswith("domain:"):
                if value < block_min:
                    return f"domain best count below block_min_pair_count={block_min}"
            if pooled < min_frequency:  # unreachable after pruning; kept as a guard
                return f"no pair reached min_frequency={min_frequency}"
            left, right = divmod(packed, stride)
            token = st.vocab[left] + st.vocab[right]
            if token in st.token_to_id:
                # Duplicate: delete everywhere, consume no rank or slot.
                _drop_pair(packed, st.domain_counts, st.pooled, st.pair_words)
                st.duplicates[f"{stage}:{domain}" if domain else stage] += 1
                continue
            return packed

    def _merge(self, st: _State, queues, packed: int, policy: str, domains, stage: str,
               domain: str, block_index: int, min_frequency: int) -> None:
        stride = self._stride
        left, right = divmod(packed, stride)
        per_domain = [counts.get(packed, 0) for counts in st.domain_counts]
        pooled = st.pooled.get(packed, 0)
        if policy == "pooled":
            selected = pooled
        elif policy == "min_normalized":
            selected = min(per_domain)
        else:
            selected = per_domain[domains.index(policy.split(":", 1)[1])]
        prov = st.provenance
        prov["stage"].append(stage)
        prov["domain"].append(domain)
        prov["mini_block_index"].append(block_index)
        prov["count_selected"].append(selected)
        prov["pooled_count_at_selection"].append(pooled)
        prov["per_domain_counts_at_selection"].append(per_domain)

        token = st.vocab[left] + st.vocab[right]
        new_id = len(st.vocab)
        st.vocab.append(token)
        st.token_to_id[token] = new_id
        st.merges[(left, right)] = new_id
        st.merge_ranks[(left, right)] = st.rank
        st.rank += 1
        self._apply(st, queues, packed, left, right, new_id, min_frequency)

    def _apply(self, st: _State, queues, packed: int, left: int, right: int,
               new_id: int, min_frequency: int) -> None:
        domain_queues = [queues[name] for name in queues if name.startswith("domain:")]
        others = [queues[name] for name in queues if not name.startswith("domain:")]

        def on_change(p: int) -> None:
            for q in others:
                q.push(p)
            for i, q in enumerate(domain_queues):
                if st.domain_counts[i].get(p, 0) > 0:
                    q.push(p)

        fired, fired_dev = BPETokenizer._apply_merge_multi(
            packed, left, right, new_id, self._stride, st.words, st.freqs,
            st.domain_counts, st.pooled, st.pair_words, on_change, min_frequency, st.flags,
        )
        for d in range(len(fired)):
            st.tokens[d] -= fired[d]
            st.tokens_dev[d] -= fired_dev[d]
        if st.dev_tracker is not None:
            st.dev_tracker.apply(left, right, new_id)
        live = len(st.pooled)
        for q in queues.values():
            q.maybe_rebuild(live)

    # ------------------------------------------------------------------

    def _parallel_blocks(self, st: _State, queues, domains, order, remaining: int,
                         block_min: int, min_frequency: int, slots: Counter,
                         exhausted_at: Dict[str, int]) -> None:
        """Negative control: blocks learned independently from the core state.

        Each domain's block runs on a deep copy of the post-core state, so no
        block sees another block's merges. The blocks are then concatenated in
        ``domain_order`` onto the real state: a merge whose token another block
        already created is a duplicate and is skipped (no slot); the rest are
        registered and applied, so the final segmentation is still exactly what
        encoding produces. Merges made unreachable by an earlier block's merges
        are the *dead merges* this control exists to demonstrate.
        """
        quotas = equal_quotas(remaining, order)
        blocks: List[Tuple[str, List[Tuple[bytes, bytes]], Dict[str, List]]] = []
        # Queues close over the state they index, so each copy gets fresh ones
        # rebuilt from its own counts rather than deep-copied closures.
        snapshot = copy.deepcopy(st)
        for block_index, d in enumerate(order):
            local_st = copy.deepcopy(snapshot)
            local_q = self._make_queues(local_st, domains, self._units, "pooled")
            start = len(local_st.provenance["stage"])
            learned = 0
            reason = ""
            pairs: List[Tuple[bytes, bytes]] = []
            while learned < quotas[d]:
                chosen = self._take(local_st, local_q, f"domain:{d}", domains, block_min,
                                    min_frequency, "block", d)
                if isinstance(chosen, str):
                    reason = chosen
                    break
                left, right = divmod(chosen, self._stride)
                pairs.append((local_st.vocab[left], local_st.vocab[right]))
                self._merge(local_st, local_q, chosen, f"domain:{d}", domains, "block", d,
                            block_index, min_frequency)
                learned += 1
            prov = {key: values[start:] for key, values in local_st.provenance.items()}
            for key, count in local_st.duplicates.items():
                if key.startswith("block:"):
                    st.duplicates[key] += count
            blocks.append((d, pairs, prov))
            if reason:
                exhausted_at.setdefault(d, -1)

        for block_index, (d, pairs, prov) in enumerate(blocks):
            for j, (left_bytes, right_bytes) in enumerate(pairs):
                left = st.token_to_id[left_bytes]
                right = st.token_to_id[right_bytes]
                token = left_bytes + right_bytes
                if token in st.token_to_id:
                    st.duplicates[f"parallel_concat:{d}"] += 1
                    continue
                new_id = len(st.vocab)
                st.vocab.append(token)
                st.token_to_id[token] = new_id
                st.merges[(left, right)] = new_id
                st.merge_ranks[(left, right)] = st.rank
                st.rank += 1
                for key in st.provenance:
                    st.provenance[key].append(prov[key][j])
                packed = left * self._stride + right
                self._apply(st, queues, packed, left, right, new_id, min_frequency)
                slots[d] += 1


class DomainBlockAksharaBPE(_DomainBlockMixin, AksharaBPE):
    """Akshara BPE with a shared core plus per-domain merge blocks."""

    variant = "akshara"


class DomainBlockByteLevelBPE(_DomainBlockMixin, ByteLevelBPE):
    """The same schedule on the byte-level base (plan config B7)."""

    variant = "byte_level"


def _file_sha256(path: str) -> str:
    import os

    digest = hashlib.sha256()
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith(".txt"):
                digest.update(_file_sha256(os.path.join(path, name)).encode("ascii"))
        return digest.hexdigest()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
