"""The shared BPE engine: training loop, encoding, decoding.

Both variants differ in exactly one respect -- how a pre-token string is turned
into the sequence of *base symbols* that BPE starts from:

* byte-level: base symbols are the 256 UTF-8 bytes;
* akshara:    base symbols are whole Devanagari orthographic syllables, with the
              256 bytes retained as a fallback path.

Everything downstream of that choice (pair counting, merge selection, tie-breaks,
serialisation, decoding) lives here so the two variants are genuinely comparable:
any measured difference is attributable to the segmentation, not to an incidental
difference in trainer behaviour.

Algorithm: Sennrich et al. (2016), "Neural Machine Translation of Rare Words with
Subword Units". Byte-level treatment follows Radford et al. (2019), "Language
Models are Unsupervised Multitask Learners" (GPT-2).
"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import subprocess
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from nepbpe.base import TrainingMetadata, library_versions
from nepbpe.config import TokenizerConfig
from nepbpe.pretokenize import (
    build_word_frequencies_parallel,
    normalize,
    pretokenize,
)

Pair = Tuple[int, int]


class BPETokenizer:
    """Base class implementing training, encoding and decoding for both variants."""

    #: Overridden by subclasses; recorded in the serialised config.
    variant: str = ""

    def __init__(self, config: Optional[TokenizerConfig] = None) -> None:
        self.config = config or TokenizerConfig()
        if self.variant:
            self.config.variant = self.variant
        self.config.validate()

        #: id -> the raw bytes this token stands for.
        self.vocab: List[bytes] = []
        #: ordered merges, ``(left_id, right_id) -> new_id``.
        self.merges: Dict[Pair, int] = {}
        #: ``(left_id, right_id) -> rank``; lower rank was learned earlier and is
        #: applied first at encode time, mirroring training order.
        self.merge_ranks: Dict[Pair, int] = {}
        #: surface string -> id, for special tokens only.
        self.special_tokens: Dict[str, int] = {}
        #: number of base symbols (variant-dependent), for reporting.
        self.num_base_symbols: int = 0
        self.metadata = TrainingMetadata(variant=self.config.variant)

        self._token_to_id: Dict[bytes, int] = {}
        self._encode_cache: Dict[str, Tuple[int, ...]] = {}
        #: per-merge selected pair counts; filled only when
        #: ``config.record_merge_counts`` is set.
        self._merge_counts: List[int] = []

    # ------------------------------------------------------------------
    # Variant hooks
    # ------------------------------------------------------------------

    def _build_base_vocab(self, word_freqs: Dict[str, int]) -> None:
        """Populate ``self.vocab`` with base symbols. Implemented by subclasses."""
        raise NotImplementedError

    def _base_symbol_ids(self, pretoken: str) -> List[int]:
        """Split a pre-token into base-symbol ids. Implemented by subclasses."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Vocabulary bookkeeping
    # ------------------------------------------------------------------

    def _reset_vocab(self) -> None:
        self.vocab = []
        self.merges = {}
        self.merge_ranks = {}
        self.special_tokens = {}
        self._token_to_id = {}
        self._encode_cache.clear()

    def _add_special_tokens(self, special_tokens: Sequence[str]) -> None:
        """Reserve special tokens at fixed ids 0..n-1 (spec 3.5 step 3).

        Their vocab entry is the literal marker text, which is what ``decode``
        renders. They are unreachable from ``encode`` because no base symbol maps
        to them, so a document containing the literal string ``<|pad|>`` still
        round-trips as ordinary text.
        """
        for tok in special_tokens:
            self.special_tokens[tok] = len(self.vocab)
            self.vocab.append(tok.encode("utf-8"))

    def _register(self, token: bytes) -> int:
        """Append ``token`` to the vocab, returning its id (deduplicating)."""
        existing = self._token_to_id.get(token)
        if existing is not None:
            return existing
        idx = len(self.vocab)
        self.vocab.append(token)
        self._token_to_id[token] = idx
        return idx

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        corpus_iter: Iterable[str],
        vocab_size: Optional[int] = None,
        min_frequency: Optional[int] = None,
        special_tokens: Optional[List[str]] = None,
        progress: bool = True,
    ) -> None:
        """Train from an iterable of documents.

        Arguments left as ``None`` fall back to :class:`TokenizerConfig`, so a run
        is reproducible from the config file alone.
        """
        cfg = self.config
        if vocab_size is not None:
            cfg.vocab_size = vocab_size
        if min_frequency is not None:
            cfg.min_frequency = min_frequency
        if special_tokens is not None:
            cfg.special_tokens = list(special_tokens)
        cfg.validate()

        started = time.time()
        self._reset_vocab()

        # -- pass 1: corpus -> pre-token frequency dictionary ----------------
        stats = _CorpusStats()
        word_freqs = build_word_frequencies_parallel(
            stats.wrap(corpus_iter, cfg.max_train_bytes),
            pattern=cfg.pretokenize_pattern,
            normalization=cfg.normalization,
            min_frequency=cfg.min_pretoken_frequency,
            num_workers=cfg.num_workers,
            progress=progress,
        )

        # -- base vocabulary --------------------------------------------------
        self._add_special_tokens(cfg.special_tokens)
        self._build_base_vocab(word_freqs)
        self.num_base_symbols = len(self.vocab) - len(cfg.special_tokens)

        # -- pass 2: learn merges ---------------------------------------------
        stopped = self._learn_merges(word_freqs, cfg.vocab_size, cfg.min_frequency, progress)

        # -- metadata ----------------------------------------------------------
        self.metadata = TrainingMetadata(
            variant=cfg.variant,
            final_vocab_size=len(self.vocab),
            num_merges=len(self.merges),
            num_base_symbols=self.num_base_symbols,
            num_special_tokens=len(cfg.special_tokens),
            corpus_bytes=stats.num_bytes,
            corpus_words=sum(word_freqs.values()),
            corpus_lines=stats.num_lines,
            corpus_sha256=stats.sha256(),
            unique_pretokens=len(word_freqs),
            train_seconds=round(time.time() - started, 3),
            stopped_early_reason=stopped,
            config=cfg.to_dict(),
            library_versions=library_versions(),
            timestamp_utc=_utc_now(),
            akshara_inventory_coverage=(
                getattr(self, "_inventory_coverage", None)
                if cfg.variant in ("akshara", "ospe")
                else None
            ),
            base_inventory_coverage=getattr(self, "_inventory_coverage", None),
            base_inventory_source_sha256=getattr(
                self, "_inventory_source_sha256", ""
            ),
            config_sha256=hashlib.sha256(
                json.dumps(cfg.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            code_commit=_git_commit(),
            peak_rss_bytes=_peak_rss_bytes(),
            merge_counts=list(self._merge_counts) if cfg.record_merge_counts else [],
            inventory_rule=dict(getattr(self, "_inventory_rule_record", {}) or {}),
        )

    def _initial_words(
        self, word_freqs: Dict[str, int]
    ) -> Tuple[List[List[int]], List[int]]:
        """Base-symbol sequences and frequencies of every mergeable word type.

        Word types are taken in sorted order so the initial id layout cannot
        depend on dict insertion order. Types with fewer than two symbols are
        dropped: having no adjacent pair, they can never drive a merge.
        """
        words: List[List[int]] = []
        freqs: List[int] = []
        for word in sorted(word_freqs):
            ids = self._base_symbol_ids(word)
            if len(ids) < 2:
                continue
            words.append(ids)
            freqs.append(word_freqs[word])
        return words, freqs

    def _learn_merges(
        self,
        word_freqs: Dict[str, int],
        target_vocab_size: int,
        min_frequency: int,
        progress: bool = True,
    ) -> str:
        """Iteratively merge the most frequent adjacent pair.

        Implementation note (spec 9): this is the profiling hotspot of the whole
        project. It is kept in pure Python for reviewability; the pair counting and
        merge application below are what a ``pyo3``/Rust rewrite would replace,
        behind exactly this method's signature.

        Rather than recounting every pair on every iteration (O(merges x corpus)),
        we maintain an incremental index:

        * ``pair_counts``  -- current frequency-weighted count of every pair;
        * ``pair_words``   -- which word types currently contain a given pair;
        * ``heap``         -- a lazily-invalidated max-heap over ``pair_counts``.

        Applying a merge then costs time proportional to the words that actually
        contain the merged pair, not to the corpus.

        **Determinism.** Word types are loaded in sorted order; the heap is keyed
        ``(-count, packed_pair)`` so that ties in count are broken by the
        lexicographically smallest ``(left_id, right_id)`` exactly as the spec
        requires; and the set of affected words is iterated in sorted order. No
        step consults a hash-ordered container in a way that can influence which
        merge is chosen.

        **Pair packing.** A pair is carried through the index as the single
        integer ``left * stride + right`` rather than as a ``(left, right)``
        tuple. With ``stride`` greater than any token id the packing is a
        bijection *and* order-preserving, so ordering on the packed value is
        identical to ordering on the tuple and the tie-break rule is unaffected.
        The point is memory: the index holds one key per distinct pair in three
        structures at once, and a tuple key costs several times what an int does.
        """
        # ``stride`` must exceed every id that can ever be assigned.
        stride = max(target_vocab_size, len(self.vocab)) + 1

        words, freqs = self._initial_words(word_freqs)
        pair_counts, pair_words, heap = _build_pair_index(
            words, freqs, stride, min_frequency
        )
        record = self.config.record_merge_counts
        self._merge_counts = []

        bar = None
        if progress:
            from tqdm import tqdm

            bar = tqdm(
                total=target_vocab_size - len(self.vocab), desc="learn merges", unit="merge"
            )

        reason = ""
        rank = 0
        while len(self.vocab) < target_vocab_size:
            best_packed = -1
            best_count = 0
            # Lazy deletion: an entry is current iff its recorded count still
            # matches ``pair_counts``. Every count change pushes a fresh entry, so
            # the true maximum is always somewhere in the heap.
            while heap:
                neg_count, packed = heapq.heappop(heap)
                count = pair_counts.get(packed, 0)
                if count == -neg_count and count > 0:
                    best_packed, best_count = packed, count
                    break
            if best_packed < 0:
                reason = "no pairs remaining"
                break
            if best_count < min_frequency:
                reason = f"no pair reached min_frequency={min_frequency}"
                break

            left, right = divmod(best_packed, stride)
            token = self.vocab[left] + self.vocab[right]
            if token in self._token_to_id:
                # A merge whose result already exists would consume a rank without
                # growing the vocabulary. BPE's derivation structure makes this
                # unreachable for a fixed merge order, but guarding is cheap and
                # keeps a degenerate corpus from spinning the loop forever.
                del pair_counts[best_packed]
                pair_words.pop(best_packed, None)
                continue
            new_id = self._register(token)
            self.merges[(left, right)] = new_id
            self.merge_ranks[(left, right)] = rank
            rank += 1
            if record:
                self._merge_counts.append(best_count)

            self._apply_merge(
                best_packed,
                left,
                right,
                new_id,
                stride,
                words,
                freqs,
                pair_counts,
                pair_words,
                heap,
                min_frequency,
            )
            if bar is not None:
                bar.update(1)

            # The lazily-invalidated heap accumulates superseded entries. Once the
            # stale majority dominates, rebuilding from the live counts is cheaper
            # in both memory and pop time than continuing to sift through them.
            if len(heap) > 4 * len(pair_counts) + 1024:
                heap = [(-c, p) for p, c in pair_counts.items()]
                heapq.heapify(heap)

        if bar is not None:
            bar.close()
        return reason

    @staticmethod
    def _apply_merge(
        packed_pair: int,
        left: int,
        right: int,
        new_id: int,
        stride: int,
        words: List[List[int]],
        freqs: List[int],
        pair_counts: Dict[int, int],
        pair_words: Dict[int, Set[int]],
        heap: List[Tuple[int, int]],
        min_frequency: int = 1,
    ) -> None:
        """Rewrite every word containing ``pair`` and patch the pair index.

        Only pairs whose count actually changes are touched. Withdrawing and
        re-adding *every* pair in each affected word would give identical counts,
        but it costs a dict write and a heap push per pair per merge; on the
        byte-level variant, where a word is ~20 symbols long and a merge typically
        disturbs 4 of its pairs, that is an order of magnitude of wasted work and a
        heap that grows large enough to dominate memory. Taking the multiset
        difference between the word's old and new pairs keeps the arithmetic
        identical while touching only what moved.
        """
        affected = sorted(pair_words.pop(packed_pair, ()))

        # Pairs created by this merge (they all involve ``new_id``) accumulate
        # their count word by word as the loop below proceeds, so they are only
        # safe to prune once every affected word has been folded in. Pairs the
        # merge *destroys* cannot gain occurrences in the same iteration -- gaining
        # one would require involving ``new_id``, which by definition they do not --
        # so those are prunable immediately.
        created: Set[int] = set()

        for i in affected:
            word = words[i]
            f = freqs[i]

            # Greedy left-to-right replacement, matching what ``encode`` does.
            merged: List[int] = []
            j = 0
            limit = len(word) - 1
            while j < len(word):
                if j < limit and word[j] == left and word[j + 1] == right:
                    merged.append(new_id)
                    j += 2
                else:
                    merged.append(word[j])
                    j += 1
            words[i] = merged

            old_pairs: Dict[int, int] = {}
            for a, b in zip(word, word[1:]):
                p = a * stride + b
                old_pairs[p] = old_pairs.get(p, 0) + 1
            new_pairs: Dict[int, int] = {}
            for a, b in zip(merged, merged[1:]):
                p = a * stride + b
                new_pairs[p] = new_pairs.get(p, 0) + 1

            for p in old_pairs.keys() | new_pairs.keys():
                still_present = new_pairs.get(p, 0)
                change = still_present - old_pairs.get(p, 0)
                if change:
                    count = pair_counts.get(p, 0) + change * f
                    if change > 0:
                        # Freshly created; its total is still being assembled.
                        created.add(p)
                        pair_counts[p] = count
                        heapq.heappush(heap, (-count, p))
                    elif count >= min_frequency:
                        pair_counts[p] = count
                        heapq.heappush(heap, (-count, p))
                    else:
                        pair_counts.pop(p, None)
                        pair_words.pop(p, None)
                        continue
                if still_present:
                    pair_words[p].add(i)
                else:
                    bucket = pair_words.get(p)
                    if bucket is not None:
                        bucket.discard(i)
                        if not bucket:
                            pair_words.pop(p, None)

        # Now that every affected word has contributed, the new pairs' counts are
        # final and the sub-threshold ones can never be selected again.
        if min_frequency > 1:
            for p in created:
                if pair_counts.get(p, 0) < min_frequency:
                    pair_counts.pop(p, None)
                    pair_words.pop(p, None)

    @staticmethod
    def _apply_merge_multi(
        packed_pair: int,
        left: int,
        right: int,
        new_id: int,
        stride: int,
        words: List[List[int]],
        freqs: List[Tuple[int, ...]],
        domain_counts: List[Dict[int, int]],
        pooled_counts: Dict[int, int],
        pair_words: Dict[int, Set[int]],
        on_change,
        min_frequency: int = 1,
        flags: Optional[Sequence[bool]] = None,
    ) -> Tuple[List[int], List[int]]:
        """:meth:`_apply_merge` for word frequencies that are per-domain vectors.

        The rewrite and the old/new pair multiset difference are exactly those of
        :meth:`_apply_merge`; each scalar update ``change * f`` becomes one update
        per domain plus one to the pooled count. Pruning is decided on the
        **pooled** count only, by the same monotonicity argument as the scalar
        trainer: once both symbols exist, a pair's pooled count never increases,
        so a pooled count below ``min_frequency`` can never be selected by any
        policy that requires ``min_frequency`` (a per-domain count is bounded by
        the pooled one).

        ``on_change(p)`` is called once per pair whose counts moved and survived,
        after all affected words have been folded in, so callers can push fresh
        heap entries for whichever priority queues they maintain. Returns
        ``(fired, fired_flagged)``: the number of times the merge actually fired
        per domain (greedy non-overlapping replacements times frequency), which
        is the exact reduction in that domain's token count, and the same
        restricted to words whose ``flags`` entry is true.
        """
        affected = sorted(pair_words.pop(packed_pair, ()))
        k = len(domain_counts)
        fired = [0] * k
        fired_flagged = [0] * k
        touched: Set[int] = set()
        created: Set[int] = set()

        for i in affected:
            word = words[i]
            fv = freqs[i]

            merged: List[int] = []
            j = 0
            limit = len(word) - 1
            replacements = 0
            while j < len(word):
                if j < limit and word[j] == left and word[j + 1] == right:
                    merged.append(new_id)
                    j += 2
                    replacements += 1
                else:
                    merged.append(word[j])
                    j += 1
            words[i] = merged
            flagged = flags is not None and flags[i]
            for d in range(k):
                if fv[d]:
                    fired[d] += replacements * fv[d]
                    if flagged:
                        fired_flagged[d] += replacements * fv[d]

            old_pairs: Dict[int, int] = {}
            for a, b in zip(word, word[1:]):
                p = a * stride + b
                old_pairs[p] = old_pairs.get(p, 0) + 1
            new_pairs: Dict[int, int] = {}
            for a, b in zip(merged, merged[1:]):
                p = a * stride + b
                new_pairs[p] = new_pairs.get(p, 0) + 1

            for p in sorted(old_pairs.keys() | new_pairs.keys()):
                still_present = new_pairs.get(p, 0)
                change = still_present - old_pairs.get(p, 0)
                if change:
                    for d in range(k):
                        if fv[d]:
                            counts = domain_counts[d]
                            value = counts.get(p, 0) + change * fv[d]
                            if value:
                                counts[p] = value
                            else:
                                counts.pop(p, None)
                    pooled = pooled_counts.get(p, 0) + change * sum(fv)
                    if change > 0:
                        created.add(p)
                        pooled_counts[p] = pooled
                        touched.add(p)
                    elif pooled >= min_frequency and pooled > 0:
                        pooled_counts[p] = pooled
                        touched.add(p)
                    else:
                        _drop_pair(p, domain_counts, pooled_counts, pair_words)
                        touched.discard(p)
                        continue
                if still_present:
                    pair_words.setdefault(p, set()).add(i)
                else:
                    bucket = pair_words.get(p)
                    if bucket is not None:
                        bucket.discard(i)
                        if not bucket:
                            pair_words.pop(p, None)

        if min_frequency > 1:
            for p in created:
                if pooled_counts.get(p, 0) < min_frequency:
                    _drop_pair(p, domain_counts, pooled_counts, pair_words)
                    touched.discard(p)
        for p in sorted(touched):
            if p in pooled_counts:
                on_change(p)
        return fired, fired_flagged

    # ------------------------------------------------------------------
    # Replay (counting only; never learns a merge)
    # ------------------------------------------------------------------

    def replay_merge_counts(
        self,
        word_freqs: Dict[str, int],
        check_max: bool = True,
        stats: Optional[Dict[str, int]] = None,
    ) -> Tuple[List[int], int]:
        """Replay this tokenizer's saved merges on ``word_freqs``, recording counts.

        Returns ``(counts, first_failure_rank)`` where ``counts[m]`` is the pair
        count of the merge at rank ``m`` (0-indexed) at the moment it would have
        been selected, and ``first_failure_rank`` is ``-1`` when every saved
        merge was the maximum live pair under the trainer's tie-break (so the
        replay provably reproduces training), or the first rank where it was not.

        The index is built exactly as :meth:`_learn_merges` builds it, but
        **without** ``min_frequency`` pruning: pruning never changes the count of
        a pair that is selected, and skipping it rules out subtle mismatches.
        When ``check_max`` is true, pairs the trainer's duplicate-token guard
        would have discarded (their concatenation was already a token *at that
        point*, i.e. has an id below the merge's own new id) are discarded here
        too before the maximum is read. The check is meaningful only on the
        corpus the merges were learned on; on any other corpus pass
        ``check_max=False`` and treat the counts as observations.

        If ``stats`` is given it receives ``tokens_initial`` and ``tokens_final``:
        the frequency-weighted token count of ``word_freqs`` before any merge and
        after all of them (equal to encoding every pre-token).
        """
        if stats is not None:
            stats["tokens_initial"] = sum(
                f * len(self._base_symbol_ids(w)) for w, f in word_freqs.items()
            )
            stats["tokens_final"] = stats["tokens_initial"]
        if not self.merges:
            return [], -1
        stride = len(self.vocab) + 1
        words, freqs = self._initial_words(word_freqs)
        pair_counts, pair_words, heap = _build_pair_index(words, freqs, stride, 1)
        token_to_id = self._token_to_id
        ranked = sorted((rank, pair) for pair, rank in self.merge_ranks.items())
        counts: List[int] = []
        first_failure = -1
        for rank, (left, right) in ranked:
            new_id = self.merges[(left, right)]
            packed = left * stride + right
            count = pair_counts.get(packed, 0)
            counts.append(count)
            if check_max and first_failure < 0:
                top = _peek_valid(heap, pair_counts)
                while top is not None:
                    a, b = divmod(top[1], stride)
                    existing = token_to_id.get(self.vocab[a] + self.vocab[b])
                    if top[1] != packed and existing is not None and existing < new_id:
                        # The trainer's duplicate guard deletes this pair.
                        heapq.heappop(heap)
                        pair_counts.pop(top[1], None)
                        pair_words.pop(top[1], None)
                        top = _peek_valid(heap, pair_counts)
                        continue
                    break
                if top is None or top != (-count, packed) or count <= 0:
                    first_failure = rank
            if count > 0:
                self._apply_merge(
                    packed, left, right, new_id, stride, words, freqs,
                    pair_counts, pair_words, heap, 1,
                )
            if len(heap) > 4 * len(pair_counts) + 1024:
                heap[:] = [(-c, p) for p, c in pair_counts.items()]
                heapq.heapify(heap)
        if stats is not None:
            singles = 0
            for w, f in word_freqs.items():
                n = len(self._base_symbol_ids(w))
                if n < 2:
                    singles += f * n
            stats["tokens_final"] = singles + sum(
                f * len(w) for w, f in zip(words, freqs)
            )
        return counts, first_failure

    # ------------------------------------------------------------------
    # Encoding / decoding
    # ------------------------------------------------------------------

    def encode(self, text: str) -> List[int]:
        """Encode ``text`` to token ids. Never emits UNK for valid input."""
        if not text:
            return []
        text = normalize(text, self.config.normalization)
        cache = self._encode_cache
        limit = self.config.encode_cache_size
        out: List[int] = []
        for piece in pretokenize(text, self.config.pretokenize_pattern):
            hit = cache.get(piece)
            if hit is None:
                hit = tuple(self._encode_pretoken(piece))
                if len(cache) < limit:
                    cache[piece] = hit
            out.extend(hit)
        return out

    def _encode_pretoken(self, piece: str) -> List[int]:
        """Apply learned merges to one pre-token, lowest rank first.

        Applying the whole lowest-rank merge in one left-to-right sweep (rather
        than one occurrence at a time) reproduces training behaviour exactly, so
        the segmentation a token sequence implies is the one the merges were
        learned under.
        """
        ids = self._base_symbol_ids(piece)
        if len(ids) < 2:
            return ids
        ranks = self.merge_ranks
        merges = self.merges
        while True:
            best_rank = None
            best_pair: Optional[Pair] = None
            for a, b in zip(ids, ids[1:]):
                r = ranks.get((a, b))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pair = r, (a, b)
            if best_pair is None:
                return ids
            left, right = best_pair
            new_id = merges[best_pair]
            merged: List[int] = []
            j = 0
            limit = len(ids) - 1
            while j < len(ids):
                if j < limit and ids[j] == left and ids[j + 1] == right:
                    merged.append(new_id)
                    j += 2
                else:
                    merged.append(ids[j])
                    j += 1
            ids = merged
            if len(ids) < 2:
                return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode token ids back to text.

        ``errors="replace"`` only ever triggers on a *truncated* id sequence (one
        that cuts a multi-byte character in half); complete sequences produced by
        ``encode`` always decode exactly.
        """
        vocab = self.vocab
        return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_boundaries(self, text: str) -> List[int]:
        """Byte offsets into ``text.encode("utf-8")`` where tokens begin.

        Used by the conjunct-integrity metric. Byte offsets rather than character
        offsets because a byte-level tokenizer can legitimately place a boundary
        in the middle of a character -- which is itself a violation we want to
        count, not an error to hide.
        """
        text = normalize(text, self.config.normalization)
        bounds: List[int] = []
        offset = 0
        for piece in pretokenize(text, self.config.pretokenize_pattern):
            for tid in self._encode_pretoken(piece):
                bounds.append(offset)
                offset += len(self.vocab[tid])
        return bounds

    # ------------------------------------------------------------------
    # Persistence -- see nepbpe/io.py for the schema
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        from nepbpe.io import save_tokenizer

        save_tokenizer(self, path)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        from nepbpe.io import load_into

        return load_into(cls, path)


def _build_pair_index(
    words: List[List[int]],
    freqs: List[int],
    stride: int,
    min_frequency: int,
) -> Tuple[Dict[int, int], Dict[int, Set[int]], List[Tuple[int, int]]]:
    """Build ``(pair_counts, pair_words, heap)`` for the scalar trainer.

    Shared by :meth:`BPETokenizer._learn_merges` and
    :meth:`BPETokenizer.replay_merge_counts` so both start from an identical
    index. ``pair_words`` is a ``defaultdict(set)`` because ``_apply_merge``
    relies on that.
    """
    pair_counts: Dict[int, int] = defaultdict(int)
    pair_words: Dict[int, Set[int]] = defaultdict(set)
    for i, word in enumerate(words):
        f = freqs[i]
        for a, b in zip(word, word[1:]):
            packed = a * stride + b
            pair_counts[packed] += f
            pair_words[packed].add(i)

    # Sub-threshold pairs can be discarded outright, which is exact rather
    # than approximate. Once both of a pair's symbols exist, its count is
    # non-increasing for the rest of training: every merge mints a *new* id,
    # so no later merge can reintroduce the symbol pair (a, b), while merges
    # consuming an ``a`` or a ``b`` only remove occurrences. A pair already
    # below ``min_frequency`` therefore can never become selectable, and
    # dropping it changes no merge decision -- it only stops the index from
    # carrying millions of singleton pairs contributed by rare word types,
    # which is what otherwise dominates memory on the byte-level variant.
    if min_frequency > 1:
        for p in [p for p, c in pair_counts.items() if c < min_frequency]:
            del pair_counts[p]
            pair_words.pop(p, None)

    heap: List[Tuple[int, int]] = [
        (-count, packed) for packed, count in pair_counts.items()
    ]
    heapq.heapify(heap)
    return pair_counts, pair_words, heap


def _peek_valid(
    heap: List[Tuple[int, int]], pair_counts: Dict[int, int]
) -> Optional[Tuple[int, int]]:
    """Discard stale entries and return the current maximum without popping it."""
    while heap:
        neg_count, packed = heap[0]
        count = pair_counts.get(packed, 0)
        if count == -neg_count and count > 0:
            return heap[0]
        heapq.heappop(heap)
    return None


def _drop_pair(
    packed: int,
    domain_counts: List[Dict[int, int]],
    pooled_counts: Dict[int, int],
    pair_words: Dict[int, Set[int]],
) -> None:
    """Remove a pair from every structure of the multi-domain index."""
    pooled_counts.pop(packed, None)
    pair_words.pop(packed, None)
    for counts in domain_counts:
        counts.pop(packed, None)


class _CorpusStats:
    """Accumulate corpus provenance while streaming it exactly once."""

    def __init__(self) -> None:
        import hashlib

        self.num_bytes = 0
        self.num_lines = 0
        self._hash = hashlib.sha256()

    def wrap(self, corpus_iter: Iterable[str], max_bytes: int = 0):
        """Yield documents while hashing and counting them.

        The hash covers exactly the bytes that were trained on -- including the
        effect of ``max_train_bytes`` -- so the recorded digest identifies the
        actual training subset rather than the corpus it was drawn from.
        """
        for doc in corpus_iter:
            raw = doc.encode("utf-8")
            self._hash.update(raw)
            self.num_bytes += len(raw)
            self.num_lines += 1
            yield doc
            if max_bytes and self.num_bytes >= max_bytes:
                break

    def sha256(self) -> str:
        return self._hash.hexdigest()


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_commit() -> str:
    """Return the checked-out commit without making Git a runtime dependency."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _peak_rss_bytes() -> int:
    """Best-effort process peak RSS in bytes (platform convention corrected)."""
    try:
        import resource

        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux and most BSD-derived Python builds report KiB.
        return rss if sys_platform() == "darwin" else rss * 1024
    except (ImportError, OSError, ValueError):
        return 0


def sys_platform() -> str:
    import sys

    return sys.platform
