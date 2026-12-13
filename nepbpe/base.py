"""Common interface shared by both nepbpe variants and every evaluated baseline.

Keeping the protocol narrow is what lets ``evaluate.py`` run our from-scratch
tokenizers, SentencePiece, HuggingFace models and tiktoken through exactly the
same measurement code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Protocol, runtime_checkable

#: Special tokens are reserved at the *front* of the id space, in this order, so
#: that ``<|pad|>`` is always id 0 regardless of vocab size or variant.
DEFAULT_SPECIAL_TOKENS: List[str] = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]

#: Bumped whenever the on-disk schema changes incompatibly. See ``nepbpe/io.py``.
FORMAT_VERSION = 1


@runtime_checkable
class BaseTokenizer(Protocol):
    """The interface every tokenizer in this project satisfies."""

    def train(
        self,
        corpus_iter: Iterable[str],
        vocab_size: int,
        min_frequency: int,
        special_tokens: List[str],
    ) -> None:
        ...

    def encode(self, text: str) -> List[int]:
        ...

    def decode(self, ids: List[int]) -> str:
        ...

    def save(self, path: str) -> None:
        ...

    @classmethod
    def load(cls, path: str) -> "BaseTokenizer":
        ...

    @property
    def vocab_size(self) -> int:
        ...


@runtime_checkable
class EvaluableTokenizer(Protocol):
    """What the evaluation harness needs on top of :class:`BaseTokenizer`.

    ``token_boundaries`` returns the **byte** offsets into ``text.encode("utf-8")``
    at which each token starts. It powers the conjunct-integrity metric, which asks
    how often a token boundary lands *inside* a Devanagari akshara.

    Byte offsets rather than character offsets: a byte-level tokenizer can place a
    boundary in the middle of a character, and that is a violation the metric must
    be able to see rather than round away.

    Wrappers that cannot recover faithful offsets return ``None`` so the harness
    can report N/A instead of guessing.
    """

    name: str

    def encode(self, text: str) -> List[int]:
        ...

    def token_boundaries(self, text: str) -> Optional[List[int]]:
        ...

    @property
    def vocab_size(self) -> int:
        ...


#: TrainingMetadata fields added after format_version 1 artifacts were published.
_OPTIONAL_METADATA_FIELDS = (
    "merge_counts",
    "inventory_rule",
    "merge_provenance",
    "schedule_summary",
)


@dataclass
class TrainingMetadata:
    """Provenance recorded with every trained tokenizer (spec section 3.5/7).

    Every number reported in the paper must be traceable back to one of these.
    """

    variant: str = ""
    final_vocab_size: int = 0
    num_merges: int = 0
    num_base_symbols: int = 0
    num_special_tokens: int = 0
    corpus_bytes: int = 0
    corpus_words: int = 0
    corpus_lines: int = 0
    corpus_sha256: str = ""
    unique_pretokens: int = 0
    train_seconds: float = 0.0
    stopped_early_reason: str = ""
    config: Dict[str, Any] = field(default_factory=dict)
    library_versions: Dict[str, str] = field(default_factory=dict)
    timestamp_utc: str = ""
    # Variant B only: frequency-weighted fraction of training akshara occurrences
    # covered by the base inventory (uncovered units fall back to bytes).
    akshara_inventory_coverage: Optional[float] = None
    # Generic name used by the revision-v2 EGC and OSPE-style conditions.  The
    # legacy field above is retained so historical artifacts remain readable.
    base_inventory_coverage: Optional[float] = None
    base_inventory_source_sha256: str = ""
    config_sha256: str = ""
    code_commit: str = ""
    peak_rss_bytes: int = 0
    # -- revision v3, all opt-in -------------------------------------------
    # Pair count of every learned merge at the moment it was selected, in rank
    # order. Recorded only with ``TokenizerConfig.record_merge_counts``.
    merge_counts: List[int] = field(default_factory=list)
    # K*, lambda and the counts-file digest when the inventory cap was derived
    # by ``TokenizerConfig.inventory_cap_rule`` (see nepbpe/inventory_rule.py).
    inventory_rule: Dict[str, Any] = field(default_factory=dict)
    # Domain-block schedule: compact parallel per-merge lists (stage, domain,
    # counts at selection) -- see nepbpe/domain_blocks.py.
    merge_provenance: Dict[str, Any] = field(default_factory=dict)
    # Slots per domain, exhaustion points, duplicates skipped, final TPU, and
    # the SHA-256 of every domain file.
    schedule_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict

        out = asdict(self)
        # The revision-v3 fields are omitted while empty so that a run with the
        # new options unset serialises byte-identically to earlier builds.
        for key in _OPTIONAL_METADATA_FIELDS:
            if not out.get(key):
                out.pop(key, None)
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainingMetadata":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


def library_versions() -> Dict[str, str]:
    """Snapshot the versions that could affect training output.

    Recorded so a reviewer can tell whether a mismatch in results is explained by
    a dependency change. ``regex`` matters because it defines pre-tokenization.
    """
    import platform
    import sys

    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "unicodedata": _unicodedata_version(),
    }
    try:
        import regex

        versions["regex"] = regex.__version__
    except Exception:  # pragma: no cover - regex is a hard dependency
        versions["regex"] = "missing"
    try:
        import nepbpe

        versions["nepbpe"] = nepbpe.__version__
    except Exception:  # pragma: no cover
        pass
    return versions


def _unicodedata_version() -> str:
    import unicodedata

    return unicodedata.unidata_version
