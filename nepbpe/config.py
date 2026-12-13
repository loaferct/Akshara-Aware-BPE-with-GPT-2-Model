"""Configuration objects. Nothing that affects output is hardcoded (spec 2, 7).

A run is fully described by a :class:`TokenizerConfig`; it is serialised into the
tokenizer file so any reported number can be traced back to the exact settings
that produced it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from nepbpe.base import DEFAULT_SPECIAL_TOKENS
from nepbpe.pretokenize import DEVANAGARI_AWARE_PATTERN


@dataclass
class TokenizerConfig:
    """Everything needed to reproduce a training run."""

    #: ``"byte_level"``, ``"akshara"``, ``"egc"``, or ``"ospe"``.
    variant: str = "akshara"

    #: Target vocabulary size *including* special tokens and base symbols.
    vocab_size: int = 32000

    #: A pair must occur at least this often to be merged.
    min_frequency: int = 2

    #: Reserved at fixed ids 0..len-1, in this order.
    special_tokens: List[str] = field(default_factory=lambda: list(DEFAULT_SPECIAL_TOKENS))

    #: Pre-tokenization regex. Merges never cross pre-token boundaries.
    pretokenize_pattern: str = DEVANAGARI_AWARE_PATTERN

    #: Unicode normalization form applied before anything else. NFC per spec 2.
    normalization: str = "NFC"

    # -- Variant B (akshara) only -------------------------------------------
    #: An akshara type must appear at least this often in the training corpus to
    #: enter the base inventory. Anything rarer is spelled out in bytes at encode
    #: time (correct but expensive); that rate is measured and reported.
    akshara_min_frequency: int = 2

    #: Hard cap on base inventory size; 0 means unlimited. Guards against a
    #: pathological corpus consuming the whole vocab budget with base symbols.
    max_base_aksharas: int = 0

    #: Optional JSON inventory produced independently of the BPE training
    #: corpus.  This supports controlled language-specific/shared-script
    #: allocation experiments while holding merge exposure fixed.  The JSON is
    #: either a list of unit strings or an object with a ``units`` list.
    base_inventory_path: str = ""

    #: Human-readable condition label stored with the configuration.
    base_inventory_label: str = ""

    # -- Corpus / runtime ----------------------------------------------------
    #: Stop reading the corpus after this many UTF-8 bytes; 0 means read it all.
    #: Recorded in metadata so the trained-on subset is unambiguous.
    max_train_bytes: int = 0

    #: Drop pre-token types rarer than this from the training dictionary. Default
    #: 1 keeps every type (textbook BPE). Raising it trades a small amount of
    #: fidelity for a large memory saving on multi-GB corpora; whatever value is
    #: used is recorded in metadata, since it changes the learned merges.
    min_pretoken_frequency: int = 1

    #: Worker processes for pre-tokenization. 0 means ``os.cpu_count()``.
    num_workers: int = 0

    #: Seed for any RNG. Training is deterministic and does not currently sample,
    #: but the seed is fixed and recorded so that stays auditable.
    seed: int = 0

    #: Maximum number of memoized per-pre-token encoding results.
    encode_cache_size: int = 200_000

    # -- Revision v3 (all opt-in; unset reproduces earlier builds exactly) ----
    #: Record the pair count of every selected merge in
    #: ``TrainingMetadata.merge_counts``. Never changes what is learned.
    record_merge_counts: bool = False

    #: Derive the akshara inventory cap from marginal utility instead of
    #: ``max_base_aksharas`` (see :mod:`nepbpe.inventory_rule`). Empty means
    #: disabled. Keys: ``lambda`` (float >= 0), ``merge_counts_path`` (JSON
    #: written by ``scripts/derive_inventory_cap.py``), ``ranking``
    #: (``"frequency"`` | ``"gain"``), ``fb_mode`` (``"enc"`` | ``"bytes"``) and
    #: ``fb_path`` (JSON map akshara -> fallback cost; required for ``enc``).
    inventory_cap_rule: Dict[str, Any] = field(default_factory=dict)

    #: Domain-block merge schedule (see :mod:`nepbpe.domain_blocks`). Empty
    #: means ordinary single-corpus training.
    merge_schedule: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        # Fields added after artifacts were published are omitted while they hold
        # their defaults, so an unchanged config serialises -- and hashes into
        # ``config_sha256`` -- exactly as it did before they existed.
        for name, default in _OPTIONAL_FIELD_DEFAULTS.items():
            if out.get(name) == default:
                out.pop(name, None)
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TokenizerConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str, overrides: Optional[Dict[str, Any]] = None) -> "TokenizerConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        # Config files may carry a ``corpus:`` block for the CLI; it is not part
        # of the tokenizer config itself.
        raw = {k: v for k, v in raw.items() if k != "corpus"}
        if overrides:
            raw.update(overrides)
        return cls.from_dict(raw)

    def validate(self) -> None:
        if self.variant not in ("byte_level", "akshara", "egc", "ospe"):
            raise ValueError(
                "variant must be one of 'byte_level', 'akshara', 'egc', or "
                f"'ospe', got {self.variant!r}"
            )
        if self.vocab_size < len(self.special_tokens) + 256:
            raise ValueError(
                f"vocab_size {self.vocab_size} is too small: at least "
                f"{len(self.special_tokens) + 256} ids are needed for special tokens "
                "plus the 256 byte base symbols required for the zero-UNK guarantee"
            )
        if self.min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")
        if self.akshara_min_frequency < 1:
            raise ValueError("akshara_min_frequency must be >= 1")
        if self.max_base_aksharas < 0:
            raise ValueError("max_base_aksharas must be >= 0")
        if self.max_train_bytes < 0:
            raise ValueError("max_train_bytes must be >= 0")
        if self.min_pretoken_frequency < 1:
            raise ValueError("min_pretoken_frequency must be >= 1")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if self.encode_cache_size < 0:
            raise ValueError("encode_cache_size must be >= 0")
        if self.normalization not in ("NFC", "NFD", "NFKC", "NFKD", "none"):
            raise ValueError(f"unsupported normalization: {self.normalization!r}")
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("special_tokens contains duplicates")
        if self.inventory_cap_rule:
            _validate_inventory_cap_rule(self)
        if self.merge_schedule:
            _validate_merge_schedule(self)


#: Serialised only when they differ from these defaults (see ``to_dict``).
_OPTIONAL_FIELD_DEFAULTS: Dict[str, Any] = {
    "record_merge_counts": False,
    "inventory_cap_rule": {},
    "merge_schedule": {},
}

_RULE_KEYS = {"lambda", "merge_counts_path", "ranking", "fb_mode", "fb_path"}

_SCHEDULE_KEYS = {
    "domains",
    "allocation_dev",
    "shared_core_merges",
    "core_scoring",
    "allocation",
    "alpha",
    "domain_order",
    "mini_block_size",
    "block_min_pair_count",
    "need_metric",
    "need_signal",
}


def _validate_inventory_cap_rule(cfg: "TokenizerConfig") -> None:
    rule = cfg.inventory_cap_rule
    if not isinstance(rule, dict):
        raise ValueError("inventory_cap_rule must be a mapping")
    unknown = set(rule) - _RULE_KEYS
    if unknown:
        raise ValueError(f"unknown inventory_cap_rule keys: {sorted(unknown)}")
    if cfg.variant != "akshara":
        raise ValueError("inventory_cap_rule applies to the akshara variant only")
    if cfg.max_base_aksharas != 0:
        raise ValueError("inventory_cap_rule requires max_base_aksharas: 0")
    if cfg.base_inventory_path:
        raise ValueError("inventory_cap_rule cannot be combined with base_inventory_path")
    lam = rule.get("lambda")
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or lam < 0:
        raise ValueError("inventory_cap_rule.lambda must be a number >= 0")
    if not rule.get("merge_counts_path"):
        raise ValueError("inventory_cap_rule.merge_counts_path is required")
    if rule.get("ranking", "frequency") not in ("frequency", "gain"):
        raise ValueError("inventory_cap_rule.ranking must be 'frequency' or 'gain'")
    fb_mode = rule.get("fb_mode", "enc")
    if fb_mode not in ("enc", "bytes"):
        raise ValueError("inventory_cap_rule.fb_mode must be 'enc' or 'bytes'")
    if fb_mode == "enc" and not rule.get("fb_path"):
        raise ValueError("inventory_cap_rule.fb_mode 'enc' requires fb_path")


def _validate_merge_schedule(cfg: "TokenizerConfig") -> None:
    sched = cfg.merge_schedule
    if not isinstance(sched, dict):
        raise ValueError("merge_schedule must be a mapping")
    unknown = set(sched) - _SCHEDULE_KEYS
    if unknown:
        raise ValueError(f"unknown merge_schedule keys: {sorted(unknown)}")
    if cfg.variant not in ("akshara", "byte_level"):
        raise ValueError("merge_schedule is implemented for the akshara and byte_level variants")
    domains = sched.get("domains")
    if not isinstance(domains, dict) or not domains:
        raise ValueError("merge_schedule.domains must map domain name -> training file")
    if sched.get("core_scoring", "pooled") not in ("pooled", "min_normalized"):
        raise ValueError("merge_schedule.core_scoring must be 'pooled' or 'min_normalized'")
    allocation = sched.get("allocation", "need_based")
    if allocation not in ("equal", "temperature", "need_based", "parallel_equal"):
        raise ValueError(
            "merge_schedule.allocation must be one of equal, temperature, "
            "need_based, parallel_equal"
        )
    if int(sched.get("shared_core_merges", 0)) < 0:
        raise ValueError("merge_schedule.shared_core_merges must be >= 0")
    if int(sched.get("mini_block_size", 250)) < 1:
        raise ValueError("merge_schedule.mini_block_size must be >= 1")
    if int(sched.get("block_min_pair_count", cfg.min_frequency)) < 1:
        raise ValueError("merge_schedule.block_min_pair_count must be >= 1")
    if float(sched.get("alpha", 0.5)) < 0:
        raise ValueError("merge_schedule.alpha must be >= 0")
    if sched.get("need_metric", "tpu") not in ("tpu", "tpu_dev"):
        raise ValueError("merge_schedule.need_metric must be 'tpu' or 'tpu_dev'")
    signal = sched.get("need_signal", "train_counts")
    if signal not in ("train_counts", "allocation_dev"):
        raise ValueError(
            "merge_schedule.need_signal must be 'train_counts' or 'allocation_dev'"
        )
    if signal == "allocation_dev":
        dev = sched.get("allocation_dev")
        if not isinstance(dev, dict) or set(dev) != set(domains):
            raise ValueError(
                "need_signal 'allocation_dev' requires allocation_dev for every domain"
            )
    order = sched.get("domain_order")
    if order is not None and sorted(order) != sorted(domains):
        raise ValueError("merge_schedule.domain_order must list every domain exactly once")
