"""Serialisation. One self-describing JSON file per tokenizer.

Schema (``format_version`` 1)::

    {
      "format_version":    1,
      "variant":           "akshara" | "byte_level",
      "config":            {...},        # TokenizerConfig, verbatim
      "metadata":          {...},        # TrainingMetadata: corpus hash, versions
      "special_tokens":    {"<|pad|>": 0, ...},   # surface -> fixed id
      "num_base_symbols":  int,
      "akshara_inventory": ["क", ...],   # variant B only, in id order
      "vocab":             ["!", "\"", ...],      # id -> printable token repr
      "merges":            [["a", "b"], ...]      # in learned rank order
    }

Token *bytes* are stored through GPT-2's byte-to-unicode mapping (Radford et al.,
2019): each of the 256 byte values gets a distinct printable, non-whitespace
character, so arbitrary byte strings survive a JSON round trip losslessly and the
file stays human-inspectable. Storing raw text instead would be lossy, because a
byte-level token can hold a fragment of a UTF-8 character that is not a valid
string on its own.

:func:`export_huggingface` additionally writes the ``vocab.json`` + ``merges.txt``
pair for interoperability with external tooling.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Dict, List, Tuple, Type

from nepbpe.base import FORMAT_VERSION, TrainingMetadata
from nepbpe.config import TokenizerConfig


# --------------------------------------------------------------------------
# GPT-2 byte <-> unicode mapping
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def bytes_to_unicode() -> Dict[int, str]:
    """Reversible map from the 256 byte values to printable characters."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    mapped = list(printable)
    spare = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            mapped.append(256 + spare)
            spare += 1
    return {b: chr(c) for b, c in zip(printable, mapped)}


@lru_cache(maxsize=1)
def unicode_to_bytes() -> Dict[str, int]:
    return {ch: b for b, ch in bytes_to_unicode().items()}


def encode_token(token: bytes) -> str:
    table = bytes_to_unicode()
    return "".join(table[b] for b in token)


def decode_token(repr_: str) -> bytes:
    table = unicode_to_bytes()
    return bytes(table[ch] for ch in repr_)


# --------------------------------------------------------------------------
# Save / load
# --------------------------------------------------------------------------


def save_tokenizer(tokenizer, path: str) -> None:
    """Write ``tokenizer`` to ``path`` as a single JSON document."""
    ranked: List[Tuple[int, Tuple[int, int]]] = sorted(
        (rank, pair) for pair, rank in tokenizer.merge_ranks.items()
    )
    payload = {
        "format_version": FORMAT_VERSION,
        "variant": tokenizer.config.variant,
        "config": tokenizer.config.to_dict(),
        "metadata": tokenizer.metadata.to_dict(),
        "special_tokens": dict(tokenizer.special_tokens),
        "num_base_symbols": tokenizer.num_base_symbols,
        "vocab": [encode_token(t) for t in tokenizer.vocab],
        "merges": [
            [encode_token(tokenizer.vocab[a]), encode_token(tokenizer.vocab[b])]
            for _, (a, b) in ranked
        ],
    }
    inventory = getattr(tokenizer, "akshara_inventory", None)
    inventory_key = "akshara_inventory"
    if inventory is None:
        inventory = getattr(tokenizer, "egc_inventory", None)
        inventory_key = "egc_inventory"
    if inventory is not None:
        payload[inventory_key] = [
            a for a, _ in sorted(inventory.items(), key=lambda kv: kv[1])
        ]

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    # Write-then-rename so an interrupted save cannot leave a truncated file that
    # later loads as a silently different tokenizer.
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_into(cls: Type, path: str):
    """Reconstruct a tokenizer of class ``cls`` from ``path``."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    version = payload.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"{path!r} has format_version {version!r}, this build reads {FORMAT_VERSION}"
        )

    config = TokenizerConfig.from_dict(payload["config"])
    tokenizer = cls(config)
    tokenizer.vocab = [decode_token(t) for t in payload["vocab"]]
    tokenizer.special_tokens = dict(payload["special_tokens"])
    tokenizer.num_base_symbols = payload["num_base_symbols"]
    tokenizer.metadata = TrainingMetadata.from_dict(payload.get("metadata", {}))

    # Special-token ids are deliberately excluded from the byte-string lookup:
    # their vocab entry is display text, not content that ``encode`` may produce.
    special_ids = set(tokenizer.special_tokens.values())
    tokenizer._token_to_id = {
        tok: i for i, tok in enumerate(tokenizer.vocab) if i not in special_ids
    }

    token_to_id = tokenizer._token_to_id
    tokenizer.merges = {}
    tokenizer.merge_ranks = {}
    for rank, (left_repr, right_repr) in enumerate(payload["merges"]):
        left, right = decode_token(left_repr), decode_token(right_repr)
        pair = (token_to_id[left], token_to_id[right])
        tokenizer.merges[pair] = token_to_id[left + right]
        tokenizer.merge_ranks[pair] = rank

    inventory = payload.get("akshara_inventory")
    if inventory is not None:
        tokenizer.akshara_inventory = {
            a: token_to_id[a.encode("utf-8")] for a in inventory
        }
        tokenizer._inventory_coverage = tokenizer.metadata.akshara_inventory_coverage

    egc_inventory = payload.get("egc_inventory")
    if egc_inventory is not None:
        tokenizer.egc_inventory = {
            unit: token_to_id[unit.encode("utf-8")] for unit in egc_inventory
        }
        tokenizer._inventory_coverage = tokenizer.metadata.base_inventory_coverage

    tokenizer._restore_runtime_state()
    tokenizer._encode_cache.clear()
    return tokenizer


# --------------------------------------------------------------------------
# HuggingFace-compatible export
# --------------------------------------------------------------------------


def export_huggingface(tokenizer, directory: str) -> None:
    """Write ``vocab.json`` and ``merges.txt`` alongside the native format."""
    os.makedirs(directory, exist_ok=True)
    vocab = {encode_token(tok): i for i, tok in enumerate(tokenizer.vocab)}
    if len(vocab) != tokenizer.vocab_size:
        raise ValueError(
            "cannot export a HuggingFace vocab with duplicate token byte strings; "
            "choose special-token surfaces that do not collide with learned tokens"
        )
    with open(os.path.join(directory, "vocab.json"), "w", encoding="utf-8") as fh:
        json.dump(vocab, fh, ensure_ascii=False)

    ranked = sorted((rank, pair) for pair, rank in tokenizer.merge_ranks.items())
    with open(os.path.join(directory, "merges.txt"), "w", encoding="utf-8") as fh:
        fh.write("#version: 0.2 - nepbpe\n")
        for _, (a, b) in ranked:
            fh.write(f"{encode_token(tokenizer.vocab[a])} {encode_token(tokenizer.vocab[b])}\n")
