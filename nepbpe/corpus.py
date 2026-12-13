"""Reading the prepared splits.

Splits are stored one document per physical line with newlines escaped (see
``scripts/prepare_data.py``), which keeps them streamable without loading several
GB into memory.
"""

from __future__ import annotations

import os
from typing import Iterator, List, Optional


def _unescape(line: str) -> str:
    out: List[str] = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            nxt = line[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def iter_documents(path: str, max_docs: int = 0, max_bytes: int = 0) -> Iterator[str]:
    """Stream documents from a prepared split file."""
    total = 0
    count = 0
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            doc = _unescape(line.rstrip("\n"))
            yield doc
            count += 1
            if max_docs and count >= max_docs:
                return
            if max_bytes:
                total += len(doc.encode("utf-8"))
                if total >= max_bytes:
                    return


def read_documents(path: str, max_docs: int = 0, max_bytes: int = 0) -> List[str]:
    """Eagerly read a split. Use only for the small evaluation splits."""
    return list(iter_documents(path, max_docs=max_docs, max_bytes=max_bytes))


def iter_shards(paths: List[str], max_bytes: int = 0) -> Iterator[str]:
    """Stream several split files in the given order as one corpus."""
    total = 0
    for path in paths:
        for doc in iter_documents(path):
            yield doc
            if max_bytes:
                total += len(doc.encode("utf-8"))
                if total >= max_bytes:
                    return


def resolve_corpus(spec, max_bytes: int = 0) -> Iterator[str]:
    """Accept a path, a list of paths, or an iterable of strings (spec 3.5 step 1)."""
    if isinstance(spec, str):
        if os.path.isdir(spec):
            paths = sorted(
                os.path.join(spec, f) for f in os.listdir(spec) if f.endswith(".txt")
            )
            return iter_shards(paths, max_bytes=max_bytes)
        return iter_documents(spec, max_bytes=max_bytes)
    if isinstance(spec, (list, tuple)) and spec and all(
        isinstance(s, str) and os.path.exists(s) for s in spec
    ):
        return iter_shards(list(spec), max_bytes=max_bytes)
    return iter(spec)
