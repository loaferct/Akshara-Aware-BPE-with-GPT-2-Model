"""Derive the akshara inventory cap from marginal utility (the lambda rule).

Every base akshara admitted to the inventory costs one merge slot: at a fixed
vocabulary size, ``M_total(K) = vocab_size - n_specials - 256 - K`` merges remain
at cap ``K``. Growing the cap from ``K - 1`` to ``K`` therefore gives up the
*last* merge that would otherwise have been learned, merge number
``M_total(K - 1)``, whose value is its pair count ``c(M_total(K - 1))`` in a
reference run. What the akshara buys is

    gain(a; lambda) = freq(a) * [(fb(a) - 1) + lambda * is_conjunct(a)]

-- the tokens saved by not spelling ``a`` through the byte fallback, plus a stated
price ``lambda`` (tokens per occurrence) for keeping a conjunct whole. The cap is
the largest ``K`` whose next akshara is still worth the merge it displaces:

    K*(lambda) = max { K : gain(a_K; lambda) >= c(M_total(K - 1)) }

**Indexing note.** ``plan_change_prompt.md`` writes the right-hand side as
``c(M_total(K))`` in the headline formula but defines the cost in words, in the
net-savings curve, and in the implied-lambda window as the merge at
``M_total(K - 1)``. The latter is used everywhere here so that the three agree:
``S(K) - S(K - 1) = gain(a_K) - c(M_total(K - 1))``, hence the maximiser of
``S(K; 0)`` is exactly ``K*(0)``. The two readings differ by one merge.

**Monotonicity.** ``c`` is non-increasing in the merge index (a newly created
pair can never outscore the pair just merged), and ``M_total(K - 1)`` falls as
``K`` grows, so the cost side is non-decreasing in ``K``. Under ``gain`` ranking
the gain side is non-increasing, so the inequality holds on a prefix and ``K*``
is found by binary search (checked against a linear scan). Under ``frequency``
ranking gains need not be monotone; the linear scan reports both the first
failure (``K_star_first``, the headline) and the last success
(``K_star_last``).

**Known bias.** The rule *underestimates* an akshara's value: an in-inventory
akshara lets later merges build whole words on top of it, while fallback bytes
can only be merged at byte level. The true optimum is therefore somewhat larger
than ``K*``. This text is written into every output as ``known_bias``.

Every decision uses exact integer/``Fraction`` arithmetic; floats appear only in
reports. Standard library only, like the rest of ``nepbpe`` apart from ``regex``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from nepbpe.devanagari import is_conjunct

KNOWN_BIAS = (
    "The rule underestimates the value of an in-inventory akshara: later merges "
    "can build whole words from it, while its byte-fallback spelling can only be "
    "merged at byte level. The true optimum is therefore somewhat larger than K*. "
    "fb_enc is measured on the akshara in isolation (a single-unit pre-token), "
    "not in context."
)


def merges_total(vocab_size: int, n_specials: int, cap: int) -> int:
    """``M_total(K)``: the merge budget left at inventory cap ``K``."""
    return vocab_size - n_specials - 256 - cap


def fb_bytes(unit: str) -> int:
    """Upper-bound fallback cost: one token per UTF-8 byte."""
    return len(unit.encode("utf-8"))


def as_fraction(value) -> Fraction:
    """Exact rational from a user-facing number (``0.1`` means one tenth)."""
    if isinstance(value, Fraction):
        return value
    return Fraction(str(value))


def gain(freq: int, fb: int, conjunct: bool, lam: Fraction) -> Fraction:
    """``freq * [(fb - 1) + lambda * is_conjunct]``, exactly."""
    return freq * ((fb - 1) + (lam if conjunct else 0))


def check_non_increasing(counts: Sequence[int]) -> int:
    """Index of the first increase in ``counts``, or ``-1`` if non-increasing."""
    for i in range(1, len(counts)):
        if counts[i] > counts[i - 1]:
            return i
    return -1


def rank_units(
    counts: Mapping[str, int],
    fb: Mapping[str, int],
    lam: Fraction,
    ranking: str,
    min_count: int = 1,
) -> List[str]:
    """Candidate aksharas in admission order.

    ``frequency`` keeps the trainer's order ``(-count, akshara)``; ``gain`` sorts
    by ``(-gain, akshara)`` and so may also change *which* aksharas are admitted.
    """
    units = [u for u, c in counts.items() if c >= min_count]
    if ranking == "frequency":
        units.sort(key=lambda u: (-counts[u], u))
    elif ranking == "gain":
        units.sort(key=lambda u: (-gain(counts[u], fb[u], is_conjunct(u), lam), u))
    else:
        raise ValueError(f"unknown ranking {ranking!r}")
    return units


@dataclass
class CapProblem:
    """One instance of the balance equation.

    ``gains[r - 1]`` is the gain of the akshara at rank ``r``; ``merge_counts``
    is ``c`` with ``merge_counts[m - 1] = c(m)``. Ranks ``1..k0`` are always
    admitted (the reference run's own inventory), so the search starts at
    ``k0 + 1``.
    """

    gains: List[Fraction]
    merge_counts: List[int]
    vocab_size: int
    n_specials: int
    k0: int

    def __post_init__(self) -> None:
        bad = check_non_increasing(self.merge_counts)
        if bad >= 0:
            raise ValueError(
                f"merge counts must be non-increasing; c({bad + 1}) > c({bad})"
            )
        if self.k0 < 0:
            raise ValueError("k0 must be >= 0")

    @property
    def base(self) -> int:
        return self.vocab_size - self.n_specials - 256

    @property
    def k_max(self) -> int:
        """Largest cap with a candidate to admit and at least one merge left."""
        return max(self.k0, min(len(self.gains), self.base - 1))

    def cost(self, cap: int) -> int:
        """``c(M_total(cap - 1))``: the merge displaced by admitting rank ``cap``.

        A merge index beyond the reference list was never learned (the reference
        run stopped early below ``min_frequency``), so displacing it costs 0.
        """
        m = merges_total(self.vocab_size, self.n_specials, cap - 1)
        if m < 1:
            raise ValueError(f"cap {cap} leaves no merge to displace")
        return self.merge_counts[m - 1] if m <= len(self.merge_counts) else 0

    def holds(self, cap: int) -> bool:
        return self.gains[cap - 1] >= self.cost(cap)

    def linear(self) -> Tuple[int, int]:
        """``(K_star_first, K_star_last)`` by a full scan."""
        first: Optional[int] = None
        last = self.k0
        for cap in range(self.k0 + 1, self.k_max + 1):
            if self.holds(cap):
                last = cap
            elif first is None:
                first = cap - 1
        return (self.k_max if first is None else first), last

    def binary(self) -> int:
        """Largest ``K`` with the inequality holding, assuming it holds on a prefix."""
        lo, hi = self.k0, self.k_max  # invariant: holds on (k0, lo], fails above hi
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.holds(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def savings(self, cap: int) -> Fraction:
        """``S(K)`` relative to ``k0``: gains admitted minus merges displaced."""
        if cap < self.k0:
            raise ValueError("savings are defined for K >= k0")
        total = Fraction(0)
        for r in range(self.k0 + 1, cap + 1):
            total += self.gains[r - 1] - self.cost(r)
        return total

    def savings_curve(self, caps: Sequence[int]) -> List[Tuple[int, Fraction]]:
        """``S(K)`` at each requested cap, computed with one running sum."""
        wanted = sorted(set(caps))
        out: List[Tuple[int, Fraction]] = []
        total = Fraction(0)
        r = self.k0
        for cap in wanted:
            while r < cap:
                r += 1
                total += self.gains[r - 1] - self.cost(r)
            out.append((cap, total))
        return out


def solve(problem: CapProblem, ranking: str) -> Dict[str, int]:
    """K* for one problem; binary and linear answers must agree under ``gain``."""
    first, last = problem.linear()
    if ranking == "gain":
        searched = problem.binary()
        if searched != last or searched != first:
            raise AssertionError(
                f"binary search K*={searched} disagrees with linear scan "
                f"(first={first}, last={last}) under gain ranking"
            )
        return {"K_star": searched, "K_star_first": first, "K_star_last": last}
    return {"K_star": first, "K_star_first": first, "K_star_last": last}


def implied_lambda(
    ranked: Sequence[str],
    counts: Mapping[str, int],
    fb: Mapping[str, int],
    merge_counts: Sequence[int],
    vocab_size: int,
    n_specials: int,
    center: int,
    half_width: int,
) -> Dict:
    """The lambda at which a window of ranks around ``center`` breaks even.

    Over ranks ``W = center - half_width + 1 .. center + half_width``::

        lambda = (sum_W c(M_total(r - 1)) - sum_W freq(a_r)(fb(a_r) - 1))
                 / sum_W freq(a_r) * is_conjunct(a_r)

    A zero denominator makes lambda undefined; a negative numerator means the
    cap is already justified on compression alone (reported as ``<= 0``).
    """
    lo = center - half_width + 1
    hi = center + half_width
    if lo < 1 or hi > len(ranked):
        return {"center": center, "window": [lo, hi], "status": "window out of range"}
    problem_cost = CapProblem(
        gains=[Fraction(0)] * len(ranked),
        merge_counts=list(merge_counts),
        vocab_size=vocab_size,
        n_specials=n_specials,
        k0=0,
    )
    cost_sum = 0
    compression = 0
    conj_mass = 0
    for r in range(lo, hi + 1):
        unit = ranked[r - 1]
        cost_sum += problem_cost.cost(r)
        compression += counts[unit] * (fb[unit] - 1)
        if is_conjunct(unit):
            conj_mass += counts[unit]
    numerator = cost_sum - compression
    out = {
        "center": center,
        "window": [lo, hi],
        # float() because domain-weighted frequencies are Fractions.
        "numerator": float(numerator),
        "denominator": float(conj_mass),
    }
    if conj_mass == 0:
        out["status"] = "undefined"
    elif numerator < 0:
        out["status"] = "<= 0"
        out["value"] = float(Fraction(numerator, conj_mass))
    else:
        out["status"] = "ok"
        out["value"] = float(Fraction(numerator, conj_mass))
    return out


# --------------------------------------------------------------------------
# Train-time hook (TokenizerConfig.inventory_cap_rule)
# --------------------------------------------------------------------------


def load_merge_counts(path: str) -> Dict:
    """Read ``merge_counts.json`` as written by ``scripts/derive_inventory_cap.py``."""
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict) or not isinstance(payload.get("merge_counts"), list):
        raise ValueError(f"{path!r} is not a merge_counts.json (missing 'merge_counts')")
    for key in ("reference_cap", "vocab_size", "num_special_tokens"):
        if not isinstance(payload.get(key), int):
            raise ValueError(f"{path!r} lacks integer field {key!r}")
    return payload


def apply_config_rule(
    counts: Mapping[str, int], cfg, akshara_min_frequency: int
) -> Tuple[List[str], Dict]:
    """Rank and cap the inventory with ``cfg.inventory_cap_rule``.

    Uses the same functions as ``scripts/derive_inventory_cap.py``.
    **Circularity:** ``c(m)`` comes from a reference run; the run using the rule
    learns slightly different merges. That is accepted and documented; the
    reference artifact's SHA-256 is carried into the returned record.
    """
    rule = cfg.inventory_cap_rule
    lam = as_fraction(rule["lambda"])
    ranking = rule.get("ranking", "frequency")
    fb_mode = rule.get("fb_mode", "enc")
    counts_path = rule["merge_counts_path"]
    payload = load_merge_counts(counts_path)
    if payload["vocab_size"] != cfg.vocab_size:
        raise ValueError(
            f"merge counts were derived at vocab_size {payload['vocab_size']}, "
            f"config has {cfg.vocab_size}"
        )
    if payload["num_special_tokens"] != len(cfg.special_tokens):
        raise ValueError("merge counts were derived with a different special-token count")

    candidates = {u: c for u, c in counts.items() if c >= akshara_min_frequency}
    fb: Dict[str, int] = {u: fb_bytes(u) for u in candidates}
    missing_fb = 0
    fb_sha = ""
    if fb_mode == "enc":
        with open(rule["fb_path"], encoding="utf-8") as fh:
            measured = json.load(fh)
        measured = measured.get("fb_enc", measured) if isinstance(measured, dict) else {}
        for unit in candidates:
            if unit in measured:
                fb[unit] = int(measured[unit])
            else:
                missing_fb += 1  # falls back to the fb_bytes upper bound
        fb_sha = hashlib.sha256(Path(rule["fb_path"]).read_bytes()).hexdigest()

    ranked = rank_units(candidates, fb, lam, ranking, akshara_min_frequency)
    problem = CapProblem(
        gains=[gain(candidates[u], fb[u], is_conjunct(u), lam) for u in ranked],
        merge_counts=[int(x) for x in payload["merge_counts"]],
        vocab_size=cfg.vocab_size,
        n_specials=len(cfg.special_tokens),
        k0=min(payload["reference_cap"], len(ranked)),
    )
    solution = solve(problem, ranking)
    record = {
        "lambda": float(lam),
        "lambda_exact": str(lam),
        "ranking": ranking,
        "fb_mode": fb_mode,
        "reference_cap": payload["reference_cap"],
        "K_star": solution["K_star"],
        "K_star_first": solution["K_star_first"],
        "K_star_last": solution["K_star_last"],
        "merges_at_K_star": merges_total(
            cfg.vocab_size, len(cfg.special_tokens), solution["K_star"]
        ),
        "merge_counts_sha256": hashlib.sha256(Path(counts_path).read_bytes()).hexdigest(),
        "reference_artifact_sha256": payload.get("reference_sha256", ""),
        "fb_path_sha256": fb_sha,
        "fb_missing_used_bytes": missing_fb,
        "circularity_note": (
            "c(m) comes from a reference run; this run learns slightly different "
            "merges. Accepted and documented."
        ),
        "known_bias": KNOWN_BIAS,
    }
    return ranked[: solution["K_star"]], record
