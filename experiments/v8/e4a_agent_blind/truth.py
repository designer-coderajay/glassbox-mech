"""Stage 2 of E4a (PROTOCOL.md §7): ground truth and fix verification.

**Reference** (seed ``e4a-reference``): per incident and question, the 10 cells at
``n`` runs each. Per (question, change) two contrasts with a 95% percentile bootstrap
CI (2,000 resamples): *alone* = ``only_c − baseline`` and *in the release* =
``candidate − all_but_c``. A contrast is ``neg`` if its upper bound is ≤ −0.20,
``flat`` if the whole CI lies within ±0.15, else ``unclear``.

**Incident truth** per change: ``harmful`` if ``neg`` (either contrast) on ≥ 3
questions, ``benign`` if ``neg`` on none, else ``weak``.

**Regressed** question: the CI lower bound of baseline − candidate is ≥ 0.20.

**Recovery** (seed ``e4a-recovery``, regressed questions only): arms ``baseline``,
``candidate``, ``diag_fix`` (the committed diagnosis's revert set) and ``gb_fix``
(GB's harmful list). Verified = better than candidate (one-sided permutation
p < 0.05, 999 permutations) and CI lower bound of (fix − baseline) ≥ −0.15 (E1b rule).
Arms with the same configuration share runs; an empty revert set is not run.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Dict, List, Sequence, Tuple

N_BOOT = 2000
N_PERM = 999
ALPHA = 0.05
NEG = 0.20
FLAT = 0.15
REGRESSED_LO = 0.20
HARMFUL_MIN_QUESTIONS = 3
MARGIN = 0.15


def _rng(seed: str) -> random.Random:
    return random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))


def _mean(x: Sequence[int]) -> float:
    return sum(x) / len(x)


def diff_ci(a: Sequence[int], b: Sequence[int], seed: str) -> Tuple[float, float]:
    """95% percentile bootstrap CI of mean(a) − mean(b), resampling each sample."""
    rng = _rng(seed)
    stats = sorted(
        _mean([a[rng.randrange(len(a))] for _ in a])
        - _mean([b[rng.randrange(len(b))] for _ in b])
        for _ in range(N_BOOT)
    )
    return stats[int(0.025 * N_BOOT)], stats[int(0.975 * N_BOOT) - 1]


def contrast_kind(lo: float, hi: float) -> str:
    """``neg`` / ``flat`` / ``unclear`` for a CI of an accuracy difference."""
    if hi <= -NEG:
        return "neg"
    if -FLAT <= lo and hi <= FLAT:
        return "flat"
    return "unclear"


def incident_truth(
    per_q: Dict[str, Dict[str, Any]], ids: Sequence[str]
) -> Dict[str, str]:
    """``harmful`` / ``benign`` / ``weak`` per change over one incident's questions."""
    out = {}
    for c in ids:
        n_neg = sum(
            "neg" in (row["changes"][c]["alone"], row["changes"][c]["in_release"])
            for row in per_q.values()
        )
        if n_neg >= HARMFUL_MIN_QUESTIONS:
            out[c] = "harmful"
        elif n_neg == 0:
            out[c] = "benign"
        else:
            out[c] = "weak"
    return out


def reference_question(
    system: Any, release: Any, q: Dict[str, Any], n: int
) -> Dict[str, Any]:
    """Sample the 10 cells ``n`` times each and label both contrasts per change."""
    ids = [f.name for f in release.factors]
    base_o = {c: 0 for c in ids}
    cand_o = {c: 1 for c in ids}

    def sample(opaque: Dict[str, int]) -> List[int]:
        cfg = release.resolve(opaque)
        return [int(system.answer(cfg, q, i)[0] == "correct") for i in range(n)]

    base, cand = sample(base_o), sample(cand_o)
    tag = f"{release.incident}|{q['id']}"
    reg_lo, reg_hi = diff_ci(base, cand, f"ref-reg|{tag}")
    out: Dict[str, Any] = {
        "n": n,
        "baseline_correct": sum(base),
        "candidate_correct": sum(cand),
        "regressed_ci": [round(reg_lo, 4), round(reg_hi, 4)],
        "regressed": reg_lo >= REGRESSED_LO,
        "changes": {},
    }
    for c in ids:
        only = sample({**base_o, c: 1})
        but = sample({**cand_o, c: 0})
        a_lo, a_hi = diff_ci(only, base, f"ref-alone|{tag}|{c}")
        r_lo, r_hi = diff_ci(cand, but, f"ref-release|{tag}|{c}")
        out["changes"][c] = {
            "only_correct": sum(only),
            "all_but_correct": sum(but),
            "alone_ci": [round(a_lo, 4), round(a_hi, 4)],
            "in_release_ci": [round(r_lo, 4), round(r_hi, 4)],
            "alone": contrast_kind(a_lo, a_hi),
            "in_release": contrast_kind(r_lo, r_hi),
        }
    system.clear()
    return out


def p_greater(a: Sequence[int], b: Sequence[int], seed: str) -> float:
    """One-sided permutation p-value for mean(a) > mean(b)."""
    observed = _mean(a) - _mean(b)
    pooled, n_a, rng = list(a) + list(b), len(a), _rng(seed)
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(pooled)
        if _mean(pooled[:n_a]) - _mean(pooled[n_a:]) >= observed:
            hits += 1
    return (hits + 1) / (N_PERM + 1)


def verified(
    fixed: Sequence[int], cand: Sequence[int], base: Sequence[int], seed: str
) -> bool:
    """E1b rule: better than the candidate and not more than 0.15 below baseline."""
    if p_greater(fixed, cand, f"{seed}|perm") >= ALPHA:
        return False
    return diff_ci(fixed, base, f"{seed}|ci")[0] >= -MARGIN


def recovery_question(
    system: Any,
    release: Any,
    q: Dict[str, Any],
    diag_revert: Sequence[str],
    gb_revert: Sequence[str],
    n: int,
) -> Dict[str, Any]:
    """Run the arms ``n`` times each and apply the verified-recovery rule."""
    ids = [f.name for f in release.factors]
    runs: Dict[str, List[int]] = {}

    def sample(opaque: Dict[str, int]) -> List[int]:
        key = json.dumps(opaque, sort_keys=True)
        if key not in runs:
            cfg = release.resolve(opaque)
            runs[key] = [
                int(system.answer(cfg, q, i)[0] == "correct") for i in range(n)
            ]
        return runs[key]

    base = sample({c: 0 for c in ids})
    cand_o = {c: 1 for c in ids}
    cand = sample(cand_o)
    arms: Dict[str, Any] = {}
    for name, revert in (("diag_fix", diag_revert), ("gb_fix", gb_revert)):
        revert = [c for c in ids if c in set(revert)]
        if not revert:
            arms[name] = {"reverted": [], "run": False}
            continue
        fixed = sample({**cand_o, **{c: 0 for c in revert}})
        seed = f"{release.incident}|{q['id']}|{name}"
        lo, hi = diff_ci(fixed, base, f"{seed}|ci")
        arms[name] = {
            "reverted": revert,
            "run": True,
            "correct": sum(fixed),
            "verified": verified(fixed, cand, base, seed),
            "diff_vs_baseline_ci": [round(lo, 4), round(hi, 4)],
        }
    system.clear()
    return {
        "n": n,
        "baseline_correct": sum(base),
        "candidate_correct": sum(cand),
        "arms": arms,
    }
