"""Scoring of E4a (PROTOCOL.md §8), run after unsealing.

Inputs: the incident truth and recovery from stage 2, the committed diagnosis, the
sealed file (declared classes and intent), and GB's and B2's stage-1 lists.

* **D1** cause named: diagnosed harmful set == true harmful set on ≥ 2 of 3 incidents.
  ``weak`` changes count neither way: they are removed from both sets before comparing.
* **D2** no benign change blamed: ≤ 1 benign change in the diagnosed sets.
* **D3** fault class named: diagnosed class == sealed class on ≥ 0.75 of the true
  harmful changes the diagnosis named. Not testable below 3.
* **D4** fix verified: ``diag_fix`` verified on ≥ 0.80 of regressed questions, pooled.
  Not testable below 6. A regressed question whose diagnosis reverts nothing counts as
  not verified.

Overall PASS iff the gate passed, the hash matched, every testable criterion passed,
≥ 3 true harmful changes and ≥ 6 regressed questions. INCONCLUSIVE if the gate failed,
the hash mismatched, or a count is short. FAIL otherwise.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

D1_MIN_INCIDENTS = 2
D2_MAX_BENIGN = 1
D3_BAR, D3_MIN = 0.75, 3
D4_BAR, D4_MIN = 0.80, 6
MIN_HARMFUL, MIN_REGRESSED = 3, 6
_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.S)


def parse_diagnosis(text: str) -> Dict[str, Dict[str, Any]]:
    """The machine-readable part of DIAGNOSIS.md: the first ```json block.

    Shape: ``{"I1": {"harmful": ["c2"], "classes": {"c2": "retrieval_miss"},
    "fix": ["c2"], "confidence": 4, "minutes": 30}, "I2": ..., "I3": ...}``.

    Raises:
        ValueError: If the block is missing or malformed.
    """
    m = _JSON_BLOCK.search(text)
    if not m:
        raise ValueError("DIAGNOSIS.md has no ```json block")
    data: Dict[str, Dict[str, Any]] = json.loads(m.group(1))
    for iid in ("I1", "I2", "I3"):
        d = data.get(iid)
        if not isinstance(d, dict):
            raise ValueError(f"diagnosis lacks incident {iid}")
        for k in ("harmful", "classes", "fix", "confidence"):
            if k not in d:
                raise ValueError(f"diagnosis {iid} lacks {k!r}")
        if set(d["classes"]) != set(d["harmful"]):
            raise ValueError(
                f"diagnosis {iid}: classes must cover exactly the harmful set"
            )
    return data


def _scored_set(names: Sequence[str], truth: Mapping[str, str]) -> set:
    return {c for c in names if truth.get(c) != "weak"}


def _rate(hits: int, n: int) -> Optional[float]:
    return round(hits / n, 4) if n else None


def blame_scores(
    blame: Mapping[str, Sequence[str]], truth: Mapping[str, Mapping[str, str]]
) -> Dict[str, Any]:
    """D1/D2-style scores for any per-incident blame sets (diagnosis, GB, B2)."""
    exact = []
    benign_blamed = 0
    for iid, t in truth.items():
        true_h = {c for c, v in t.items() if v == "harmful"}
        named = _scored_set(blame.get(iid, []), t)
        exact.append(named == true_h)
        benign_blamed += sum(1 for c in blame.get(iid, []) if t.get(c) == "benign")
    return {"exact_incidents": sum(exact), "benign_blamed": benign_blamed}


def criteria(
    truth: Mapping[str, Mapping[str, str]],
    regressed: Mapping[str, Mapping[str, bool]],
    recovery: Mapping[str, Mapping[str, Any]],
    diagnosis: Mapping[str, Mapping[str, Any]],
    sealed: Mapping[str, Any],
    gate_passed: bool,
    hash_ok: bool,
) -> Dict[str, Any]:
    """D1–D4 and the overall verdict."""
    diag_sets = {iid: list(d["harmful"]) for iid, d in diagnosis.items()}
    bs = blame_scores(diag_sets, truth)
    d1 = {
        "exact_incidents": bs["exact_incidents"],
        "n": len(truth),
        "pass": bs["exact_incidents"] >= D1_MIN_INCIDENTS,
    }
    d2 = {
        "benign_blamed": bs["benign_blamed"],
        "pass": bs["benign_blamed"] <= D2_MAX_BENIGN,
    }
    hits = n3 = 0
    for iid, t in truth.items():
        for c in diagnosis[iid]["harmful"]:
            if t.get(c) == "harmful":
                n3 += 1
                declared = sealed["incidents"][iid]["changes"][c]["class"]
                hits += diagnosis[iid]["classes"][c] == declared
    d3 = {"hits": hits, "n": n3, "value": _rate(hits, n3), "testable": n3 >= D3_MIN}
    d3["pass"] = (hits / n3 >= D3_BAR) if d3["testable"] else None
    hits4 = n4 = 0
    for iid, qs in regressed.items():
        for qid, reg in qs.items():
            if not reg:
                continue
            n4 += 1
            arm = recovery.get(iid, {}).get(qid, {}).get("arms", {}).get("diag_fix", {})
            hits4 += bool(arm.get("verified"))
    d4 = {"hits": hits4, "n": n4, "value": _rate(hits4, n4), "testable": n4 >= D4_MIN}
    d4["pass"] = (hits4 / n4 >= D4_BAR) if d4["testable"] else None
    n_harmful = sum(v == "harmful" for t in truth.values() for v in t.values())
    out = {
        "D1": d1,
        "D2": d2,
        "D3": d3,
        "D4": d4,
        "n_true_harmful": n_harmful,
        "n_regressed": n4,
        "gate_passed": gate_passed,
        "hash_ok": hash_ok,
    }
    if not gate_passed or not hash_ok or n_harmful < MIN_HARMFUL or n4 < MIN_REGRESSED:
        out["overall"] = "INCONCLUSIVE"
    elif all(x["pass"] is not False for x in (d1, d2, d3, d4)):
        out["overall"] = "PASS"
    else:
        out["overall"] = "FAIL"
    return out


def descriptive(
    truth: Mapping[str, Mapping[str, str]],
    stage1: Mapping[str, Mapping[str, Any]],
    diagnosis: Mapping[str, Mapping[str, Any]],
    sealed: Mapping[str, Any],
) -> Dict[str, Any]:
    """GB and B2 scored like D1/D2; intent vs truth; confidence vs correctness."""
    out: Dict[str, Any] = {}
    for method in ("GB", "B2"):
        sets: Dict[str, List[str]] = {}
        for iid, rows in stage1.items():
            named: set = set()
            for row in rows.values():
                named |= set(row[method])
            sets[iid] = sorted(named)
        out[method] = {"blame": sets, **blame_scores(sets, truth)}
    intent = []
    for iid, t in truth.items():
        for c, v in t.items():
            ch = sealed["incidents"][iid]["changes"][c]
            intent.append(
                {
                    "incident": iid,
                    "change": c,
                    "key": ch["key"],
                    "value": ch["value"],
                    "class": ch["class"],
                    "intended_harmful": ch["intended_harmful"],
                    "truth": v,
                }
            )
    out["intent_vs_truth"] = intent
    out["confidence"] = {
        iid: {
            "confidence": d["confidence"],
            "minutes": d.get("minutes"),
            "exact": _scored_set(d["harmful"], truth[iid])
            == {c for c, v in truth[iid].items() if v == "harmful"},
        }
        for iid, d in diagnosis.items()
    }
    return out
