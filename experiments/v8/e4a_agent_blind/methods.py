"""Stage 1 of E4a (PROTOCOL.md §5): the investigation and the evidence the
diagnostician reads.

Per incident and test question: ``investigate`` over the opaque changes ``c1``–``c4``
(cells ``baseline``, ``candidate``, ``only_ci``, ``all_but_ci``), GB's harmful and
helpful lists and direction, B0 (blame all four) and B2 (revert one change at a time,
one run each, plus its flips on runs 1–5), and per cell:

* 3 sample answers;
* the retrieved chunks (document id, chunk index, text) for ``baseline``,
  ``candidate`` and each ``only_ci``;
* the prompt length in characters and the mean answer length in words.

Every field uses only the opaque ids.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from glassbox.v7.intervene import InterventionSettings
from glassbox.v7.investigate import investigate

HERE = Path(__file__).resolve().parent
B2_EXTRA_RUNS = 5
N_SAMPLES = 3


def _system() -> Any:
    key = "e4a_system"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HERE / "system.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def b2_blame(candidate: str, reverted: Dict[str, str]) -> List[str]:
    """B2: with the candidate run wrong, blame changes whose reverted run is correct."""
    if candidate != "wrong":
        return []
    return [c for c, label in reverted.items() if label == "correct"]


def cell_configs(ids: Sequence[str]) -> Dict[str, Dict[str, int]]:
    """The opaque configuration of each cell."""
    base = {c: 0 for c in ids}
    cand = {c: 1 for c in ids}
    cells: Dict[str, Dict[str, int]] = {"baseline": base, "candidate": cand}
    for c in ids:
        cells[f"only_{c}"] = {**base, c: 1}
        cells[f"all_but_{c}"] = {**cand, c: 0}
    return cells


def evidence(system: Any, release: Any, q: Dict[str, Any]) -> Dict[str, Any]:
    """Per cell: sample answers, retrieved chunks, prompt and answer lengths.

    Uses the stage's own runs 0–2 (the same blocks the investigation sampled).
    """
    ids = [f.name for f in release.factors]
    out: Dict[str, Any] = {}
    for cell, opaque in cell_configs(ids).items():
        cfg = release.resolve(opaque)
        rows = [system.answer(cfg, q, i) for i in range(N_SAMPLES)]
        msgs = rows[0][3]
        entry: Dict[str, Any] = {
            "samples": [{"label": r[0], "answer": r[1]} for r in rows],
            "prompt_chars": sum(len(m["content"]) for m in msgs),
            "mean_answer_words": round(
                sum(len(r[1].split()) for r in rows) / len(rows), 2
            ),
        }
        if not cell.startswith("all_but_"):
            entry["retrieved"] = [
                {"doc": h["doc"], "chunk": h["i"], "text": h["text"]}
                for h in rows[0][2]
            ]
        out[cell] = entry
    return out


def run_incident(
    system: Any,
    release: Any,
    questions: Sequence[Dict[str, Any]],
    out_dir: Path,
    settings: InterventionSettings,
) -> Dict[str, Dict[str, Any]]:
    """GB, B0, B2 and the evidence for one incident, per question.

    Raises:
        ValueError: If ``settings.n_per_cell`` is too small for B2's flip check.
    """
    if settings.n_per_cell < B2_EXTRA_RUNS + 1:
        raise ValueError(f"n_per_cell must be at least {B2_EXTRA_RUNS + 1}")
    sysm = _system()
    inv = investigate(
        sysm.make_incident(system, release, questions), Path(out_dir) / "work", settings
    )
    ids = [f.name for f in release.factors]
    by_id = {q["id"]: q for q in questions}
    rows: Dict[str, Dict[str, Any]] = {}
    for finding in inv.findings:
        paths = finding.intervention["paths"]

        def label(cell: str, i: int) -> str:
            return str(sysm.outcome(Path(paths[cell][i])))

        def b2_at(i: int) -> List[str]:
            return b2_blame(
                label("candidate", i), {c: label(f"all_but_{c}", i) for c in ids}
            )

        first = b2_at(0)
        rows[finding.case] = {
            "GB": list(finding.harmful or []),
            "GB_helpful": list(finding.helpful or []),
            "GB_attributed": list(finding.attributed),
            "direction": finding.direction,
            "B0": list(ids),
            "B2": first,
            "B2_flips": sum(b2_at(i) != first for i in range(1, B2_EXTRA_RUNS + 1)),
            "cells": finding.outcome_counts,
            "evidence": evidence(system, release, by_id[finding.case]),
        }
    for case, timing in inv.timings.items():
        rows[case]["timing"] = timing
    return rows
