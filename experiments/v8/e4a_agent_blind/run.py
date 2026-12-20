#!/usr/bin/env python3
"""Run E4a (PROTOCOL.md §5–§8) in three stages.

* ``--stage main`` (GPU): competence gate, then the investigation of each sealed
  incident. Writes ``stage1.json``, which names only ``c1``–``c4``.
* ``--stage truth`` (GPU, after DIAGNOSIS.md is committed): reference run and
  recovery. Writes ``truth.json`` (opaque ids only). ``--incident I1`` runs one
  incident, so each can be its own Colab session; every unit is checkpointed.
* ``--stage score`` (CPU, after unsealing): checks the sealed file's sha256 against
  SEALED_HASH.txt and writes ``results.json``.

Usage (Colab, see COLAB.md; --out on Google Drive):
    python3 experiments/v8/e4a_agent_blind/run.py --stage main \\
        --sealed /content/drive/MyDrive/glassbox_runs/e4a/sealed.json \\
        --out /content/drive/MyDrive/glassbox_runs/e4a/attempt1
Tests use ``--backend toy`` (no model).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from glassbox.v7 import compute
from glassbox.v7.checkpoint import Checkpoint
from glassbox.v7.intervene import InterventionSettings

HERE = Path(__file__).resolve().parent
PROTOCOL = "experiments/v8/e4a_agent_blind/PROTOCOL.md v1.0"
N_MAIN, N_REF, N_REC, N_GATE = 30, 100, 60, 10
GATE_MIN, PARSE_MIN = 0.80, 0.95
N_PERM, ALPHA = 999, 0.05
SEEDS = {
    "main": "e4a-main",
    "reference": "e4a-reference",
    "recovery": "e4a-recovery",
    "gate": "e4a-gate",
}
EMBEDDER = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
)
GENERATOR = (
    "Qwen/Qwen2.5-7B-Instruct",
    "a09a35458c702b33eeacc393d103063234e8bc28",
    "4bit",
)
log = logging.getLogger("e4a")


def _mod(name: str) -> Any:
    key = f"e4a_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HERE / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


class Backend:
    """Embedder and generator for ``toy`` or ``hf``."""

    def __init__(self, kind: str, device: str) -> None:
        sysm = _mod("system")
        self.kind = kind
        if kind == "toy":
            self.embedder: Any = sysm.ToyEmbedder()
            self.generator: Any = sysm.ToyGenerator()
            self.rung = ("toy", "-", "-")
        else:  # pragma: no cover - needs models; exercised on Colab
            self.embedder = sysm.STEmbedder(EMBEDDER[0], EMBEDDER[1], device)
            self.generator = sysm.HFGenerator(*GENERATOR[:2], device, GENERATOR[2])
            self.rung = GENERATOR


def _timed(work: Callable[[], Any]) -> Callable[[], Any]:
    def run() -> Any:
        start = time.perf_counter()
        out = work()
        if isinstance(out, dict):
            out["seconds"] = round(time.perf_counter() - start, 3)
        return out

    return run


def _gate(backend: Backend) -> Dict[str, Any]:
    """E1b's gate on the baseline with seed e4a-gate (PROTOCOL §2).

    The parse rate is the share of non-empty answers (a RAG answer has no format to
    parse beyond being present).
    """
    sysm = _mod("system")
    s = sysm.System(backend.embedder, backend.generator, SEEDS["gate"])
    dev = sysm.load_questions("dev")
    rows = [s.answer(sysm.BASE, q, i) for q in dev for i in range(N_GATE)]
    acc = sum(r[0] == "correct" for r in rows) / len(rows)
    parse = sum(bool(r[1].strip()) for r in rows) / len(rows)
    s.clear()
    return {
        "model": backend.rung[0],
        "revision": backend.rung[1],
        "precision": backend.rung[2],
        "accuracy": round(acc, 4),
        "parse_rate": round(parse, 4),
        "n": len(rows),
        "passed": acc >= GATE_MIN and parse >= PARSE_MIN,
    }


def _load_sealed(path: Path) -> Any:
    return _mod("system").load_releases(json.loads(Path(path).read_text("utf-8")))


def stage_main(
    cp: Checkpoint,
    backend: Backend,
    releases: Dict[str, Any],
    test: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Gate, then GB/B0/B2 and evidence per incident and question."""
    sysm, meth = _mod("system"), _mod("methods")
    gate = cp.run("gate", _timed(lambda: _gate(backend)))
    out: Dict[str, Any] = {"gate": gate, "incidents": {}}
    if not gate["passed"]:
        return out
    system = sysm.System(backend.embedder, backend.generator, SEEDS["main"])
    settings = InterventionSettings(N_MAIN, N_PERM, ALPHA, SEEDS["main"])
    for iid, rel in releases.items():
        rows: Dict[str, Any] = {}
        for n, q in enumerate(test, 1):
            log.info("main %s question %d/%d %s", iid, n, len(test), q["id"])

            def work(q: Dict[str, Any] = q, rel: Any = rel) -> Dict[str, Any]:
                with tempfile.TemporaryDirectory() as tmp:
                    row = meth.run_incident(system, rel, [q], Path(tmp), settings)[
                        q["id"]
                    ]
                system.clear()
                return row

            rows[q["id"]] = cp.run(f"main_{iid}_{q['id']}", _timed(work))
        out["incidents"][iid] = rows
    return out


def stage_truth(
    cp: Checkpoint,
    backend: Backend,
    releases: Dict[str, Any],
    test: List[Dict[str, Any]],
    stage1: Dict[str, Any],
    diagnosis: Dict[str, Dict[str, Any]],
    only: Optional[str],
) -> Dict[str, Any]:
    """Reference and recovery per incident (or only ``only``)."""
    sysm, tr = _mod("system"), _mod("truth")
    ref_sys = sysm.System(backend.embedder, backend.generator, SEEDS["reference"])
    rec_sys = sysm.System(backend.embedder, backend.generator, SEEDS["recovery"])
    out: Dict[str, Any] = {}
    for iid, rel in releases.items():
        if only and iid != only:
            continue
        refs: Dict[str, Any] = {}
        recs: Dict[str, Any] = {}
        for n, q in enumerate(test, 1):
            log.info("truth %s question %d/%d %s", iid, n, len(test), q["id"])
            r = cp.run(
                f"ref_{iid}_{q['id']}",
                _timed(
                    lambda q=q, rel=rel: tr.reference_question(ref_sys, rel, q, N_REF)
                ),
            )
            refs[q["id"]] = r
            if r["regressed"]:
                gb = stage1["incidents"][iid][q["id"]]["GB"]
                fix = diagnosis[iid]["fix"]
                recs[q["id"]] = cp.run(
                    f"rec_{iid}_{q['id']}",
                    _timed(
                        lambda q=q, rel=rel, gb=gb, fix=fix: tr.recovery_question(
                            rec_sys, rel, q, fix, gb, N_REC
                        )
                    ),
                )
        ids = [f.name for f in rel.factors]
        out[iid] = {
            "reference": refs,
            "recovery": recs,
            "truth": tr.incident_truth(refs, ids),
        }
    return out


def stage_score(
    stage1: Dict[str, Any],
    truth: Dict[str, Any],
    diagnosis: Dict[str, Dict[str, Any]],
    sealed_path: Path,
    hash_path: Path,
) -> Dict[str, Any]:
    """Hash check, D1–D4 and the descriptive results."""
    sysm, sc = _mod("system"), _mod("score")
    if not stage1["gate"]["passed"]:
        return {"criteria": {"overall": "INCONCLUSIVE", "gate_passed": False}}
    want = hash_path.read_text("utf-8").split()[0].strip()
    got = sysm.sealed_sha256(sealed_path)
    sealed = json.loads(sealed_path.read_text("utf-8"))
    t = {iid: truth[iid]["truth"] for iid in sysm.INCIDENT_IDS}
    regressed = {
        iid: {q: r["regressed"] for q, r in truth[iid]["reference"].items()}
        for iid in sysm.INCIDENT_IDS
    }
    recovery = {iid: truth[iid]["recovery"] for iid in sysm.INCIDENT_IDS}
    return {
        "sealed_sha256": got,
        "sealed_sha256_committed": want,
        "criteria": sc.criteria(
            t,
            regressed,
            recovery,
            diagnosis,
            sealed,
            bool(stage1["gate"]["passed"]),
            got == want,
        ),
        "descriptive": sc.descriptive(t, stage1["incidents"], diagnosis, sealed),
    }


PACKAGES = (
    "glassbox-mech-interp",
    "torch",
    "transformers",
    "sentence-transformers",
    "bitsandbytes",
    "accelerate",
    "numpy",
)


def _software() -> Dict[str, Optional[str]]:
    found: Dict[str, Optional[str]] = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    try:
        found["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=HERE,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        found["git_commit"] = None
    return found


def _write_freeze(out: Path, name: str) -> None:
    for cmd in (
        ["uv", "pip", "freeze", "--python", sys.executable],
        [sys.executable, "-m", "pip", "freeze"],
    ):
        try:
            done = subprocess.run(
                cmd, capture_output=True, text=True, check=True, timeout=120
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
        (out / name).write_text(done.stdout, encoding="utf-8")
        return


def _environment(backend: Backend, device: str) -> Dict[str, Any]:
    if backend.kind == "toy":
        return {"device": "cpu", "backend": "toy (not a language model)"}
    cfg = compute.resolve(compute.ComputeConfig(device))  # pragma: no cover
    return compute.environment_record(cfg)  # pragma: no cover


def _dump(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run one stage of E4a."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=("main", "truth", "score"), required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sealed", type=Path, required=True)
    p.add_argument("--diagnosis", type=Path, default=HERE / "DIAGNOSIS.md")
    p.add_argument("--hash-file", type=Path, default=HERE / "SEALED_HASH.txt")
    p.add_argument("--incident", choices=("I1", "I2", "I3"), default=None)
    p.add_argument("--backend", choices=("toy", "hf"), default="hf")
    p.add_argument("--device", default=None)
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="first N test questions (smoke tests; never scored)",
    )
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    sysm = _mod("system")
    test = sysm.load_questions("test")[: args.limit]

    if args.stage == "score":
        stage1 = json.loads((args.out / "stage1.json").read_text("utf-8"))
        truth_path = args.out / "truth.json"
        truth = json.loads(truth_path.read_text("utf-8")) if truth_path.exists() else {}
        diag = _mod("score").parse_diagnosis(args.diagnosis.read_text("utf-8"))
        result = {
            "protocol": PROTOCOL,
            **stage_score(stage1, truth, diag, args.sealed, args.hash_file),
        }
        _dump(args.out / "results.json", result)
        sys.stdout.write(f"overall: {result['criteria']['overall']}\n")
        return 0

    device = args.device or ("cpu" if args.backend == "toy" else "cuda")
    releases = _load_sealed(args.sealed)
    fingerprint = {
        "protocol": PROTOCOL,
        "stage": args.stage,
        "n": [N_MAIN, N_REF, N_REC, N_GATE],
        "seeds": SEEDS,
        "backend": args.backend,
        "limit": args.limit,
        "generator": list(GENERATOR),
        "embedder": list(EMBEDDER),
        "sealed_sha256": sysm.sealed_sha256(args.sealed),
    }
    if args.stage == "truth":
        fingerprint["diagnosis"] = _mod("score").parse_diagnosis(
            args.diagnosis.read_text("utf-8")
        )
    cp = Checkpoint(args.out / f"checkpoint_{args.stage}", fingerprint)
    _write_freeze(args.out, f"pip_freeze_{args.stage}.txt")
    backend = Backend(args.backend, device)
    meta = {
        "protocol": PROTOCOL,
        "limit": args.limit,
        "environment": _environment(backend, device),
        "software": _software(),
        "embedder": backend.embedder.name,
        "generator": backend.generator.name,
    }
    if args.stage == "main":
        res = stage_main(cp, backend, releases, test)
        _dump(args.out / "stage1.json", {**meta, **res})
        sys.stdout.write(f"stage 1 done; gate passed: {res['gate']['passed']}\n")
        return 0
    stage1 = json.loads((args.out / "stage1.json").read_text("utf-8"))
    if not stage1["gate"]["passed"]:
        sys.stdout.write("the competence gate failed in stage 1; E4a is INCONCLUSIVE\n")
        return 0
    res = stage_truth(
        cp, backend, releases, test, stage1, fingerprint["diagnosis"], args.incident
    )
    path = args.out / "truth.json"
    merged = (
        json.loads(path.read_text("utf-8"))
        if path.exists()
        else {**meta, "incidents_meta": {}}
    )
    for iid, v in res.items():
        merged[iid] = v
        merged.setdefault("incidents_meta", {})[iid] = {**meta}
    _dump(path, merged)
    sys.stdout.write(f"stage 2 done for {sorted(res)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
