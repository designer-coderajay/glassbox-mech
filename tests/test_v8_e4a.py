"""V8 phase E4a (experiments/v8/e4a_agent_blind): the menu of changes, the opaque
layer, sealing, the no-leak guarantee of stage 1, ground truth, scoring D1–D4 and a
toy dry run of all three stages. Toy embedder and generator only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments" / "v8" / "e4a_agent_blind"
E1B = ROOT / "experiments" / "v8" / "e1b_directed_rag"


def _load(prefix, folder, name):
    key = f"{prefix}_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sysm():
    return _load("e4a", EXP, "system")


@pytest.fixture(scope="module")
def toy(sysm):
    return sysm.System(sysm.ToyEmbedder(), sysm.ToyGenerator(), master="test")


def _change(key, value, cls, harm):
    return {"key": key, "value": value, "class": cls, "intended_harmful": harm}


def make_sealed():
    """A valid sealed mapping: I1 stale index, I2 retrieval bug + truncation, I3 harmless."""
    return {
        "version": 1,
        "salt": "ab" * 32,
        "incidents": {
            "I1": {
                "changes": {
                    "c1": _change("log_level", "debug", "inert", False),
                    "c2": _change("index", "stale", "stale_knowledge", True),
                    "c3": _change("temperature", 0.3, "generation_drift", False),
                    "c4": _change("template", "T2", "prompt_change", False),
                }
            },
            "I2": {
                "changes": {
                    "c1": _change("skip_first_hit", "on", "retrieval_miss", True),
                    "c2": _change("context_order", "reversed", "context_lost", False),
                    "c3": _change("max_new_tokens", 12, "truncation", True),
                    "c4": _change("top_k", 5, "retrieval_miss", False),
                }
            },
            "I3": {
                "changes": {
                    "c1": _change("log_level", "debug", "inert", False),
                    "c2": _change("temperature", 0.3, "generation_drift", False),
                    "c3": _change("max_new_tokens", 96, "truncation", False),
                    "c4": _change("top_k", 5, "retrieval_miss", False),
                }
            },
        },
    }


# --- data and defaults (PROTOCOL §2) ----------------------------------------------------


def test_data_files_are_e1b_unchanged():
    for name in ("corpus.json", "questions_dev.json", "questions_test.json"):
        assert (EXP / name).read_bytes() == (E1B / name).read_bytes()
    digest = hashlib.sha256((EXP / "questions_test.json").read_bytes()).hexdigest()
    assert digest.startswith("a55b085c") and digest.endswith("a670fe")


def test_defaults_reproduce_e1b_messages_and_retrieval(sysm, toy):
    e1b = _load("e1b", E1B, "system")
    old = e1b.System(e1b.ToyEmbedder(), e1b.ToyGenerator(), master="test")
    for q in sysm.load_questions("dev") + sysm.load_questions("test"):
        hits_old = old.retrieve(e1b.BASE, q["question"])
        msgs_new, hits_new = toy.messages(sysm.BASE, q["question"])
        assert hits_new == hits_old
        assert msgs_new == e1b.build_messages(
            "T1", [h["text"] for h in hits_old], q["question"]
        )
    assert sysm.BASE["top_k"] == e1b.TOP_K
    assert sysm.BASE["temperature"] == e1b.TEMPERATURE
    assert sysm.BASE["max_new_tokens"] == e1b.MAX_NEW_TOKENS


def test_toy_generator_matches_e1b_at_defaults(sysm):
    e1b = _load("e1b", E1B, "system")
    msgs = [
        {"role": "system", "content": "x"},
        {
            "role": "user",
            "content": "Context:\nThe fee is 45 euro.\n\nQuestion: What is the fee?",
        },
    ]
    assert sysm.ToyGenerator().generate_block(
        msgs, 20, 7, 0.7, 48
    ) == e1b.ToyGenerator().generate_block(msgs, 20, 7)


# --- the menu (PROTOCOL §3) --------------------------------------------------------------


def test_menu_matches_protocol(sysm):
    assert set(sysm.MENU) == {
        "index",
        "doc_stale",
        "chunk_words",
        "top_k",
        "skip_first_hit",
        "context_order",
        "context_chars",
        "template",
        "max_new_tokens",
        "temperature",
        "log_level",
    }
    assert sysm.MENU["doc_stale"].allowed == sysm.CHANGED_DOCS
    changed = [d["id"] for d in sysm.load_corpus() if d["v1"] != d["v2"]]
    assert sorted(changed) == sorted(sysm.CHANGED_DOCS)
    assert "general knowledge" in sysm.TEMPLATES["T3"]


def _q(sysm, doc):
    for q in sysm.load_questions("test"):
        if doc in json.dumps(q) or True:
            return q


def test_retrieval_items_change_retrieval(sysm, toy):
    q = sysm.load_questions("test")[0]
    base = toy.retrieve(sysm.BASE, q["question"])
    assert len(toy.retrieve({"top_k": 1}, q["question"])) == 1
    assert len(toy.retrieve({"top_k": 5}, q["question"])) == 5
    skipped = toy.retrieve({"skip_first_hit": "on"}, q["question"])
    assert skipped[0] == base[1] and len(skipped) == 3
    stale = toy.retrieve({"index": "stale"}, q["question"])
    corpus = {d["id"]: d for d in sysm.load_corpus()}
    assert all(h["text"] in corpus[h["doc"]]["v1"] for h in stale)
    short = toy.retrieve({"chunk_words": 40}, q["question"])
    assert all(len(h["text"].split()) <= 40 for h in short)


def test_doc_stale_reverts_only_that_document(sysm, toy):
    doc = sysm.CHANGED_DOCS[0]
    idx_chunks, _ = toy._index_for({**sysm.BASE, "doc_stale": doc})
    corpus = {d["id"]: d for d in sysm.load_corpus()}
    for c in idx_chunks:
        version = "v1" if c["doc"] == doc else "v2"
        assert c["text"] in corpus[c["doc"]][version]


def test_prompt_items_change_messages(sysm, toy):
    q = sysm.load_questions("test")[0]
    base_msgs, hits = toy.messages(sysm.BASE, q["question"])
    rev, _ = toy.messages({"context_order": "reversed"}, q["question"])
    assert rev[1]["content"].startswith("Context:\n" + hits[-1]["text"][:30])
    cut, _ = toy.messages({"context_chars": 200}, q["question"])
    context = cut[1]["content"].split("\n\nQuestion: ")[0][len("Context:\n") :]
    assert len(context) == 200
    for t in ("T2", "T3"):
        m, _ = toy.messages({"template": t}, q["question"])
        assert m[0]["content"] == sysm.TEMPLATES[t]


def test_generation_items_reach_the_generator(sysm):
    calls = []
    s = sysm.System(
        sysm.ToyEmbedder(), sysm.SpyGenerator(sysm.ToyGenerator(), calls), "t"
    )
    q = sysm.load_questions("test")[0]
    s.answer(sysm.BASE, q, 0)
    s.answer({**sysm.BASE, "temperature": 1.2, "max_new_tokens": 12}, q, 0)
    assert calls[0][1:] == (0.7, 48) and calls[1][1:] == (1.2, 12)


def test_log_level_is_inert_except_for_the_seed(sysm, toy):
    q = sysm.load_questions("test")[0]
    a, _ = toy.messages(sysm.BASE, q["question"])
    b, _ = toy.messages({"log_level": "debug"}, q["question"])
    assert a == b


# --- sealing (PROTOCOL §4) ---------------------------------------------------------------


def test_valid_sealed_loads_and_resolves(sysm):
    rel = sysm.load_releases(make_sealed())
    assert [f.name for f in rel["I1"].factors] == ["c1", "c2", "c3", "c4"]
    cfg = rel["I1"].resolve({"c1": 0, "c2": 1, "c3": 0, "c4": 0})
    assert cfg == {**sysm.BASE, "index": "stale"}


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (
            lambda s: s["incidents"]["I1"]["changes"]["c1"].update(key="index"),
            "different keys",
        ),
        (
            lambda s: s["incidents"]["I2"]["changes"]["c4"].update(value=7),
            "value not allowed",
        ),
        (
            lambda s: s["incidents"]["I2"]["changes"]["c4"].update({"class": "inert"}),
            "class must",
        ),
        (
            lambda s: s["incidents"]["I3"]["changes"]["c2"].update(
                intended_harmful=True
            ),
            "intended harmless",
        ),
        (lambda s: s.update(salt="xyz"), "salt"),
        (lambda s: s["incidents"].pop("I3"), "exactly"),
    ],
)
def test_invalid_sealed_is_rejected(sysm, mutate, needle):
    s = make_sealed()
    mutate(s)
    problems = sysm.validate_sealed(s)
    assert any(needle in p for p in problems), problems
    with pytest.raises(ValueError):
        sysm.load_releases(s)


# --- truth (PROTOCOL §7) -----------------------------------------------------------------


def test_contrast_kinds_and_incident_truth():
    tr = _load("e4a", EXP, "truth")
    assert tr.contrast_kind(-0.5, -0.2) == "neg"
    assert tr.contrast_kind(-0.15, 0.15) == "flat"
    assert tr.contrast_kind(-0.3, 0.1) == "unclear"

    def row(kinds):
        return {
            "changes": {c: {"alone": k, "in_release": "flat"} for c, k in kinds.items()}
        }

    per_q = {
        f"q{i}": row(
            {
                "c1": "neg" if i < 3 else "flat",
                "c2": "flat",
                "c3": "neg" if i == 0 else "flat",
            }
        )
        for i in range(5)
    }
    assert tr.incident_truth(per_q, ["c1", "c2", "c3"]) == {
        "c1": "harmful",
        "c2": "benign",
        "c3": "weak",
    }


# --- scoring (PROTOCOL §8) ---------------------------------------------------------------


def _diag(h1, h2, h3, cls=None):
    cls = cls or {}
    return {
        iid: {
            "harmful": h,
            "classes": {c: cls.get((iid, c), "x") for c in h},
            "fix": h,
            "confidence": 3,
        }
        for iid, h in (("I1", h1), ("I2", h2), ("I3", h3))
    }


def _truth():
    return {
        "I1": {"c1": "benign", "c2": "harmful", "c3": "benign", "c4": "benign"},
        "I2": {"c1": "harmful", "c2": "weak", "c3": "harmful", "c4": "benign"},
        "I3": {"c1": "benign", "c2": "benign", "c3": "benign", "c4": "benign"},
    }


def _regressed_and_recovery(verified_per_q):
    regressed, recovery = {}, {}
    for iid in ("I1", "I2", "I3"):
        regressed[iid] = {f"q{i}": iid != "I3" for i in range(4)}
        recovery[iid] = {
            f"q{i}": {"arms": {"diag_fix": {"verified": verified_per_q}}}
            for i in range(4)
            if iid != "I3"
        }
    return regressed, recovery


def test_scoring_pass_case():
    sc = _load("e4a", EXP, "score")
    sealed = make_sealed()
    cls = {
        ("I1", "c2"): "stale_knowledge",
        ("I2", "c1"): "retrieval_miss",
        ("I2", "c3"): "truncation",
    }
    reg, rec = _regressed_and_recovery(True)
    out = sc.criteria(
        _truth(),
        reg,
        rec,
        _diag(["c2"], ["c1", "c2", "c3"], [], cls),
        sealed,
        True,
        True,
    )
    assert out["D1"]["exact_incidents"] == 3  # weak c2 in I2 is ignored
    assert out["D2"]["benign_blamed"] == 0
    assert out["D3"]["hits"] == 3 and out["D3"]["pass"]
    assert out["D4"]["hits"] == 8 and out["overall"] == "PASS"


def test_scoring_fail_and_inconclusive_cases():
    sc = _load("e4a", EXP, "score")
    sealed = make_sealed()
    reg, rec = _regressed_and_recovery(True)
    bad = sc.criteria(
        _truth(), reg, rec, _diag(["c1", "c3"], ["c4"], ["c2"]), sealed, True, True
    )
    assert not bad["D1"]["pass"] and not bad["D2"]["pass"] and bad["overall"] == "FAIL"
    assert (
        sc.criteria(
            _truth(), reg, rec, _diag(["c2"], ["c1", "c3"], []), sealed, True, False
        )["overall"]
        == "INCONCLUSIVE"
    )
    assert (
        sc.criteria(
            _truth(), reg, rec, _diag(["c2"], ["c1", "c3"], []), sealed, False, True
        )["overall"]
        == "INCONCLUSIVE"
    )
    reg2, rec2 = _regressed_and_recovery(False)
    out = sc.criteria(
        _truth(), reg2, rec2, _diag(["c2"], ["c1", "c3"], []), sealed, True, True
    )
    assert out["D4"]["hits"] == 0 and out["overall"] == "FAIL"


def test_parse_diagnosis():
    sc = _load("e4a", EXP, "score")
    body = json.dumps(_diag(["c2"], [], []))
    assert sc.parse_diagnosis(f"# Diagnosis\n\n```json\n{body}\n```\n")["I1"][
        "harmful"
    ] == ["c2"]
    with pytest.raises(ValueError):
        sc.parse_diagnosis("no block")
    broken = _diag(["c2"], [], [])
    broken["I1"]["classes"] = {}
    with pytest.raises(ValueError):
        sc.parse_diagnosis(f"```json\n{json.dumps(broken)}\n```")


# --- the three stages on the toy, and the no-leak guarantee (PROTOCOL §9) ----------------


def _small(run, monkeypatch):
    for k, v in (
        ("N_MAIN", 6),
        ("N_REF", 20),
        ("N_REC", 10),
        ("N_GATE", 2),
        ("GATE_MIN", 0.0),
    ):
        monkeypatch.setattr(run, k, v)


def test_toy_dry_run_all_stages_and_no_leak(tmp_path, sysm, monkeypatch):
    run = _load("e4a", EXP, "run")
    _small(run, monkeypatch)
    sealed = make_sealed()
    sealed_path = tmp_path / "sealed.json"
    sealed_path.write_text(json.dumps(sealed, indent=1))
    (tmp_path / "SEALED_HASH.txt").write_text(sysm.sealed_sha256(sealed_path) + "\n")
    out = tmp_path / "out"
    common = [
        "--sealed",
        str(sealed_path),
        "--out",
        str(out),
        "--backend",
        "toy",
        "--limit",
        "2",
    ]
    assert run.main(["--stage", "main", *common]) == 0
    text = (out / "stage1.json").read_text()
    for key, item in sysm.MENU.items():
        assert f'"{key}"' not in text, key
        assert item.fault_class not in text, item.fault_class
    for leak in (
        sealed["salt"],
        "intended_harmful",
        "sealed",
        "T2",
        "T3",
        "skip_first",
        "stale",
    ):
        assert leak not in text, leak
    stage1 = json.loads(text)
    assert stage1["gate"]["passed"]
    row = stage1["incidents"]["I1"][sysm.load_questions("test")[0]["id"]]
    assert set(row["evidence"]) >= {"baseline", "candidate", "only_c1", "all_but_c4"}
    diag = tmp_path / "DIAGNOSIS.md"
    diag.write_text(
        "```json\n" + json.dumps(_diag(["c2"], ["c1", "c3"], [])) + "\n```\n"
    )
    for iid in ("I1", "I2", "I3"):
        assert (
            run.main(
                [
                    "--stage",
                    "truth",
                    "--incident",
                    iid,
                    "--diagnosis",
                    str(diag),
                    *common,
                ]
            )
            == 0
        )
    truth = json.loads((out / "truth.json").read_text())
    assert set(truth["I1"]["truth"]) == {"c1", "c2", "c3", "c4"}
    assert (
        run.main(
            [
                "--stage",
                "score",
                "--diagnosis",
                str(diag),
                "--hash-file",
                str(tmp_path / "SEALED_HASH.txt"),
                *common,
            ]
        )
        == 0
    )
    res = json.loads((out / "results.json").read_text())
    assert res["criteria"]["hash_ok"] is True
    assert res["criteria"]["overall"] in ("PASS", "FAIL", "INCONCLUSIVE")
    # resume: rerunning stage 1 with the same --out reuses the checkpoint
    assert run.main(["--stage", "main", *common]) == 0


def test_hash_mismatch_is_inconclusive(tmp_path, sysm, monkeypatch):
    run = _load("e4a", EXP, "run")
    _small(run, monkeypatch)
    sealed_path = tmp_path / "sealed.json"
    sealed_path.write_text(json.dumps(make_sealed()))
    (tmp_path / "SEALED_HASH.txt").write_text("0" * 64 + "\n")
    out = tmp_path / "out"
    common = [
        "--sealed",
        str(sealed_path),
        "--out",
        str(out),
        "--backend",
        "toy",
        "--limit",
        "1",
    ]
    run.main(["--stage", "main", *common])
    diag = tmp_path / "DIAGNOSIS.md"
    diag.write_text("```json\n" + json.dumps(_diag([], [], [])) + "\n```\n")
    run.main(["--stage", "truth", "--diagnosis", str(diag), *common])
    run.main(
        [
            "--stage",
            "score",
            "--diagnosis",
            str(diag),
            "--hash-file",
            str(tmp_path / "SEALED_HASH.txt"),
            *common,
        ]
    )
    res = json.loads((out / "results.json").read_text())
    assert (
        res["criteria"]["hash_ok"] is False
        and res["criteria"]["overall"] == "INCONCLUSIVE"
    )


def test_failed_gate_stops_stage_2_and_scores_inconclusive(tmp_path, sysm, monkeypatch):
    run = _load("e4a", EXP, "run")
    _small(run, monkeypatch)
    monkeypatch.setattr(run, "GATE_MIN", 1.01)
    sealed_path = tmp_path / "sealed.json"
    sealed_path.write_text(json.dumps(make_sealed()))
    (tmp_path / "SEALED_HASH.txt").write_text(sysm.sealed_sha256(sealed_path) + "\n")
    out = tmp_path / "out"
    common = [
        "--sealed",
        str(sealed_path),
        "--out",
        str(out),
        "--backend",
        "toy",
        "--limit",
        "1",
    ]
    diag = tmp_path / "DIAGNOSIS.md"
    diag.write_text("```json\n" + json.dumps(_diag([], [], [])) + "\n```\n")
    run.main(["--stage", "main", *common])
    run.main(["--stage", "truth", "--diagnosis", str(diag), *common])
    assert not (out / "truth.json").exists()
    run.main(
        [
            "--stage",
            "score",
            "--diagnosis",
            str(diag),
            "--hash-file",
            str(tmp_path / "SEALED_HASH.txt"),
            *common,
        ]
    )
    assert (
        json.loads((out / "results.json").read_text())["criteria"]["overall"]
        == "INCONCLUSIVE"
    )


def test_menu_cli_validates_without_glassbox(tmp_path):
    import subprocess

    good = tmp_path / "s.json"
    good.write_text(json.dumps(make_sealed()))
    out = subprocess.run(
        [sys.executable, "-I", str(EXP / "menu.py"), str(good)],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0 and out.stdout.startswith("OK ")
    assert out.stdout.split()[1] == hashlib.sha256(good.read_bytes()).hexdigest()
    bad = make_sealed()
    bad["salt"] = "no"
    good.write_text(json.dumps(bad))
    out = subprocess.run(
        [sys.executable, "-I", str(EXP / "menu.py"), str(good)],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 1 and "INVALID" in out.stdout
