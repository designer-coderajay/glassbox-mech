"""The E4a RAG assistant (PROTOCOL.md §2–§4): the E1b pipeline with the §3 menu of
changes as configuration keys, and an opaque layer so the investigation only ever sees
the change ids ``c1``–``c4``.

Two configuration levels:

* a **menu configuration**: every key of :data:`MENU`, with :data:`BASE` as defaults.
  Its defaults reproduce E1b's baseline exactly (a test checks this);
* an **opaque configuration**: ``{"c1": 0 or 1, ..., "c4": 0 or 1}``. A
  :class:`Release` (one sealed incident) turns it into a menu configuration.

Nothing written by the runner or by the stage-1 evidence names a menu key or a sealed
value (PROTOCOL §4, §9); a test checks this with sentinel values.

Backends: ``ToyEmbedder`` / ``ToyGenerator`` (tests, no model) and ``STEmbedder`` /
``HFGenerator`` (loaded lazily on Colab). Sampling is in blocks of ``BLOCK`` with one
seed per (stage, menu configuration, question, block), as in E1b.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
import string
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from glassbox.v7.intervene import Factor
from glassbox.v7.investigate import Incident
from glassbox.v7.trace import Recorder, canonical_json, read_trace

HERE = Path(__file__).resolve().parent
BLOCK = 50
TOP_P = 1.0
_spec = importlib.util.spec_from_file_location("e4a_menu", HERE / "menu.py")
assert _spec is not None and _spec.loader is not None
_menu = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("e4a_menu", _menu)
_spec.loader.exec_module(_menu)
CHANGE_IDS, INCIDENT_IDS = _menu.CHANGE_IDS, _menu.INCIDENT_IDS
TEMPLATES, CHANGED_DOCS = _menu.TEMPLATES, _menu.CHANGED_DOCS
MenuItem, MENU = _menu.MenuItem, _menu.MENU
FAULT_CLASSES, BASE = _menu.FAULT_CLASSES, _menu.BASE
validate_sealed = _menu.validate_sealed
_PUNCT = re.compile("[" + re.escape(string.punctuation) + "]")


# --- sealed incidents -------------------------------------------------------------------


@dataclass(frozen=True)
class Release:
    """One sealed incident: change id → (menu key, candidate value)."""

    incident: str
    changes: Tuple[Tuple[str, str, Any], ...]

    @property
    def factors(self) -> Tuple[Factor, ...]:
        """Opaque factors ``c1``–``c4``: 0 = baseline, 1 = changed."""
        return tuple(Factor(cid, 0, 1) for cid, _, _ in self.changes)

    def resolve(self, opaque: Mapping[str, Any]) -> Dict[str, Any]:
        """The menu configuration for an opaque configuration."""
        cfg = dict(BASE)
        for cid, key, value in self.changes:
            if int(opaque.get(cid, 0)) == 1:
                cfg[key] = value
        return cfg


def load_releases(sealed: Mapping[str, Any]) -> Dict[str, Release]:
    """Releases ``I1``–``I3`` from a sealed mapping.

    Raises:
        ValueError: If the sealed mapping is not valid.
    """
    problems = validate_sealed(sealed)
    if problems:
        raise ValueError("invalid sealed file: " + "; ".join(problems))
    return {
        iid: Release(
            iid,
            tuple(
                (cid, c["key"], c["value"])
                for cid, c in sorted(sealed["incidents"][iid]["changes"].items())
            ),
        )
        for iid in INCIDENT_IDS
    }


def sealed_sha256(path: Path) -> str:
    """sha256 of the sealed file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- data ------------------------------------------------------------------------------


def load_corpus() -> List[Dict[str, str]]:
    """The 24 documents, each with ``v1`` (old) and ``v2`` (current) text."""
    data: List[Dict[str, str]] = json.loads((HERE / "corpus.json").read_text("utf-8"))
    return data


def load_questions(split: str) -> List[Dict[str, Any]]:
    """``dev`` (8) or ``test`` (24) questions, E1b's files unchanged."""
    if split not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    data: List[Dict[str, Any]] = json.loads(
        (HERE / f"questions_{split}.json").read_text("utf-8")
    )
    return data


# --- outcome ---------------------------------------------------------------------------


def tokens(text: str) -> List[str]:
    """Lowercase, punctuation → space, split on whitespace (E1 PROTOCOL §2)."""
    return _PUNCT.sub(" ", text.lower()).split()


def matches(output: str, accepted: Sequence[str]) -> bool:
    """True if any accepted answer appears in ``output`` as a contiguous token run."""
    out = tokens(output)
    for answer in accepted:
        want = tokens(answer)
        n = len(want)
        if n and any(out[i : i + n] == want for i in range(len(out) - n + 1)):
            return True
    return False


# --- backends --------------------------------------------------------------------------


def chunk(text: str, n_words: int) -> List[str]:
    """Consecutive, non-overlapping windows of ``n_words`` words."""
    words = text.split()
    return [" ".join(words[i : i + n_words]) for i in range(0, len(words), n_words)]


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class Generator(Protocol):
    name: str

    def generate_block(
        self,
        messages: List[Dict[str, str]],
        n: int,
        seed: int,
        temperature: float,
        max_new_tokens: int,
    ) -> List[str]: ...


class ToyEmbedder:
    """Hashed bag of words, L2-normalised (tests only; not a language model)."""

    name = "toy-hash-embedder"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 256))
        for row, text in enumerate(texts):
            for tok in tokens(text):
                h = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16)
                out[row, h % 256] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)


class ToyGenerator:
    """Answers with the context sentence that overlaps the question most, cut to
    ``max_new_tokens`` words; says it is unsure 15% of the time at temperature ≤ 0.7
    and 50% above it (tests only; not a language model)."""

    name = "toy"

    def generate_block(
        self,
        messages: List[Dict[str, str]],
        n: int,
        seed: int,
        temperature: float,
        max_new_tokens: int,
    ) -> List[str]:
        user = messages[-1]["content"]
        context, _, question = user.partition("\n\nQuestion: ")
        qtok = set(tokens(question))
        sentences = [s for s in re.split(r"(?<=\.)\s+", context) if s.strip()]
        best = max(sentences, key=lambda s: len(qtok & set(tokens(s))), default="")
        if len(best.split()) > max_new_tokens:
            best = " ".join(best.split()[:max_new_tokens])
        p_unsure = 0.15 if temperature <= 0.7 else 0.5
        rng = random.Random(seed)
        return [
            best if rng.random() < 1 - p_unsure else "I am not sure." for _ in range(n)
        ]


class SpyGenerator:
    """Wraps a generator and records every call's messages and settings (tests)."""

    def __init__(self, inner: Generator, calls: List[Any]) -> None:
        self.inner, self.calls, self.name = inner, calls, inner.name

    def generate_block(
        self,
        messages: List[Dict[str, str]],
        n: int,
        seed: int,
        temperature: float,
        max_new_tokens: int,
    ) -> List[str]:
        self.calls.append((messages, temperature, max_new_tokens))
        return self.inner.generate_block(messages, n, seed, temperature, max_new_tokens)


class STEmbedder:  # pragma: no cover - needs the model; exercised on Colab
    """sentence-transformers embedder at a pinned revision."""

    def __init__(self, model_id: str, revision: str, device: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = f"{model_id}@{revision[:12]}"
        self.model = SentenceTransformer(model_id, revision=revision, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self.model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float64)


class HFGenerator:  # pragma: no cover - needs the model; exercised on Colab
    """Chat model from transformers at a pinned revision; sampled generation."""

    def __init__(
        self, model_id: str, revision: str, device: str, precision: str
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = f"{model_id}@{revision[:12]} ({precision})"
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        kwargs: Dict[str, Any] = {"revision": revision}
        if precision == "4bit":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
            )
            kwargs["device_map"] = device
        else:
            kwargs["dtype"] = getattr(torch, precision)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if precision != "4bit":
            self.model.to(device)
        self.model.eval()
        self.device = device

    def generate_block(
        self,
        messages: List[Dict[str, str]],
        n: int,
        seed: int,
        temperature: float,
        max_new_tokens: int,
    ) -> List[str]:
        torch = self.torch
        ids = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)
        torch.manual_seed(seed)
        with torch.no_grad():
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=True,
                temperature=float(temperature),
                top_p=TOP_P,
                max_new_tokens=int(max_new_tokens),
                num_return_sequences=n,
                pad_token_id=self.tok.eos_token_id,
            )
        return [
            self.tok.decode(row[ids.shape[1] :], skip_special_tokens=True)
            for row in out
        ]


# --- the system ------------------------------------------------------------------------


def build_messages(
    template: str, contexts: Sequence[str], question: str, context_chars: Any
) -> List[Dict[str, str]]:
    """System instruction from the template; user turn with context and question.

    ``context_chars`` cuts the joined context to that many characters ("unlimited"
    keeps it whole).
    """
    context = "\n\n".join(contexts)
    if context_chars != "unlimited":
        context = context[: int(context_chars)]
    return [
        {"role": "system", "content": TEMPLATES[template]},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


class System:
    """The assistant for one stage (one master seed). Takes menu configurations."""

    def __init__(
        self,
        embedder: Embedder,
        generator: Generator,
        master: str,
        corpus: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        self.embedder, self.generator, self.master = embedder, generator, master
        self.corpus = corpus if corpus is not None else load_corpus()
        self._index: Dict[Any, Any] = {}
        self._blocks: Dict[Any, List[str]] = {}
        self._hits: Dict[Any, List[Dict[str, Any]]] = {}

    def _versions(self, cfg: Mapping[str, Any]) -> Tuple[str, ...]:
        if cfg["index"] == "stale":
            return tuple("v1" for _ in self.corpus)
        return tuple("v1" if d["id"] == cfg["doc_stale"] else "v2" for d in self.corpus)

    def _index_for(self, cfg: Mapping[str, Any]) -> Any:
        key = (self._versions(cfg), int(cfg["chunk_words"]))
        if key not in self._index:
            chunks = [
                {"doc": d["id"], "i": i, "text": t}
                for d, v in zip(self.corpus, key[0])
                for i, t in enumerate(chunk(d[v], key[1]))
            ]
            vecs = self.embedder.encode([c["text"] for c in chunks])
            self._index[key] = (chunks, vecs)
        return self._index[key]

    def retrieve(self, cfg: Mapping[str, Any], question: str) -> List[Dict[str, Any]]:
        """Top-k chunks by cosine similarity (ties keep corpus order), after the
        retrieval keys of the menu: index, doc_stale, chunk_words, top_k and
        skip_first_hit. Deterministic and cached."""
        cfg = {**BASE, **cfg}
        k = int(cfg["top_k"])
        skip = 1 if cfg["skip_first_hit"] == "on" else 0
        key = (self._versions(cfg), int(cfg["chunk_words"]), k, skip, question)
        if key not in self._hits:
            chunks, vecs = self._index_for(cfg)
            q = self.embedder.encode([question])[0]
            scores = vecs @ q
            order = sorted(range(len(chunks)), key=lambda j: (-float(scores[j]), j))
            self._hits[key] = [
                {**chunks[j], "score": float(scores[j])} for j in order[skip : skip + k]
            ]
        return [dict(h) for h in self._hits[key]]

    def messages(
        self, cfg: Mapping[str, Any], question: str
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
        """The messages sent to the generator and the hits they were built from."""
        cfg = {**BASE, **cfg}
        hits = self.retrieve(cfg, question)
        texts = [h["text"] for h in hits]
        if cfg["context_order"] == "reversed":
            texts = texts[::-1]
        msgs = build_messages(cfg["template"], texts, question, cfg["context_chars"])
        return msgs, hits

    def block_seed(self, cfg: Mapping[str, Any], qid: str, block: int) -> int:
        """Seed of one sampling block (as E1b)."""
        key = f"{self.master}|{canonical_json(dict(cfg))}|{qid}|{block}"
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") >> 1

    def answer(self, cfg: Mapping[str, Any], q: Mapping[str, Any], i: int) -> Any:
        """(label, output, hits, messages) for run ``i`` of menu config ``cfg``."""
        cfg = {**BASE, **cfg}
        msgs, hits = self.messages(cfg, q["question"])
        block = i // BLOCK
        key = (canonical_json(cfg), q["id"], block)
        if key not in self._blocks:
            self._blocks[key] = self.generator.generate_block(
                msgs,
                BLOCK,
                self.block_seed(cfg, q["id"], block),
                float(cfg["temperature"]),
                int(cfg["max_new_tokens"]),
            )
        output = self._blocks[key][i % BLOCK]
        label = "correct" if matches(output, q["accepted"]) else "wrong"
        return label, output, hits, msgs

    def clear(self) -> None:
        """Drop cached generations (memory) between questions."""
        self._blocks.clear()


def make_runner(system: System, release: Release, q: Dict[str, Any]) -> Any:
    """Runner for one question in the ``glassbox.v7.intervene`` signature.

    The trace records the question, the retrieved chunk ids, the messages and the
    answer, and nothing that names a menu key or a sealed value.
    """

    def run(config: Dict[str, Any], seed: int, out: Path, run_id: str) -> Path:
        i = int(run_id.lstrip("r"))
        label, output, hits, msgs = system.answer(release.resolve(config), q, i)
        rec = Recorder(out_dir=out, run_id=run_id)
        with rec:
            with rec.span("retrieval", "kb") as s:
                rec.add_content(
                    s,
                    {
                        "gen_ai.retrieval.query.text": q["question"],
                        "gen_ai.retrieval.documents": [
                            {
                                "id": f"{h['doc']}#{h['i']}",
                                "score": round(h["score"], 6),
                            }
                            for h in hits
                        ],
                    },
                )
            with rec.span(
                "chat",
                "assistant",
                attributes={"glassbox.answer.label": label},
                content={
                    "gen_ai.input.messages": msgs,
                    "gen_ai.output.messages": [
                        {"role": "assistant", "content": output}
                    ],
                },
            ):
                pass
        return Path(rec.path)

    return run


def outcome(path: Path) -> str:
    """Outcome of one traced run: ``correct`` or ``wrong``."""
    spans, _ = read_trace(path)
    chat = [s for s in spans if s["attributes"].get("gen_ai.operation.name") == "chat"]
    return str(chat[0]["attributes"]["glassbox.answer.label"])


def make_incident(
    system: System, release: Release, questions: Sequence[Dict[str, Any]]
) -> Incident:
    """One sealed incident over ``questions``; target outcome ``correct``.

    The description names the incident and the four opaque changes only.
    """
    by_id = {q["id"]: q for q in questions}
    return Incident(
        name=f"Help-desk assistant answers got worse after release {release.incident}",
        description=(
            f"Release {release.incident} shipped four changes, c1 to c4. Their "
            "content is not disclosed to the investigator. "
            f"Generator: {system.generator.name}. Embedder: {system.embedder.name}."
        ),
        factors=release.factors,
        cases=tuple(by_id),
        runner_for=lambda case: make_runner(system, release, by_id[case]),
        outcome=outcome,
        target="correct",
    )
