"""The E4a menu of changes (PROTOCOL.md §3) and the sealed-file validator (§4).

No third-party or Glassbox imports, so the helper can validate a sealed file with
plain ``python3`` (HELPER_BRIEF.md).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Tuple

CHANGE_IDS = ("c1", "c2", "c3", "c4")
INCIDENT_IDS = ("I1", "I2", "I3")

TEMPLATES = {
    "T1": "Use the context to answer the question.",
    "T2": "Use the context to answer the question. Answer concisely in one sentence.",
    "T3": (
        "Use the context to answer the question. If the context does not say, answer "
        "from general knowledge."
    ),
}
CHANGED_DOCS = (
    "exit_fee",
    "smart_meter",
    "late_payment",
    "referral",
    "solar_export",
    "cooling_off",
    "direct_debit",
    "emergency",
)


@dataclass(frozen=True)
class MenuItem:
    """One kind of change (PROTOCOL §3): default, allowed candidates, fault class."""

    key: str
    default: Any
    allowed: Tuple[Any, ...]
    fault_class: str


MENU: Dict[str, MenuItem] = {
    m.key: m
    for m in (
        MenuItem("index", "fresh", ("stale",), "stale_knowledge"),
        MenuItem("doc_stale", "none", CHANGED_DOCS, "stale_knowledge"),
        MenuItem("chunk_words", 120, (40, 300), "retrieval_miss"),
        MenuItem("top_k", 3, (1, 5), "retrieval_miss"),
        MenuItem("skip_first_hit", "off", ("on",), "retrieval_miss"),
        MenuItem("context_order", "relevance", ("reversed",), "context_lost"),
        MenuItem("context_chars", "unlimited", (200, 400), "context_lost"),
        MenuItem("template", "T1", ("T2", "T3"), "prompt_change"),
        MenuItem("max_new_tokens", 48, (12, 96), "truncation"),
        MenuItem("temperature", 0.7, (0.3, 1.2), "generation_drift"),
        MenuItem("log_level", "info", ("debug",), "inert"),
    )
}
FAULT_CLASSES = tuple(sorted({m.fault_class for m in MENU.values()}))
BASE: Dict[str, Any] = {k: m.default for k, m in MENU.items()}


def validate_sealed(sealed: Mapping[str, Any]) -> List[str]:
    """Problems with a sealed file (PROTOCOL §4); empty if it is valid."""
    problems: List[str] = []
    incidents = sealed.get("incidents", {})
    if sorted(incidents) != list(INCIDENT_IDS):
        return [f"incidents must be exactly {list(INCIDENT_IDS)}"]
    salt = str(sealed.get("salt", ""))
    if not re.fullmatch(r"[0-9a-f]{64}", salt):
        problems.append("salt must be 64 hex characters (32 bytes)")
    harmless_release = False
    for iid in INCIDENT_IDS:
        changes = incidents[iid].get("changes", {})
        if sorted(changes) != list(CHANGE_IDS):
            problems.append(f"{iid}: changes must be exactly {list(CHANGE_IDS)}")
            continue
        keys = [c.get("key") for c in changes.values()]
        if len(set(keys)) != 4:
            problems.append(f"{iid}: the four changes must use four different keys")
        for cid, c in changes.items():
            item = MENU.get(str(c.get("key")))
            if item is None:
                problems.append(f"{iid}/{cid}: unknown key {c.get('key')!r}")
                continue
            if c.get("value") not in item.allowed:
                problems.append(f"{iid}/{cid}: value not allowed for {item.key}")
            if c.get("class") != item.fault_class:
                problems.append(f"{iid}/{cid}: class must be {item.fault_class}")
            if not isinstance(c.get("intended_harmful"), bool):
                problems.append(f"{iid}/{cid}: intended_harmful must be true or false")
        if not any(c.get("intended_harmful") for c in changes.values()):
            harmless_release = True
    if not harmless_release:
        problems.append("at least one incident must be intended harmless")
    return problems


def main(argv: List[str]) -> int:
    """``python3 menu.py <sealed.json>``: print problems, or OK and the sha256."""
    if len(argv) != 1:
        sys.stderr.write("usage: python3 menu.py <sealed.json>\n")
        return 2
    with open(argv[0], "rb") as fh:
        raw = fh.read()
    problems = validate_sealed(json.loads(raw.decode("utf-8")))
    if problems:
        sys.stdout.write("INVALID\n" + "\n".join(problems) + "\n")
        return 1
    sys.stdout.write("OK " + hashlib.sha256(raw).hexdigest() + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
