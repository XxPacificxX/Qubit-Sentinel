"""Opt-in advisory AI review of scanner metadata. Source and paths are omitted."""
from __future__ import annotations

import json
from pathlib import Path

from .policy import FINGERPRINT
from .risk import LEVELS
from .scanner import Finding

MODEL = "claude-opus-5-5"

SYSTEM = """You are a cryptography engineer helping a team prepare a codebase for post-quantum migration.
A static scanner supplied rule metadata only. Offer general migration guidance based on the detected family and stated usage. Treat validity and exact application behavior as unverified.
- the risk: critical (private keys in source, or keys already weak classically), high (key exchange or
  encryption protecting data that must stay secret: harvest-now-decrypt-later), medium (signatures,
  authentication), low or info (tests, already post-quantum, or not real usage),
- the concrete migration for this code: name the NIST algorithm (ML-KEM FIPS 203, ML-DSA FIPS 204,
  SLH-DSA FIPS 205), prefer hybrid modes for key exchange in protocols, and name a library for this
  language when you are confident one exists.
Keep rationale to one or two sentences. Return exactly one entry per finding id you were given."""

SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "is_real_usage": {"type": "boolean"},
                    "purpose": {"type": "string", "enum": ["key-exchange", "encryption", "signature", "authentication",
                                                           "certificate", "key-storage", "hashing", "other"]},
                    "risk": {"type": "string", "enum": LEVELS},
                    "rationale": {"type": "string"},
                    "migration": {"type": "string"},
                },
                "required": ["id", "is_real_usage", "purpose", "risk", "rationale", "migration"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["findings"],
    "additionalProperties": False,
}


def build_prompt(path: str, lines: list[str], fs: list[Finding]) -> str:
    """The historical path and lines arguments are ignored."""
    from .rules import RULES

    rules = {rule.id: rule for rule in RULES}
    listing = []
    for f in fs:
        rule = rules.get(f.rule_id)
        if rule is None or not FINGERPRINT.fullmatch(f.id):
            continue
        listing.append(f"- {f.id}: {rule.description}")
    return "Static rule metadata:\n" + "\n".join(listing)


def review_file(client, path: str, lines: list[str], fs: list[Finding]) -> dict[str, dict]:
    """One request per file. Returns finding id -> review."""
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(path, lines, fs)}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("provider declined review")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("provider response exceeded token limit")
    text = next(b.text for b in response.content if b.type == "text")
    valid = {f.id for f in fs}
    return {r["id"]: r for r in json.loads(text)["findings"] if r["id"] in valid}


def triage(findings: list[Finding], root: str | Path, client=None, log=print,
           *, allow_external: bool = False, timeout: float = 30.0) -> int:
    """Attach advisory reviews. A supplied client supports local testing."""
    if not 0 < timeout < float("inf"):
        raise ValueError("AI timeout must be finite and positive")
    if client is None:
        if not allow_external:
            raise ValueError("external AI review requires explicit opt-in")
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("install qailab[llm] for AI review") from exc
        client = anthropic.Anthropic(timeout=timeout, max_retries=0)
    reviewed = 0
    for offset in range(0, len(findings), 25):
        batch = findings[offset:offset + 25]
        try:
            reviews = review_file(client, "", [], batch)
        except Exception as exc:
            # Provider error messages may include request details.
            log(f"  [llm] review skipped ({type(exc).__name__})")
            continue
        for f in batch:
            if f.id in reviews:
                f.llm = {k: v for k, v in reviews[f.id].items() if k != "id"}
                reviewed += 1
    return reviewed
