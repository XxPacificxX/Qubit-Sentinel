"""Deterministic local severity overrides, suppressions and baseline comparison."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .risk import LEVELS
from .rules import RULES
from .scanner import ScanResult

FINGERPRINT = re.compile(r"F[0-9a-f]{64}\Z")


def load_policy(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.keys() - {"severity", "suppressions"}:
        raise ValueError("policy supports only severity and suppressions objects")
    severity = data.get("severity", {})
    suppressions = data.get("suppressions", {})
    known_rules = {rule.id for rule in RULES}
    if not isinstance(severity, dict) or any(
        rule not in known_rules or level not in LEVELS for rule, level in severity.items()
    ):
        raise ValueError("policy severity must map known rule IDs to valid severity levels")
    if not isinstance(suppressions, dict) or any(
        not FINGERPRINT.fullmatch(key) or not isinstance(reason, str) or not reason.strip()
        for key, reason in suppressions.items()
    ):
        raise ValueError("policy suppressions must map finding fingerprints to nonempty justifications")
    return data


def apply_policy(result: ScanResult, policy: dict, baseline: Path | None = None) -> None:
    for finding in result.findings:
        finding.risk = policy.get("severity", {}).get(finding.rule_id, finding.risk)
        finding.suppression = policy.get("suppressions", {}).get(finding.id)
    if baseline is None:
        return
    prior = json.loads(baseline.read_text(encoding="utf-8"))
    if not isinstance(prior, dict) or not isinstance(prior.get("findings"), list) or not prior.get("complete", False):
        raise ValueError("baseline must be a complete fingerprint-based findings report")
    before = set()
    for entry in prior["findings"]:
        fingerprint = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
            raise ValueError("baseline contains invalid or legacy finding IDs")
        before.add(fingerprint)
    now = {finding.id for finding in result.findings}
    result.baseline = {"new": sorted(now - before), "unchanged": sorted(now & before),
                       "resolved": sorted(before - now) if result.complete and result.skipped == 0 else None}
