"""Local inventory, migration and code-scanning reports."""
from __future__ import annotations

import csv
import html
import io
import json
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from ..files import atomic_text
from .risk import LEVELS
from .scanner import ScanResult

PRIMITIVE = {"key-exchange": "key-agree", "encryption": "pke", "signature": "signature",
             "hash": "hash", "symmetric": "block-cipher"}


def to_cyclonedx(result: ScanResult) -> dict:
    groups: dict[tuple, list] = defaultdict(list)
    for f in result.findings:
        if f.usage not in {"dependency", "key-material", "certificate", "ssh-key", "protocol"}:
            groups[(f.family, f.usage, f.key_size, f.curve)].append(f)
    components = []
    for (family, usage, key_size, curve), findings in sorted(groups.items(), key=lambda item: str(item[0])):
        name = family + (f"-{key_size}" if key_size else "") + (f" ({curve})" if curve else "")
        algorithm = {"primitive": PRIMITIVE.get(usage, "other")}
        if curve:
            algorithm["curve"] = curve
        if key_size:
            algorithm["parameterSetIdentifier"] = str(key_size)
        components.append({
            "type": "cryptographic-asset", "bom-ref": findings[0].id, "name": name,
            "cryptoProperties": {"assetType": "algorithm", "algorithmProperties": algorithm},
            "evidence": {"occurrences": [{"location": f.file, "line": f.line} for f in findings]},
            "properties": [
                {"name": "qailab:usage", "value": usage},
                {"name": "qailab:max-risk", "value": max((f.risk for f in findings), key=LEVELS.index)},
            ],
        })
    return {
        "bomFormat": "CycloneDX", "specVersion": "1.6", "serialNumber": f"urn:uuid:{uuid.uuid4()}", "version": 1,
        "metadata": {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "tools": {"components": [{"type": "application", "name": "qailab-pqc-scan"}]}},
        "components": components,
    }


def to_sarif(result: ScanResult) -> dict:
    rules = {}
    entries = []
    for f in result.findings:
        if f.suppression:
            continue
        rules[f.rule_id] = {"id": f.rule_id, "shortDescription": {"text": f.description}}
        level = ("note", "note", "warning", "error", "error")[LEVELS.index(f.risk)]
        entries.append({
            "ruleId": f.rule_id, "level": level,
            "message": {"text": f"{f.description}. {f.recommendation}"},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": quote(f.file)},
                                                "region": {"startLine": f.line}}}],
            "partialFingerprints": {"qailabFinding/v1": f.id},
            "properties": {"category": f.category},
        })
    return {"version": "2.1.0", "runs": [{
        "tool": {"driver": {"name": "Qubit Sentinel", "rules": list(rules.values())}},
        "invocations": [{"executionSuccessful": result.complete}],
        "results": entries,
    }]}


def migration_summary(result: ScanResult) -> dict:
    active = [f for f in result.findings if not (f.suppression or f.in_comment or f.in_test)]
    migration = sum(f.quantum_vulnerable for f in active)
    positive = sum(f.family in {"ML-KEM", "ML-DSA", "SLH-DSA", "PQC"} for f in active)
    total = positive + migration
    return {"score": round(100 * positive / total, 1) if total and result.complete else None,
            "pqc_indicators": positive, "quantum_migration_indicators": migration,
            "suppressed": sum(bool(f.suppression) for f in result.findings)}


def _markdown(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in " /._-:" else f"&#{ord(ch)};" for ch in value)


def to_markdown(result: ScanResult, llm_used: bool) -> str:
    summary = migration_summary(result)
    active = Counter(f.risk for f in result.findings if not f.suppression)
    lines = ["# Post-quantum readiness", "",
             f"Read {result.files_scanned} files with {result.skipped} skipped candidates.",
             f"Detected {summary['quantum_migration_indicators']} quantum-vulnerable indicators "
             f"and {summary['pqc_indicators']} PQC indicators in active source.",
             f"Qailab indicator score: {summary['score']} (PQC share of those indicators, project-specific).",
             "", "AI advisories are available in the local findings JSON." if llm_used else "Offline static analysis.",
             "", "| Severity | Active findings |", "|---|---|"]
    if not result.complete:
        lines[3:3] = ["**Partial scan.** A scan limit was reached."]
    lines.extend(f"| {level} | {active[level]} |" for level in reversed(LEVELS))
    if result.baseline:
        lines += ["", "## Baseline comparison", ""]
        for name, values in result.baseline.items():
            lines.append(f"- {name}: {len(values) if values is not None else 'unverified'}")
    lines += ["", "## Findings", "", "| Severity | Category | Location | Algorithm | Guidance |",
              "|---|---|---|---|---|"]
    for f in sorted(result.findings, key=lambda f: (-LEVELS.index(f.risk), f.file, f.line)):
        severity = f"{f.risk} (suppressed: {f.suppression})" if f.suppression else f.risk
        location = f"{f.file}:{f.line}"
        lines.append("| " + " | ".join(_markdown(x) for x in
                     (severity, f.category, location, f.family, f.recommendation)) + " |")
    return "\n".join(lines) + "\n"


def to_csv(result: ScanResult) -> str:
    fields = ("id", "rule_id", "file", "line", "family", "risk", "category", "suppression")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for f in result.findings:
        row = {field: getattr(f, field) for field in fields}
        for field, value in row.items():
            if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@"))
                                           or value.startswith(("\t", "\r", "\n"))):
                row[field] = "'" + value
        writer.writerow(row)
    return stream.getvalue()


def to_html(result: ScanResult) -> str:
    rows = []
    for f in result.findings:
        cells = (f.risk, f.category, f"{f.file}:{f.line}", f.family, f.suppression or f.recommendation)
        rows.append("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in cells) + "</tr>")
    state = "Completed" if result.complete else "Partial"
    return ("<!doctype html><html lang='en'><meta charset='utf-8'><title>Qubit Sentinel</title>"
            f"<h1>Cryptographic inventory</h1><p>{state} scan, {result.files_scanned} files read, "
            f"{result.skipped} skipped candidates.</p><table><thead><tr><th>Severity</th><th>Category</th>"
            "<th>Location</th><th>Family</th><th>Guidance</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></html>\n")


def write_reports(result: ScanResult, out_dir: str | Path, llm_used: bool = False) -> dict[str, Path]:
    out = Path(out_dir)
    paths = {key: out / filename for key, filename in (
        ("cbom", "cbom.cdx.json"), ("findings", "findings.json"), ("report", "report.md"),
        ("sarif", "scan.sarif"), ("csv", "findings.csv"), ("html", "report.html"))}
    findings = {"root": Path(result.root).name, "files_scanned": result.files_scanned,
                "complete": result.complete, "skipped": result.skipped, "baseline": result.baseline,
                "migration": migration_summary(result), "findings": [f.to_dict() for f in result.findings]}
    for key, data in (("cbom", to_cyclonedx(result)), ("findings", findings), ("sarif", to_sarif(result))):
        atomic_text(paths[key], json.dumps(data, indent=2, allow_nan=False) + "\n")
    atomic_text(paths["report"], to_markdown(result, llm_used))
    atomic_text(paths["csv"], to_csv(result))
    atomic_text(paths["html"], to_html(result))
    return paths
