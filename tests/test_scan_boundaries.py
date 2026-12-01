import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from qailab.cli import main
from qailab.files import read_local
from qailab.pqc import scan, write_reports
from qailab.pqc.llm import build_prompt, triage
from qailab.pqc.policy import apply_policy, load_policy
from qailab.pqc.report import to_csv, to_html, to_sarif

RSA = "rsa.generate_private_key(public_exponent=65537, key_size=1024)\n"


def link(path: Path, target: Path, *, directory: bool = False) -> None:
    try:
        path.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symbolic link creation unavailable: {exc}")


def test_scan_rejects_paths_through_links(tmp_path):
    root = tmp_path / "scan"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "data.py").write_text(RSA)
    link(root / "external.py", outside / "data.py")
    link(root / "external-dir", outside, directory=True)
    assert scan(root).findings == []
    assert read_local(root, Path("external-dir/data.py"), 1024) is None
    with pytest.raises(ValueError, match="without links"):
        scan(root / "external-dir")


def test_report_output_does_not_follow_links(tmp_path):
    root = tmp_path / "scan"
    root.mkdir()
    (root / "crypto.py").write_text(RSA)
    target = tmp_path / "existing.txt"
    target.write_text("keep this")
    out = tmp_path / "reports"
    out.mkdir()
    link(out / "findings.json", target)
    write_reports(scan(root), out)
    assert target.read_text() == "keep this"
    assert not (out / "findings.json").is_symlink()
    link(tmp_path / "outlink", out, directory=True)
    with pytest.raises(ValueError, match="without links"):
        write_reports(scan(root), tmp_path / "outlink")


@given(parts=st.lists(st.from_regex(r"[a-z]{1,8}", fullmatch=True), max_size=8))
def test_read_rejects_any_parent_traversal(parts):
    root = Path.cwd()
    with pytest.raises(ValueError, match="relative"):
        read_local(root, Path(*parts, "..", "example.py"), 512)
    with pytest.raises(ValueError, match="relative"):
        read_local(root, root / "bound.py", 512)


def test_file_limits_and_invalid_roots(tmp_path):
    (tmp_path / "a.py").write_text(RSA)
    (tmp_path / "b.py").write_text(RSA)
    assert scan(tmp_path, max_bytes=5).skipped == 2
    assert not scan(tmp_path, max_files=1).complete
    for limits in ({"max_bytes": 0}, {"max_files": 0}, {"timeout": float("inf")}):
        with pytest.raises(ValueError):
            scan(tmp_path, **limits)
    with pytest.raises(FileNotFoundError):
        scan(tmp_path / "absent")
    with pytest.raises(ValueError, match="directory"):
        scan(tmp_path / "a.py")


def test_aliases_fingerprints_and_export(tmp_path):
    source = tmp_path / "demo space.py"
    source.write_text("from cryptography.hazmat.primitives.asymmetric.rsa import generate_private_key as gen\n"
                      "gen(\n  public_exponent=65537,\n  key_size=1024,\n)\n")
    findings = scan(tmp_path).findings
    assert len(findings) == 1
    finding = findings[0]
    assert finding.key_size == 1024 and finding.risk == "critical" and finding.line == 2
    source.write_text("# insert a comment\n" + source.read_text())
    (tmp_path / "another.py").write_text(RSA)
    result = scan(tmp_path)
    same = next(f for f in result.findings if f.file == source.name)
    assert same.id == finding.id and same.line == 3
    sarif = to_sarif(result)["runs"][0]["results"]
    loc = next(s for s in sarif if s["partialFingerprints"]["qailabFinding/v1"] == same.id)
    assert loc["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "demo%20space.py"


def test_ai_metadata_omits_source_and_policy_uses_static_risk(tmp_path, monkeypatch):
    secret = "example_password_fixture_marker"
    (tmp_path / f"{secret}.py").write_text(f"{RSA}API_KEY = '{secret}'\n")
    result = scan(tmp_path)
    finding = result.findings[0]
    prompt = build_prompt(finding.file, [secret], result.findings)
    assert secret not in prompt and "public_exponent" not in prompt
    assert secret not in json.dumps(finding.to_dict() | {"file": ""})
    with pytest.raises(ValueError, match="explicit opt-in"):
        triage(result.findings, result.root)

    def mock_triage(findings, *_args, **_kwargs):
        for item in findings:
            item.llm = {"risk": "info", "migration": "<script>untrusted</script>"}
        return len(findings)

    monkeypatch.setattr("qailab.pqc.llm.triage", mock_triage)
    with pytest.raises(SystemExit) as exit_info:
        main(["scan", str(tmp_path), "--out", str(tmp_path / "generated"), "--llm", "--fail-on", "high"])
    assert exit_info.value.code == 1
    assert "<script>" not in (tmp_path / "generated" / "report.html").read_text()
    saved = json.loads((tmp_path / "generated" / "findings.json").read_text())
    assert saved["findings"][0]["risk"] == "critical"


def test_policy_baseline_and_safe_exports(tmp_path):
    target = tmp_path / "input"
    target.mkdir()
    source = target / "crypto.py"
    source.write_text(RSA)
    result = scan(target)
    finding = result.findings[0]
    baseline = write_reports(result, tmp_path / "out")["findings"]
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({
        "severity": {finding.rule_id: "medium"},
        "suppressions": {finding.id: "=reviewed <script>test</script>"},
    }))
    apply_policy(result, load_policy(policy_path), baseline)
    assert result.baseline["unchanged"] == [finding.id]
    assert finding.risk == "medium"
    assert to_sarif(result)["runs"][0]["results"] == []
    assert "'=reviewed" in to_csv(result)
    assert "&lt;script&gt;" in to_html(result)
    source.unlink()
    updated = scan(target)
    apply_policy(updated, {}, baseline)
    assert updated.baseline["resolved"] == [finding.id]
    policy_path.write_text(json.dumps({"suppressions": {finding.id: ""}}))
    with pytest.raises(ValueError, match="justification"):
        load_policy(policy_path)


def test_ai_error_messages_do_not_include_request_data(tmp_path):
    (tmp_path / "a.py").write_text(RSA)
    result = scan(tmp_path)

    def fail(**_kwargs):
        raise RuntimeError("request secret")

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=fail)))
    logs = []
    assert triage(result.findings, result.root, client=client, log=logs.append) == 0
    assert logs and "request secret" not in logs[0]



def test_partial_scan_reports_and_summary(tmp_path):
    inputs = tmp_path / "input"
    inputs.mkdir()
    (inputs / "a.py").write_text(RSA)
    (inputs / "b.py").write_text(RSA)
    results = tmp_path / "results"
    with pytest.raises(SystemExit) as error:
        main(["scan", str(inputs), "--max-files", "1", "--out", str(results / "pqc")])
    assert error.value.code == 2
    assert "Partial scan" in (results / "pqc" / "report.md").read_text(encoding="utf-8")
    main(["report", "--results", str(results)])
    assert "1 findings" in (results / "SUMMARY.md").read_text(encoding="utf-8")


def test_manifest_and_malformed_python(tmp_path):
    (tmp_path / "requirements-dev.txt").write_text("cryptography>=47\n")
    (tmp_path / "old.py").write_text("rsa.generate_private_key(\n")
    result = scan(tmp_path)
    assert {f.family for f in result.findings} == {"RSA", "CryptoDependency"}


def test_hard_link_content_is_skipped(tmp_path):
    from os import link as hard_link

    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "real.py"
    external.write_text(RSA)
    try:
        hard_link(external, root / "hard.py")
    except OSError as exc:
        pytest.skip(f"hard link creation unavailable: {exc}")
    result = scan(root)
    assert result.skipped == 1 and result.findings == []
