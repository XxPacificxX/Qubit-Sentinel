"""Walk a codebase and inventory its cryptography."""
from __future__ import annotations

import ast
import hashlib
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..files import checked_directory, is_link, read_local
from .risk import assess
from .rules import FAMILY_USAGE, KEY_SIZE_PATTERNS, RULES, normalize_family

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env", "__pycache__", "dist", "build",
             ".tox", ".mypy_cache", ".pytest_cache", "site-packages", "target", ".idea", ".vscode", ".next"}
SKIP_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".gz", ".tar", ".whl", ".pyc", ".so",
             ".dll", ".exe", ".bin", ".pt", ".onnx", ".npy", ".npz", ".lock", ".svg", ".woff", ".woff2", ".ttf",
             ".mp4", ".mp3", ".wav", ".ipynb"}
TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "fixtures", "testdata"}
TEST_FILE = re.compile(r"(^test_.*|.*_test\.\w+$|.*\.(test|spec)\.\w+$)")
HASH_COMMENT = {".py", ".sh", ".bash", ".rb", ".pl", ".r", ".yaml", ".yml", ".toml", ".conf", ".cfg", ".ini",
                ".env", ".properties", ".tf", ""}
DASH_COMMENT = {".sql", ".lua", ".hs"}
C_COMMENT = ("//", "/*", "* ", "*/")
MAX_BYTES = 1_000_000


def _is_comment(line: str, ext: str) -> bool:
    s = line.lstrip()
    if s.startswith("-----"):  # PEM armor, never a comment
        return False
    if ext in HASH_COMMENT and s.startswith("#"):
        return True
    if ext in DASH_COMMENT and s.startswith("--"):
        return True
    return s.startswith(C_COMMENT) or s == "*"


@dataclass
class Finding:
    id: str
    rule_id: str
    file: str
    line: int
    family: str
    usage: str
    snippet: str
    description: str
    language: str
    key_size: int | None = None
    curve: str | None = None
    in_test: bool = False
    in_comment: bool = False
    quantum_vulnerable: bool = False
    risk: str = "medium"
    reasons: list[str] = field(default_factory=list)
    recommendation: str = ""
    llm: dict | None = None
    category: str = "informational"
    suppression: str | None = None
    certificate: dict[str, str | int] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScanResult:
    root: str
    files_scanned: int
    findings: list[Finding]
    complete: bool = True
    skipped: int = 0
    baseline: dict[str, list[str] | None] | None = None


LANG = {".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
        ".ts": "typescript", ".tsx": "typescript", ".java": "java", ".kt": "kotlin", ".kts": "kotlin",
        ".scala": "scala", ".go": "go", ".cs": "csharp"}


def _iter_files(root: Path, on_error: Callable[[OSError], None]) -> Iterator[Path]:
    for dirpath, dirs, filenames in os.walk(root, followlinks=False, onerror=on_error):
        base = Path(dirpath)
        remaining = []
        for name in sorted(dirs):
            if name.lower() in SKIP_DIRS:
                continue
            try:
                if not is_link((base / name).lstat()):
                    remaining.append(name)
            except OSError as exc:
                on_error(exc)
                continue
        dirs[:] = remaining
        for name in sorted(filenames):
            path = base / name
            if path.suffix.lower() not in SKIP_EXTS and not name.endswith(".min.js"):
                yield path


def _is_test(rel: Path) -> bool:
    return any(part.lower() in TEST_DIRS for part in rel.parts[:-1]) or bool(TEST_FILE.match(rel.name))


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else ""
    return ""


def _python_ast_details(text: str) -> dict[int, list[tuple[str, dict]]]:
    """Return static qualified references and associated literal parameters."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, RecursionError, ValueError):
        return {}
    aliases: dict[str, set[str]] = {}
    rebound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                binding = item.asname or item.name.split(".")[0]
                aliases.setdefault(binding, set()).add(item.name if item.asname else binding)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for item in node.names:
                if item.name != "*":
                    aliases.setdefault(item.asname or item.name, set()).add(f"{node.module}.{item.name}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            rebound.add(node.id)
        elif isinstance(node, ast.arg):
            rebound.add(node.arg)

    def qualified(node: ast.AST) -> str:
        name = _dotted(node)
        head, dot, tail = name.partition(".")
        candidates = aliases.get(head)
        if candidates is not None and head not in rebound and len(candidates) == 1:
            return next(iter(candidates)) + dot + tail
        return name

    out: dict[int, list[tuple[str, dict]]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = qualified(node.func)
        if not name:
            continue
        info: dict = {}
        for kw in node.keywords:
            if kw.arg in {"key_size", "bits"} and isinstance(kw.value, ast.Constant):
                if type(kw.value.value) is int and kw.value.value > 0:
                    info["key_size"] = kw.value.value
            if kw.arg == "curve":
                target = kw.value.func if isinstance(kw.value, ast.Call) else kw.value
                info["curve"] = target.value if isinstance(target, ast.Constant) else qualified(target).split(".")[-1]
        args = node.args
        positional = 1 if name.endswith("rsa.generate_private_key") else 0
        if len(args) > positional and name.endswith(("rsa.generate_private_key", "RSA.generate", "rsa.newkeys",
                                                       "dh.generate_parameters", "dsa.generate_private_key")):
            arg = args[positional]
            if isinstance(arg, ast.Constant) and type(arg.value) is int and arg.value > 0:
                info.setdefault("key_size", arg.value)
        for arg in args:
            target = arg.func if isinstance(arg, ast.Call) else arg
            curve = qualified(target).split(".")[-1]
            if curve.upper().startswith(("SECP", "BRAINPOOL", "SECT")):
                info.setdefault("curve", curve)
        canonical = name + "("
        out.setdefault(node.lineno, []).append((canonical, info))
    return out


def _key_size_near(lines: list[str], idx: int) -> int | None:
    window = "\n".join(lines[idx: idx + 4])
    for pat in KEY_SIZE_PATTERNS:
        match = pat.search(window)
        if match:
            return int(match.group(1))
    return None


def scan(root: str | Path, *, max_bytes: int = MAX_BYTES, max_files: int = 100_000,
         timeout: float | None = None, parse_certificates: bool = False) -> ScanResult:
    """Inventory local files. Timeout is checked between files."""
    if max_bytes < 1 or max_files < 1 or (timeout is not None and not 0 < timeout < float("inf")):
        raise ValueError("scan limits must be finite and positive")
    if parse_certificates:
        try:
            import cryptography.x509  # noqa: F401
        except ImportError as exc:
            raise ValueError("install qailab[benchmark] to parse certificates") from exc
    root = checked_directory(Path(root))
    findings: list[Finding] = []
    identities: Counter[tuple[str, str, str]] = Counter()
    files = skipped = 0
    deadline = time.monotonic() + timeout if timeout is not None else float("inf")
    complete = True

    def on_walk_error(_exc: OSError) -> None:
        nonlocal complete
        complete = False

    for index, path in enumerate(_iter_files(root, on_walk_error)):
        if index >= max_files or time.monotonic() >= deadline:
            complete = False
            break
        rel = path.relative_to(root)
        text = read_local(root, rel, max_bytes)
        if text is None:
            skipped += 1
            continue
        files += 1
        ext = path.suffix.lower()
        lines = text.splitlines()
        ast_info = _python_ast_details(text) if ext == ".py" else {}
        certs: dict[int, dict[str, str | int]] = {}
        if parse_certificates and ext in {".pem", ".crt", ".cer", ".cert"}:
            from .certificates import certificate_details

            certs = certificate_details(text)
        in_test = _is_test(rel)
        for number, line in enumerate(lines, 1):
            seen: set[str] = set()
            candidates = [*ast_info.get(number, ()), (line[:8192], {})]
            for candidate, details in candidates:
                for rule in RULES:
                    if rule.id == "generic.crypto-dependency" and not (
                        path.name.lower() in {"pyproject.toml", "package.json", "go.mod", "cargo.toml",
                                              "pipfile", "setup.cfg"}
                        or re.fullmatch(r"requirements(?:[-_.][\w.-]+)?\.txt", path.name, re.I)
                    ):
                        continue
                    if rule.exts and ext not in rule.exts:
                        continue
                    match = rule.pattern.search(candidate)
                    if not match:
                        continue
                    if rule.family == "weak-hash":
                        raw = next(g for g in match.groups() if g)
                        family = "MD5" if "5" in raw else "SHA-1"
                    elif rule.family is not None:
                        family = rule.family
                    elif match.groups() and match.group(1):
                        raw = match.group(1)
                        family = normalize_family(raw[:2] if rule.id == "generic.jwt-alg" else raw)
                    else:
                        family = "RSA" if "rsa" in candidate.lower() else "DH" if "dhparam" in candidate else "EC"
                    if family in seen:
                        continue
                    seen.add(family)
                    identity = (rel.as_posix(), rule.id, family)
                    identities[identity] += 1
                    fingerprint = hashlib.sha256(
                        "\0".join((*identity, str(identities[identity]))).encode("utf-8")
                    ).hexdigest()
                    finding = Finding(
                        id=f"F{fingerprint}", rule_id=rule.id, file=rel.as_posix(), line=number,
                        family=family, usage=rule.usage or FAMILY_USAGE.get(family, "public-key"),
                        snippet=rule.description, description=rule.description,
                        language=LANG.get(ext, ext.lstrip(".") or "text"), in_test=in_test,
                        in_comment=_is_comment(line, ext),
                    )
                    curve = details.get("curve")
                    if isinstance(curve, str) and re.fullmatch(r"(?:secp|sect|brainpool|p-)[a-z0-9-]{1,30}", curve, re.I):
                        finding.curve = curve
                    if family in {"RSA", "DH", "DSA"}:
                        finding.key_size = details.get("key_size")
                        if finding.key_size is None and (ext != ".py" or finding.in_comment):
                            finding.key_size = _key_size_near(lines, number - 1)
                    if family == "Certificate":
                        finding.certificate = certs.get(number)
                    assess(finding)
                    findings.append(finding)
    complete = complete and time.monotonic() < deadline
    return ScanResult(str(root), files, findings, complete, skipped)
