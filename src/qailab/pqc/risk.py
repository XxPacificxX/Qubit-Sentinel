"""Risk scoring and migration recommendations."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .rules import CLASSICALLY_WEAK_HASH, PQC, QUANTUM_VULNERABLE

if TYPE_CHECKING:
    from .scanner import Finding

LEVELS = ["info", "low", "medium", "high", "critical"]

KEM = ("Evaluate ML-KEM (FIPS 203) for key establishment through a supported protocol and implementation. "
       "Check peer interoperability and deployment policy before selecting a parameter set or hybrid profile.")
SIG = ("Evaluate ML-DSA (FIPS 204) or SLH-DSA (FIPS 205) for digital signatures. "
       "Choose parameters based on the protocol, performance, and security requirements.")

def _shift(level: str, by: int) -> str:
    return LEVELS[max(0, min(len(LEVELS) - 1, LEVELS.index(level) + by))]


def assess(f: "Finding") -> None:
    reasons: list[str] = []
    f.quantum_vulnerable = f.family in QUANTUM_VULNERABLE

    if f.family in PQC:
        risk, rec = "info", "Confirm the implementation, protocol, and parameter set against the applicable standard."
        reasons.append("post-quantum indicator; verify algorithm, implementation, and parameter set")
    elif f.usage in {"dependency", "certificate"}:
        risk, rec = "info", "Confirm the component and review algorithms, parameters, and support in the deployed version."
        reasons.append("inventory indicator; algorithm support requires review")
    elif f.usage == "key-material":
        risk = "critical"
        f.category = "potential-vulnerability"
        reasons.append("private-key marker; confirm whether it contains real key material")
        rec = "If real, revoke or rotate the key and follow your incident-response process. Store replacement key material outside source control."
    elif f.family in CLASSICALLY_WEAK_HASH:
        risk = "medium"
        f.category = "deprecated-algorithm"
        reasons.append(f"{f.family} has practical collision attacks; verify whether use requires collision resistance")
        rec = "Use SHA-256 or SHA3-256 (or BLAKE2/3 for non-standards contexts)."
    elif f.family == "AES-128":
        risk = "low"
        reasons.append("Grover's algorithm reduces idealized exhaustive-search complexity; practical cost depends on the attack model")
        rec = "Prefer AES-256 for data that must stay secret for decades."
    elif f.usage in ("key-exchange", "encryption", "protocol"):
        risk = "high"
        reasons.append("harvest-now-decrypt-later: recorded traffic/ciphertext can be decrypted once a quantum computer exists")
        rec = KEM
    elif f.usage == "public-key":
        risk = "high"
        reasons.append(f"{f.family} is broken by Shor's algorithm; usage (encryption vs. signing) not determined statically")
        rec = f"If used for encryption/key transport: {KEM} If used for signing: {SIG}"
    elif f.usage in ("signature", "ssh-key", "certificate"):
        risk = "medium"
        reasons.append("signatures can be forged once a quantum computer exists (no retroactive exposure)")
        rec = SIG if f.usage == "signature" else (
            "Plan hybrid/PQC SSH host and user keys (OpenSSH supports ML-KEM hybrid key exchange; PQC signatures are emerging)."
            if f.usage == "ssh-key" else
            "Inventory the issuing CA and certificate lifetimes; plan hybrid or ML-DSA certificates as your PKI and clients support them.")
    else:
        risk, rec = "medium", "Review manually."

    if f.quantum_vulnerable and f.category == "informational":
        f.category = "quantum-migration"

    if f.family in ("RSA", "DH", "DSA") and f.key_size and f.key_size < 2048:
        risk = "critical"
        f.category = "deprecated-algorithm"
        reasons.append(f"{f.key_size}-bit {f.family} is below this scanner\'s 2048-bit inventory threshold")
    if f.usage == "key-material":
        pass  # a committed private key is a leak wherever it sits
    elif f.in_comment:
        risk = _shift(risk, -2)
        reasons.append("appears in a comment")
    elif f.in_test:
        risk = _shift(risk, -1)
        reasons.append("test/fixture code")

    f.risk, f.reasons, f.recommendation = risk, reasons, rec
