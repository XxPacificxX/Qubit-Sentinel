"""Measure fresh local cryptographic operations using the cryptography library."""
from __future__ import annotations

import json
import math
import platform
import statistics
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .files import atomic_text

MESSAGE = b"Qubit Sentinel synthetic benchmark message"
ALGORITHMS = ("rsa", "ecdsa", "ecdh", "ed25519", "ml-kem", "ml-dsa")


def _measure(operation: Callable[[], Any], iterations: int) -> dict:
    operation()
    times = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        operation()
        times.append((time.perf_counter_ns() - start) / 1000)
    tracemalloc.start()
    try:
        operation()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {"median_us": statistics.median(times), "p95_us": sorted(times)[math.ceil(0.95 * len(times)) - 1],
            "python_peak_bytes_one_call": peak}


def _parameters(name: str):
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa

    if name == "rsa":
        return "RSA-3072/PSS/SHA-256", lambda: rsa.generate_private_key(65537, 3072)
    if name in {"ecdh", "ecdsa"}:
        return f"{name.upper()}-P256", lambda: ec.generate_private_key(ec.SECP256R1())
    if name == "ed25519":
        return "Ed25519", ed25519.Ed25519PrivateKey.generate
    if name == "ml-kem":
        from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey

        return "ML-KEM-768", MLKEM768PrivateKey.generate
    if name == "ml-dsa":
        from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

        return "ML-DSA-65", MLDSA65PrivateKey.generate
    raise ValueError(f"unknown benchmark algorithm {name!r}")


def _bench(name: str, iterations: int) -> dict:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec, padding

    parameter_set, generate = _parameters(name)
    key = generate()
    public_key = key.public_key()
    formats = {"private_key_pkcs8_der": key.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8,
                                                         serialization.NoEncryption()),
               "public_key_spki_der": public_key.public_bytes(serialization.Encoding.DER,
                                                             serialization.PublicFormat.SubjectPublicKeyInfo)}
    sizes = {kind: len(blob) for kind, blob in formats.items()}
    operations: dict[str, Callable[[], Any]] = {"key_generation": generate}
    if name == "ecdh":
        objective = "key-establishment"
        peer = generate()
        peer_public = peer.public_key()

        def exchange() -> bytes:
            return key.exchange(ec.ECDH(), peer_public)

        if exchange() != peer.exchange(ec.ECDH(), public_key):
            raise RuntimeError("ECDH self-check failed")
        operations["exchange"] = exchange
    elif name == "ml-kem":
        objective = "key-establishment"
        secret, ciphertext = public_key.encapsulate()
        if key.decapsulate(ciphertext) != secret:
            raise RuntimeError("ML-KEM self-check failed")
        operations.update(encapsulate=public_key.encapsulate, decapsulate=lambda: key.decapsulate(ciphertext))
        sizes["ciphertext"] = len(ciphertext)
        sizes["shared_secret"] = len(secret)
    else:
        objective = "signature"
        if name == "rsa":
            scheme = padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH)
            args: tuple = (scheme, hashes.SHA256())
        elif name == "ecdsa":
            args = (ec.ECDSA(hashes.SHA256()),)
        else:
            args = ()

        def sign() -> bytes:
            return key.sign(MESSAGE, *args)

        signature = sign()

        def verify() -> None:
            public_key.verify(signature, MESSAGE, *args)

        verify()
        operations.update(sign=sign, verify=verify)
        sizes["signature_sample"] = len(signature)
    return {"algorithm": parameter_set, "objective": objective, "sizes_bytes": sizes,
            "operations": {label: _measure(op, iterations) for label, op in operations.items()}}


def run_benchmarks(iterations: int = 20, out: str | Path = "results/bench/benchmark.json",
                   algorithms: tuple[str, ...] = ALGORITHMS) -> dict:
    import cryptography
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.backends.openssl.backend import backend

    if not 1 <= iterations <= 100_000:
        raise ValueError("iterations must be between 1 and 100000")
    if not algorithms or set(algorithms) - set(ALGORITHMS):
        raise ValueError("choose supported benchmark algorithm names")
    measured = []
    unavailable = {}
    for name in dict.fromkeys(algorithms):
        try:
            measured.append(_bench(name, iterations))
        except (ImportError, UnsupportedAlgorithm) as exc:
            unavailable[name] = type(exc).__name__
    result = {"iterations": iterations, "python": platform.python_version(), "platform": platform.platform(),
              "cryptography": cryptography.__version__, "openssl": backend.openssl_version_text(),
              "measurements": measured, "unavailable": unavailable}
    atomic_text(Path(out), json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
