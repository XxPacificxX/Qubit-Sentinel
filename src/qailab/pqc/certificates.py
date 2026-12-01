"""Optional PEM certificate metadata for the offline scanner."""
from __future__ import annotations

import re

PEM = re.compile(r"-----BEGIN CERTIFICATE-----\s+[A-Za-z0-9+/=\r\n]+-----END CERTIFICATE-----")


def certificate_details(text: str) -> dict[int, dict[str, str | int]]:
    from cryptography import x509
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives.asymmetric import dsa, ec, ed448, ed25519, rsa

    families = ((rsa.RSAPublicKey, "RSA"), (ec.EllipticCurvePublicKey, "EC"), (dsa.DSAPublicKey, "DSA"),
                (ed25519.Ed25519PublicKey, "Ed25519"), (ed448.Ed448PublicKey, "Ed448"))
    records = {}
    line = 1
    previous = 0
    for match in PEM.finditer(text):
        line += text.count("\n", previous, match.start())
        previous = match.start()
        try:
            certificate = x509.load_pem_x509_certificate(match[0].encode("ascii"))
            key = certificate.public_key()
        except (ValueError, UnsupportedAlgorithm):
            continue
        family = next((name for kind, name in families if isinstance(key, kind)), "unknown")
        record: dict[str, str | int] = {
            "public_key_family": family, "signature_oid": certificate.signature_algorithm_oid.dotted_string,
            "not_after_utc": certificate.not_valid_after_utc.isoformat(),
        }
        size = getattr(key, "key_size", None)
        if isinstance(size, int):
            record["public_key_bits"] = size
        records[line] = record
    return records
