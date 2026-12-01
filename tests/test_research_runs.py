from dataclasses import replace

import numpy as np
import pytest
import torch

from qailab.benchmark import run_benchmarks
from qailab.noise.model import NoiseConfig, _spearman, dataset_fingerprint, run
from qailab.qec.train import QECConfig, train
from qailab.statistics import wilson_interval


def test_spearman_handles_ties_and_constants():
    assert _spearman(np.array([1, 1, 2, 3]), np.array([1, 2, 2, 3])) == pytest.approx(5 / 6)
    assert _spearman(np.ones(4), np.arange(4)) is None


def test_wilson_interval_uses_correct_center():
    assert wilson_interval(0, 10) == pytest.approx((0.0, 0.27753), abs=1e-5)
    assert wilson_interval(10, 10) == pytest.approx((0.72247, 1.0), abs=1e-5)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_dataset_fingerprint_includes_simulation_settings():
    cfg = NoiseConfig()
    baseline = dataset_fingerprint(cfg)
    for changes in ({"seed": 9}, {"shots": 99}, {"max_depth": 7}, {"num_circuits": 40},
                    {"backend": "FakeLimaV2"}, {"min_qubits": 1}, {"max_qubits": 4}, {"target": "hellinger"}):
        assert dataset_fingerprint(replace(cfg, **changes)) != baseline
    assert dataset_fingerprint(replace(cfg, out_dir="other", reuse_dataset=True, folds=3)) == baseline


def test_noise_reuse_and_holdout(tmp_path, monkeypatch):
    calls = []

    def fake_dataset(num_circuits, backend, _shots, _min_qubits, _max_qubits, _max_depth, _target, seed, _log):
        calls.append((backend, seed))
        return [{"esp": i / num_circuits, "fidelity": i / num_circuits} for i in range(num_circuits)]

    monkeypatch.setattr("qailab.noise.model.build_dataset", fake_dataset)
    cfg = NoiseConfig(num_circuits=16, folds=2, out_dir=str(tmp_path), evaluation_backend="FakeLimaV2")
    initial = run(cfg, log=lambda *_: None)
    reused = run(replace(cfg, reuse_dataset=True), log=lambda *_: None)
    assert calls == [("FakeManilaV2", 0), ("FakeLimaV2", 2**31), ("FakeLimaV2", 2**31)]
    assert initial["gradient_boosting"] == reused["gradient_boosting"]
    assert initial["n_train"] == initial["n_test"] == 16
    assert len(initial["training_cross_validation"]) == 2


def test_graph_experiment_cross_distance_checkpoint_resume(tmp_path):
    torch.set_num_threads(1)
    cfg = QECConfig(model="graph", backend="numpy", train_shots=32, test_shots=32, validation_shots=8,
                    epochs=1, batch_size=16, eval_distances=(5,), pair_p=0.01, hybrid_threshold=100,
                    out_dir=str(tmp_path))
    result = train(cfg, log=lambda *_: None)
    again = train(replace(cfg, resume=True), log=lambda *_: None)
    assert [row["distance"] for row in result["evaluations"]] == [3, 5]
    assert len({result["train_seed"], result["validation_seed"], *(r["seed"] for r in result["evaluations"])}) == 4
    assert result["history"] == again["history"]
    assert [r["neural"]["errors"] for r in result["evaluations"]] == [r["neural"]["errors"] for r in again["evaluations"]]
    assert all(r["hybrid"]["errors"] == r["pymatching"]["errors"] for r in result["evaluations"])


def test_local_crypto_bench(tmp_path):
    result = run_benchmarks(2, tmp_path / "bench.json", ("ed25519", "ecdh"))
    records = {r["algorithm"]: r for r in result["measurements"]}
    assert records["Ed25519"]["sizes_bytes"]["signature_sample"] == 64
    assert set(records["ECDH-P256"]["operations"]) == {"key_generation", "exchange"}
    assert all(value["median_us"] > 0 for value in records["Ed25519"]["operations"].values())



def test_certificate_metadata_omits_subject(tmp_path):
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from cryptography.x509.oid import NameOID

    from qailab.pqc import scan

    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "private-fixture-name")])
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                   .serial_number(1).not_valid_before(now).not_valid_after(now + timedelta(days=10))
                   .sign(key, algorithm=None))
    (tmp_path / "fixture.pem").write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    assert scan(tmp_path).findings[0].certificate is None
    finding = scan(tmp_path, parse_certificates=True).findings[0]
    assert finding.certificate == {"public_key_family": "Ed25519", "signature_oid": "1.3.101.112",
                                   "not_after_utc": "2026-01-11T00:00:00+00:00"}
    assert "private-fixture-name" not in str(finding.to_dict())


def test_stim_sampler():
    from qailab.qec.codes import make_task, stim_available

    if not stim_available():
        pytest.skip("Stim native library is unavailable")
    task = make_task(3, 3, 0.01, backend="stim")
    detectors, observations = task.sample(32, seed=5)
    assert detectors.shape == (32, task.num_detectors)
    assert task.matching().decode_batch(detectors).shape == observations.shape
