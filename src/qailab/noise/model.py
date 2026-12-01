"""Fit and evaluate circuit output fidelity predictors on simulated data."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from ..files import atomic_text
from .dataset import build_dataset, load_csv, save_csv

TARGET = "fidelity"
DATASET_SCHEMA = 1


@dataclass
class NoiseConfig:
    num_circuits: int = 600
    backend: str = "FakeManilaV2"
    shots: int = 2000
    max_depth: int = 30
    target: str = "mirror"
    seed: int = 0
    reuse_dataset: bool = False
    out_dir: str = "results/noise"
    min_qubits: int = 2
    max_qubits: int = 5
    folds: int = 0
    evaluation_backend: str | None = None


def dataset_fingerprint(cfg: NoiseConfig) -> str:
    versions = {name: version(name) for name in ("numpy", "qiskit", "qiskit-aer", "qiskit-ibm-runtime")}
    keys = ("num_circuits", "backend", "shots", "max_depth", "target", "seed", "min_qubits", "max_qubits")
    settings = {key: getattr(cfg, key) for key in keys}
    data = {"schema": DATASET_SCHEMA, "settings": settings, "versions": versions}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def _metrics(y: np.ndarray, pred: np.ndarray, seed: int) -> dict:
    errors = np.abs(y - pred)
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(errors, len(errors), replace=True))) for _ in range(500)]
    return {"mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred)) if np.ptp(y) else None,
            "spearman": _spearman(y, pred), "mae_ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def _fit(X: np.ndarray, y: np.ndarray, esp: int, seed: int):
    iso = IsotonicRegression(out_of_bounds="clip").fit(X[:, esp], y)
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=seed).fit(X, y)
    return iso, model


def run(cfg: NoiseConfig, log=print) -> dict:
    if cfg.num_circuits < 8 or cfg.shots < 1 or cfg.max_depth < 1 or not 0 <= cfg.seed < 2**32 - cfg.num_circuits:
        raise ValueError("expected at least eight circuits, positive shots/depth, and a supported nonnegative seed")
    if cfg.folds == 1 or cfg.folds < 0:
        raise ValueError("folds must be zero or at least two")
    if cfg.evaluation_backend == cfg.backend:
        raise ValueError("evaluation backend must differ from the training backend")
    out = Path(cfg.out_dir)
    fingerprint = dataset_fingerprint(cfg)
    data_path = out / f"dataset_{fingerprint}.csv"
    if cfg.reuse_dataset and data_path.exists():
        rows = load_csv(data_path)
        if len(rows) != cfg.num_circuits or not rows or TARGET not in rows[0] or "esp" not in rows[0]:
            raise ValueError("cached dataset is incomplete or invalid")
        log(f"[noise] loaded {len(rows)} circuits from {data_path}")
    else:
        rows = build_dataset(cfg.num_circuits, cfg.backend, cfg.shots, cfg.min_qubits, cfg.max_qubits,
                             cfg.max_depth, cfg.target, cfg.seed, log)
        save_csv(rows, data_path)

    names = [key for key in rows[0] if key != TARGET]

    def arrays(data: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        X = np.array([[r[key] for key in names] for r in data])
        y = np.array([r[TARGET] for r in data])
        if not np.isfinite(X).all() or not np.isfinite(y).all() or not ((0 <= y) & (y <= 1)).all():
            raise ValueError("expected finite features and fidelity between zero and one")
        return X, y

    X, y = arrays(rows)
    if cfg.evaluation_backend:
        X_tr, y_tr = X, y
        X_te, y_te = arrays(build_dataset(cfg.num_circuits, cfg.evaluation_backend, cfg.shots, cfg.min_qubits,
                                          cfg.max_qubits, cfg.max_depth, cfg.target, cfg.seed ^ (1 << 31), log))
    else:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=cfg.seed)
    esp = names.index("esp")
    iso, model = _fit(X_tr, y_tr, esp, cfg.seed)
    cv = []
    if cfg.folds:
        if cfg.folds > len(y_tr):
            raise ValueError("fold count exceeds training sample count")
        for fit_idx, val_idx in KFold(cfg.folds, shuffle=True, random_state=cfg.seed).split(X_tr):
            calibrated, estimator = _fit(X_tr[fit_idx], y_tr[fit_idx], esp, cfg.seed)
            validation = X_tr[val_idx]
            cv.append({"esp_mae": float(mean_absolute_error(y_tr[val_idx], calibrated.predict(validation[:, esp]))),
                       "gradient_boosting_mae": float(mean_absolute_error(y_tr[val_idx], estimator.predict(validation)))})
    imp = permutation_importance(model, X_te, y_te, scoring="neg_mean_absolute_error", n_repeats=10,
                                 random_state=cfg.seed)
    top = sorted(zip(names, imp.importances_mean), key=lambda item: -item[1])[:8]
    result: dict = {
        "config": asdict(cfg), "dataset_fingerprint": fingerprint,
        "n_train": len(y_tr), "n_test": len(y_te), "training_mean": _metrics(y_te, np.full(len(y_te), y_tr.mean()), cfg.seed),
        "esp_raw": _metrics(y_te, X_te[:, esp], cfg.seed),
        "esp_calibrated": _metrics(y_te, iso.predict(X_te[:, esp]), cfg.seed),
        "gradient_boosting": _metrics(y_te, np.clip(model.predict(X_te), 0, 1), cfg.seed),
        "training_cross_validation": cv,
        "top_features": [{"feature": name, "importance": float(value)} for name, value in top],
    }
    evaluation_settings = {"evaluation_backend": cfg.evaluation_backend, "folds": cfg.folds}
    evaluation_suffix = hashlib.sha256(json.dumps(evaluation_settings, sort_keys=True).encode()).hexdigest()[:12]
    destination = out / f"results_{fingerprint}_{evaluation_suffix}.json"
    atomic_text(destination, json.dumps(result, indent=2, allow_nan=False) + "\n")
    log(f"[noise] held-out MAE: ESP {result['esp_calibrated']['mae']:.4f}, "
        f"gradient boosting {result['gradient_boosting']['mae']:.4f}")
    log(f"[noise] saved {destination}")
    return result
