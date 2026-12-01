"""Train and benchmark surface-code decoders on independent shot streams."""
from __future__ import annotations

import hashlib
import io
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from torch import nn

from ..files import atomic_bytes, atomic_text
from ..statistics import wilson_interval
from .codes import SurfaceCodeTask, make_task
from .models import build_model


@dataclass
class QECConfig:
    distance: int = 3
    rounds: int | None = None
    p: float = 0.03
    backend: str = "auto"
    model: str = "transformer"
    train_shots: int = 200_000
    test_shots: int = 50_000
    epochs: int = 6
    batch_size: int = 512
    lr: float = 1e-3
    eval_ps: tuple[float, ...] = ()
    seed: int = 0
    out_dir: str = "results/qec"
    validation_shots: int | None = None
    device: str = "cpu"
    measurement_p: float | None = None
    pair_p: float = 0.0
    eval_distances: tuple[int, ...] = ()
    hybrid_threshold: float | None = None
    resume: bool = False


def _logits(model: nn.Module, det: np.ndarray, batch: int) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        pieces = [model(torch.from_numpy(det[i:i + batch]).to(device)).cpu().numpy()
                  for i in range(0, len(det), batch)]
    return np.concatenate(pieces)


def benchmark(model: nn.Module, task: SurfaceCodeTask, shots: int, seed: int, *,
              batch: int = 512, hybrid_threshold: float | None = None) -> dict:
    det, obs_matrix = task.sample(shots, seed=seed)
    obs = obs_matrix[:, 0]
    matcher = task.matching()

    start = time.perf_counter()
    mwpm = matcher.decode_batch(det)[:, 0]
    t_mwpm = time.perf_counter() - start
    start = time.perf_counter()
    logits = _logits(model, det, batch)
    neural = logits > 0
    t_neural = time.perf_counter() - start

    def row(pred: np.ndarray, seconds: float | None = None) -> dict:
        errors = int(np.count_nonzero(pred != obs))
        low, high = wilson_interval(errors, shots)
        result = {"logical_error_rate": errors / shots, "errors": errors, "ci95": (high - low) / 2,
                  "ci95_lower": low, "ci95_upper": high}
        if seconds is not None:
            result["us_per_shot"] = seconds * 1e6 / shots
            result["shots_per_second"] = shots / seconds
        return result

    neural_error = neural != obs
    mwpm_error = mwpm != obs
    neural_only = int(np.count_nonzero(neural_error & ~mwpm_error))
    mwpm_only = int(np.count_nonzero(mwpm_error & ~neural_error))
    discordant = neural_only + mwpm_only
    result: dict = {
        "p": task.p, "distance": task.distance, "rounds": task.rounds, "seed": seed, "shots": shots,
        "syndrome_bytes": det.nbytes, "model_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "no_decoding": row(np.zeros_like(obs)), "pymatching": row(mwpm, t_mwpm), "neural": row(neural, t_neural),
        "paired_neural_vs_matching": {"neural_only_errors": neural_only, "matching_only_errors": mwpm_only,
                                      "exact_mcnemar_p": float(binomtest(neural_only, discordant).pvalue)
                                      if discordant else 1.0},
    }
    if hybrid_threshold is not None:
        start = time.perf_counter()
        uncertain = np.abs(logits) < hybrid_threshold
        hybrid = neural.copy()
        if uncertain.any():
            hybrid[uncertain] = matcher.decode_batch(det[uncertain])[:, 0]
        result["hybrid"] = row(hybrid, t_neural + time.perf_counter() - start)
        result["hybrid"]["fallback_shots"] = int(uncertain.sum())
    return result


def _save_weights(path: Path, state: dict) -> None:
    buffer = io.BytesIO()
    torch.save(state, buffer)
    atomic_bytes(path, buffer.getvalue())


def train(cfg: QECConfig, log=print) -> dict:
    if min(cfg.train_shots, cfg.test_shots, cfg.epochs, cfg.batch_size) < 1 or not 0 < cfg.lr < math.inf:
        raise ValueError("shots, epochs, batch size, and learning rate must be positive")
    if not 0 <= cfg.seed < 2**32 or (cfg.validation_shots is not None and cfg.validation_shots < 1):
        raise ValueError("expected a 32-bit seed and positive validation shot count")
    if cfg.hybrid_threshold is not None and not 0 <= cfg.hybrid_threshold < math.inf:
        raise ValueError("hybrid threshold must be finite and nonnegative")
    if cfg.eval_distances and cfg.model != "graph":
        raise ValueError("cross-distance evaluation requires the graph decoder")
    if cfg.device not in {"cpu", "cuda"} or (cfg.device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("use CPU or an available CUDA device")
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    task = make_task(cfg.distance, cfg.rounds, cfg.p, cfg.backend, cfg.measurement_p, cfg.pair_p)
    test_settings = [(task.distance, p) for p in dict.fromkeys((cfg.p, *cfg.eval_ps))]
    test_settings.extend((d, cfg.p) for d in dict.fromkeys(cfg.eval_distances) if d != task.distance)
    tasks = [task if (d, p) == (task.distance, task.p)
             else make_task(d, cfg.rounds, p, task.backend, cfg.measurement_p, cfg.pair_p) for d, p in test_settings]
    roots = np.random.SeedSequence(cfg.seed).spawn(2 + len(tasks))
    seeds = [int(sequence.generate_state(1, dtype=np.uint64)[0]) for sequence in roots]

    n_val = cfg.validation_shots or min(1000, max(cfg.train_shots // 20, 1))
    det, obs = task.sample(cfg.train_shots, seed=seeds[0])
    x_val, y_val = task.sample(n_val, seed=seeds[1])
    x_train, y_train = torch.from_numpy(det), torch.from_numpy(obs[:, 0]).float()
    model = build_model(cfg.model, task.detector_coords).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    steps = cfg.epochs * math.ceil(len(x_train) / cfg.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss()

    config = {k: v for k, v in asdict(cfg).items() if k not in {"out_dir", "resume"}}
    tag_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(cfg.out_dir)
    tag = f"d{task.distance}_{cfg.model}_{task.backend}_{tag_hash}"
    checkpoint_path = out / f"{tag}.checkpoint.pt"
    history: list[dict] = []
    train_seconds = 0.0
    if cfg.resume:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state["config"] != config or state["backend"] != task.backend:
            raise ValueError("checkpoint does not match this run configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history = state["history"]
        train_seconds = state["train_seconds"]
    for epoch in range(len(history), cfg.epochs):
        epoch_start = time.perf_counter()
        model.train()
        permutation = torch.randperm(len(x_train))
        total = 0.0
        for idx in permutation.split(cfg.batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx].to(device)), y_train[idx].to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
        val_ler = float(((_logits(model, x_val, cfg.batch_size) > 0) != y_val[:, 0]).mean())
        history.append({"epoch": epoch + 1, "loss": total / len(x_train), "val_ler": val_ler})
        train_seconds += time.perf_counter() - epoch_start
        _save_weights(checkpoint_path, {"config": config, "backend": task.backend, "model": model.state_dict(),
                                       "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                       "history": history, "train_seconds": train_seconds,
                                       "cpu_rng": torch.get_rng_state(),
                                       "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
        log(f"[qec] epoch {epoch + 1}/{cfg.epochs}, loss {total / len(x_train):.4f}, validation LER {val_ler:.4f}")

    evaluations = []
    for evaluation, seed in zip(tasks, seeds[2:]):
        decoder = model
        if evaluation.distance != task.distance:
            decoder = build_model(cfg.model, evaluation.detector_coords).to(device)
            decoder.load_state_dict(model.state_dict())
        evaluations.append(benchmark(decoder, evaluation, cfg.test_shots, seed, batch=cfg.batch_size,
                                     hybrid_threshold=cfg.hybrid_threshold))
    _save_weights(out / f"{tag}.pt", model.state_dict())
    result = {"config": asdict(cfg), "backend": task.backend, "rounds": task.rounds,
              "num_detectors": task.num_detectors, "train_seconds": train_seconds, "validation_shots": n_val,
              "train_seed": seeds[0], "validation_seed": seeds[1], "history": history, "evaluations": evaluations}
    atomic_text(out / f"{tag}.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    log(f"[qec] saved {out / tag}.json")
    return result
