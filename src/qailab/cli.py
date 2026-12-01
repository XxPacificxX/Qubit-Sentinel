"""Command line: ``qailab qec | noise | scan | report``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _qec(a) -> None:
    from .qec.train import QECConfig, train

    train(QECConfig(distance=a.distance, rounds=a.rounds, p=a.p, backend=a.backend, model=a.model,
                    train_shots=a.train_shots, test_shots=a.test_shots, epochs=a.epochs,
                    eval_ps=tuple(a.eval_p or ()), seed=a.seed, out_dir=a.out, batch_size=a.batch_size,
                    lr=a.lr, validation_shots=a.validation_shots, device=a.device,
                    measurement_p=a.measurement_p, pair_p=a.pair_p, eval_distances=tuple(a.eval_distance),
                    hybrid_threshold=a.hybrid_threshold, resume=a.resume))


def _noise(a) -> None:
    from .noise.model import NoiseConfig, run

    run(NoiseConfig(num_circuits=a.circuits, backend=a.backend, shots=a.shots, max_depth=a.max_depth,
                    target=a.target, seed=a.seed, reuse_dataset=a.reuse, out_dir=a.out,
                    folds=a.folds, evaluation_backend=a.evaluation_backend))


def _scan(a) -> None:
    from .pqc import scan, write_reports
    from .pqc.policy import apply_policy, load_policy

    result = scan(a.path, max_bytes=a.max_bytes, max_files=a.max_files, timeout=a.timeout,
                  parse_certificates=a.certificates)
    apply_policy(result, load_policy(a.policy) if a.policy else {}, a.baseline)
    print(f"[scan] {result.files_scanned} files, {len(result.findings)} findings")
    n = 0
    if a.llm:
        from .pqc.llm import triage

        n = triage(result.findings, result.root, allow_external=True, timeout=a.ai_timeout)
        print(f"[scan] Claude reviewed {n} findings")
    paths = write_reports(result, a.out, llm_used=n > 0)
    for k, p in paths.items():
        print(f"  {k:<8} {p}")
    if not result.complete:
        print('[scan] traversal or budget was incomplete. Reports contain partial results.', file=sys.stderr)
        sys.exit(2)
    if a.fail_on:
        from .pqc.risk import LEVELS

        worst = max((LEVELS.index(f.risk) for f in result.findings if not f.suppression), default=0)
        if worst >= LEVELS.index(a.fail_on):
            sys.exit(1)


def _bench(a) -> None:
    from .benchmark import run_benchmarks

    result = run_benchmarks(a.iterations, a.out, tuple(a.algorithms))
    print(f"[bench] {len(result['measurements'])} measured, {len(result['unavailable'])} unavailable")
    print(f"[bench] wrote {a.out}")


def _dashboard(a) -> None:
    from streamlit.web import cli

    from . import dashboard

    sys.argv = ["streamlit", "run", dashboard.__file__, "--server.address=127.0.0.1",
                "--browser.gatherUsageStats=false", "--", "--results", a.results]
    cli.main()


def _report(a) -> None:
    """Collect the latest results of all three tracks into one Markdown summary."""
    root = Path(a.results)
    out = ["# Qubit Sentinel: results", ""]
    qec = sorted((root / "qec").glob("*.json"), key=lambda p: p.stat().st_mtime)
    out += ["## 1. Neural decoder vs. PyMatching", ""]
    if qec:
        out += ["| run | p | no decoding | PyMatching | neural |", "|---|---|---|---|---|"]
        for p in qec:
            r = json.loads(p.read_text())
            for e in r["evaluations"]:
                out.append(f"| {p.stem} | {e['p']} | {e['no_decoding']['logical_error_rate']:.4f} | "
                           f"{e['pymatching']['logical_error_rate']:.4f} | {e['neural']['logical_error_rate']:.4f} |")
    else:
        out.append("_No runs yet: `qailab qec`_")
    out += ["", "## 2. Circuit fidelity prediction", ""]
    noise = sorted((root / "noise").glob("results_*.json"))
    if noise:
        out += ["| backend | target | model | MAE | R² | Spearman |", "|---|---|---|---|---|---|"]
        for p in noise:
            r = json.loads(p.read_text())
            for key in ("esp_calibrated", "gradient_boosting"):
                m = r[key]
                r2 = f"{m['r2']:.3f}" if m.get("r2") is not None else "undefined"
                rho = f"{m['spearman']:.3f}" if m.get("spearman") is not None else "undefined"
                out.append(f"| {r['config']['backend']} | {r['config'].get('target', 'hellinger')} | {key} | "
                           f"{m['mae']:.4f} | {r2} | {rho} |")
    else:
        out.append("_No runs yet: `qailab noise`_")
    out += ["", "## 3. Post-quantum readiness scans", ""]
    scans = sorted(root.glob("pqc*/findings.json"))
    if scans:
        for p in scans:
            r = json.loads(p.read_text())
            vuln = sum(f["quantum_vulnerable"] for f in r["findings"])
            out.append(f"- `{Path(r['root']).name}`: {len(r['findings'])} findings, {vuln} quantum-vulnerable "
                       f"([report]({p.parent.name}/report.md))")
    else:
        out.append("_No scans yet: `qailab scan PATH`_")
    dest = root / "SUMMARY.md"
    from .files import atomic_text

    atomic_text(dest, "\n".join(out) + "\n")
    print(f"[report] wrote {dest}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qailab", description="Qubit Sentinel")
    sub = ap.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("qec", help="train a neural surface-code decoder and benchmark it against PyMatching")
    q.add_argument("--distance", type=int, default=3)
    q.add_argument("--rounds", type=int, default=None, help="syndrome rounds (default: distance)")
    q.add_argument("--p", type=float, default=0.03, help="physical error rate")
    q.add_argument("--eval-p", type=float, nargs="*", help="extra error rates to test generalization on")
    q.add_argument("--backend", choices=["auto", "stim", "numpy"], default="auto")
    q.add_argument("--model", choices=["transformer", "mlp", "graph"], default="transformer")
    q.add_argument("--train-shots", type=int, default=200_000)
    q.add_argument("--test-shots", type=int, default=50_000)
    q.add_argument("--epochs", type=int, default=6)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--out", default="results/qec")
    q.add_argument("--batch-size", type=int, default=512)
    q.add_argument("--lr", type=float, default=1e-3)
    q.add_argument("--validation-shots", type=int)
    q.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    q.add_argument("--measurement-p", type=float, help="NumPy measurement-flip probability")
    q.add_argument("--pair-p", type=float, default=0.0, help="NumPy adjacent pair-flip probability")
    q.add_argument("--eval-distance", type=int, nargs="+", default=[], help="evaluate the graph decoder at additional distances")
    q.add_argument("--hybrid-threshold", type=float, help="fall back to matching below this absolute logit")
    q.add_argument("--resume", action="store_true", help="resume the matching configuration from its epoch checkpoint")
    q.set_defaults(fn=_qec)

    n = sub.add_parser("noise", help="predict circuit fidelity on a simulated IBM device")
    n.add_argument("--circuits", type=int, default=600)
    n.add_argument("--backend", default="FakeManilaV2", help="fake backend from qiskit_ibm_runtime.fake_provider")
    n.add_argument("--shots", type=int, default=2000)
    n.add_argument("--max-depth", type=int, default=30)
    n.add_argument("--target", choices=["mirror", "hellinger"], default="mirror",
                   help="mirror: P(return to |0>) after C then C^-1 (clean noise signal); "
                        "hellinger: output distribution vs. ideal")
    n.add_argument("--seed", type=int, default=0)
    n.add_argument("--reuse", action="store_true", help="reuse the saved dataset instead of re-simulating")
    n.add_argument("--out", default="results/noise")
    n.add_argument("--folds", type=int, default=0, help="training-only cross-validation folds")
    n.add_argument("--evaluation-backend", help="evaluate on independently generated circuits from a second simulated backend")
    n.set_defaults(fn=_noise)

    s = sub.add_parser("scan", help="inventory quantum-vulnerable cryptography in a codebase")
    s.add_argument("path")
    s.add_argument("--out", default="results/pqc")
    s.add_argument("--llm", action="store_true", help="have Claude review each finding (sends rule metadata to the Anthropic API)")
    s.add_argument("--fail-on", choices=["low", "medium", "high", "critical"], help="exit 1 at or above this risk (for CI)")
    s.add_argument("--max-bytes", type=int, default=1_000_000, help="byte limit per input file")
    s.add_argument("--max-files", type=int, default=100_000, help="candidate input file limit")
    s.add_argument("--timeout", type=float, help="scan time budget in seconds, checked between files")
    s.add_argument("--certificates", action="store_true", help="parse PEM certificate algorithm and expiry metadata")
    s.add_argument("--ai-timeout", type=float, default=30.0, help="seconds per AI request")
    s.add_argument("--policy", type=Path, help="JSON severity and suppression policy")
    s.add_argument("--baseline", type=Path, help="prior findings.json for migration comparison")
    s.set_defaults(fn=_scan)

    r = sub.add_parser("report", help="summarize all results into results/SUMMARY.md")
    r.add_argument("--results", default="results")
    r.set_defaults(fn=_report)

    from .benchmark import ALGORITHMS

    b = sub.add_parser("bench", help="benchmark local cryptographic implementations")
    b.add_argument("--iterations", type=int, default=20)
    b.add_argument("--algorithms", choices=ALGORITHMS, nargs="+", default=ALGORITHMS)
    b.add_argument("--out", default="results/bench/benchmark.json")
    b.set_defaults(fn=_bench)

    d = sub.add_parser("dashboard", help="explore saved results in a local Streamlit interface")
    d.add_argument("--results", default="results")
    d.set_defaults(fn=_dashboard)

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        ap.exit(2, f"qailab: {exc}\n")


if __name__ == "__main__":
    main()
