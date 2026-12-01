<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/banner-dark.svg">
    <img alt="Qubit Sentinel" src="docs/logo/banner-light.svg" width="560">
  </picture>
</h1>

Qubit Sentinel is a Python research toolkit for surface-code decoding, circuit output fidelity simulation, and defensive cryptographic inventory. The base install contains the offline scanner and report CLI. Research, benchmarking, dashboard, and AI integrations are optional.

| Command | Function | Installation |
| --- | --- | --- |
| scan | Local source, configuration, and manifest inventory with migration reports | pip install -e . |
| qec | Transformer, MLP, and graph decoders with PyMatching comparisons | pip install -e ".[qec]" |
| noise | Qiskit Aer simulation with classical and learned fidelity estimates | pip install -e ".[noise]" |
| bench | Local classical and post-quantum cryptographic microbenchmarks | pip install -e ".[benchmark]" |
| dashboard | Inspect saved results and download reports in Streamlit | pip install -e ".[dashboard]" |
| report | Summarize saved runs from the CLI | pip install -e . |

## Quick start

With Python 3.10 or newer, clone the repository and use an isolated Python environment. Run the examples below from the checkout.

~~~bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux or macOS: source .venv/bin/activate
python -m pip install -e .
python -m qailab scan examples/demo_app
python -m qailab report
~~~

The bundled demo contains intentionally weak patterns and placeholder PEM text. Use it as static scan input. Run the full tests with the research dependencies installed.

~~~bash
python -m pip install -e ".[qec,noise,stim,benchmark,dev]"
python -m pytest
~~~

## Cryptographic inventory

~~~bash
python -m qailab scan path/to/authorized/source --out results/pqc --fail-on high
python -m qailab scan path/to/authorized/source --out results/pqc-next --baseline results/pqc/findings.json
~~~

The scanner reads local regular files, skips symlinks, junctions, detected hard links, and common build directories, and never imports the inspected project. It combines Python AST call analysis with inventory rules for additional languages and selected manifests. Use a locally controlled checkout and keep the output directory outside the scan root when possible. The reports include relative file names, rule metadata, and public certificate attributes when requested. Source excerpts are omitted.

Use the optional --certificates flag with the benchmark extra to parse PEM certificate public-key metadata, signature OIDs, and expiration dates. PEM markers and certificate data alone provide no trust-chain result. Exit status 1 indicates that an unsuppressed result met --fail-on. Status 2 indicates a scan budget limit or a request error. Configure --max-bytes, --max-files, and --timeout for resource budgets. Timeout checks occur between candidates.

The scanner writes findings.json, findings.csv, report.html, report.md, scan.sarif, and cbom.cdx.json. Use --policy for a JSON object with severity (rule ID to severity) and suppressions (finding ID to a written justification). Suppressed findings remain visible in the local inventory and are excluded from gating and SARIF. Compare baselines from the same project and inventory settings. IDs are based on relative path, rule, algorithm family, and occurrence, so a rename or insertion of the same rule and family earlier in the file can change them. The indicator score is the share of active PQC indicators among detected PQC and quantum-migration indicators. It is project-specific and depends on scanner coverage.

Migration guidance references [FIPS 203 for ML-KEM](https://csrc.nist.gov/pubs/fips/203/final), [FIPS 204 for ML-DSA](https://csrc.nist.gov/pubs/fips/204/final), and [FIPS 205 for SLH-DSA](https://csrc.nist.gov/pubs/fips/205/final). Review protocol support, security objectives, and deployment constraints before choosing parameters.

Install the llm extra and pass --llm to request a paid Anthropic review. It sends rule descriptions and hashed finding IDs, with no paths or excerpts. The local JSON stores the optional response. Local severity, standard guidance, and policy gating are deterministic. Live provider access requires your own configured credentials.

## Quantum error correction

~~~bash
python -m qailab qec --backend numpy --model graph --distance 3 --eval-distance 5 \
  --pair-p 0.01 --hybrid-threshold 0.5 --epochs 3 --train-shots 4096 --test-shots 4096
~~~

Install the stim extra and select --backend stim for circuit-level memory experiments. The NumPy backend supports an independent X-error rate, an independent measurement-flip rate, and correlated adjacent-pair X events. PyMatching uses independent-edge marginal weights on that pair-error model. Models train on independent seeded shot streams for training, validation, and evaluation. The graph model supports cross-distance evaluation. The benchmark includes no-decoding, PyMatching, neural decoding, and an optional logit-gated hybrid. It records Wilson intervals, a paired exact McNemar test, and batched timing. GPU is selected with --device cuda. Resume a locally generated checkpoint using the same command plus --resume.

## Circuit output fidelity

~~~bash
python -m qailab noise --circuits 80 --shots 512 --max-depth 12 --folds 3
python -m qailab noise --target hellinger --evaluation-backend FakeLimaV2 --reuse
~~~

The Aer simulator uses fake-device calibration snapshots. Mirror labels are all-zero return probabilities. Hellinger labels compare ideal and simulated measurement distributions. Neither measures physical hardware fidelity directly. Results include a training mean, raw expected success probability (ESP), calibrated ESP, and gradient boosting. Reported MAE intervals bootstrap test circuits and describe sampling variability of the fixed predictions. Training-only folds and an independent second simulated backend are optional. Cache IDs include generation settings and dependency versions. The simulation command performs no hardware submission.

## Benchmarks and dashboard

~~~bash
python -m pip install -e ".[benchmark,dashboard]"
python -m qailab bench --iterations 20
python -m qailab dashboard
~~~

Benchmark reports group results by cryptographic objective and record operation latency, representative encoded sizes, and Python-tracked allocation peaks. The Streamlit app binds to loopback and reads saved results. Current smoke measurements and run commands are in the [benchmark report](docs/reports/BENCHMARK_REPORT.md).

## Troubleshooting and project policies

- Use python -m qailab if the entry-point executable is unavailable.
- On Windows, a short environment path can help with deep Qiskit wheel paths. If Stim cannot load, select --backend numpy for phenomenological simulation.
- Results, weight files, and checkpoints belong in local output directories. Keep reports private when they include confidential paths or inventory information.

[Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Responsible use](RESPONSIBLE_USE.md) · [Roadmap](ROADMAP.md) · [Development report](docs/reports/DEVELOPMENT_REPORT.md) · [MIT license](LICENSE)
