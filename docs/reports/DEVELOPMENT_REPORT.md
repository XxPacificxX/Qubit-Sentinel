# Qubit Sentinel development report

## Executive summary

Qubit Sentinel 0.2 adds a locally bounded scanner, independent deterministic policy, reproducible research measurements, packaging extras, and GitHub validation. The initial checkout was clean at 63fbaf807d2a3d0e8f36e440f7b7b8bcf1e74f3f on main. It contained three CLI tracks, 13 baseline tests, no GitHub workflows, and a single heavyweight dependency installation. The baseline passed all 13 tests after moving the pytest temporary directory inside the workspace.

## Changes and comparisons

| Area | Initial behavior | Current behavior |
| --- | --- | --- |
| Scanner boundary | File reads followed links and exceeded stat-only limits when files grew | Bounded regular-file reads, path checks, and atomic report writes |
| Confidentiality and policy | Reports contained snippets. Claude received context and could affect CI gating | Rule metadata leaves the machine only after opt-in. Deterministic local rules and user policy govern gating |
| Inventory | Sequence IDs and a limited Python AST metadata pass | Fingerprint IDs, literal AST alias resolution, manifest and certificate inventory, policy, baseline tracking, and six report formats |
| QEC | Fixed-geometry models, seed offsets, symmetric plotting of interval half-widths | Graph and hybrid decoders, independent streams, saved configuration and checkpoints, Wilson endpoints, paired tests, and geometry transfer |
| Fidelity | Cache keyed by backend and target, tied values assigned different ranks | Generation fingerprint includes settings and versions, tie-averaged rank metrics, baseline and bootstrapped MAE, fold and cross-device options |
| Distribution | Simulation and ML dependencies required even for a scan | Standard-library core with research, benchmark, dashboard, development, and AI extras |

Source modules remain grouped by domain. Shared path-boundary and statistics helpers serve the CLI and research tracks. Dashboard code reads local saved artifacts. Package and project metadata retain the MIT license.

## Methodology and results

All measured research and microbenchmark workloads used local CPU execution. QEC used synthetic distance-3 and distance-5 memory data with pair flips. The graph decoder had 1,056 errors against PyMatching's 537 at distance 3, and 1,795 against 805 at distance 5, out of 4,096 independent shots per distance. The fake-device fidelity experiment had 20 held-out circuits. Raw ESP achieved MAE 0.0239, calibrated ESP 0.0296, and gradient boosting 0.0447. The crypto benchmark verified operation round trips and measured six algorithm and parameter configurations.

The old README's QEC figures and fidelity metrics were results from earlier runs. The previous rank implementation could mismeasure ties. The current report presents fresh measured results and supplies the commands and dependency versions needed to reproduce them. See the [benchmark report](BENCHMARK_REPORT.md).

## Tests and security

See the [test report](TEST_REPORT.md) for measured pass, skip, and coverage results and the [security report](SECURITY_REPORT.md) for the baseline findings and mitigations. Validation uses synthetic or public repository fixtures. The dependency advisory check applies to the resolved local environment and the advisory service's available records.

## Dependencies

Core dependencies on the scientific stack were moved to the qec and noise extras. IBM Runtime supplies fake-device simulation data. The benchmark extra adds cryptography. Streamlit and Anthropic remain opt-in. Testing and maintenance use pytest, pytest-cov, Hypothesis, Ruff, mypy, build, pip-audit, and pre-commit. The workflow separates dependency checks from test and CodeQL permissions.

## Limitations and next research

The scanner is heuristic, and certificate parsing reports offline public metadata. Reports need review before sharing. Always check authorization, organizational terms, and data-handling constraints. The toolkit provides no endorsement or formal validation.

The graph benchmark used one seed and an independent-edge matching baseline under correlated noise. The fidelity run used a simulator snapshot. Runtime and memory vary by host, and Python-traced memory excludes native allocations. GPU tests, hardware execution, time-indexed drift studies, and SLH-DSA measurements remain on the [roadmap](../../ROADMAP.md).

## Reproduction

Install the qec, noise, stim, benchmark, and dev extras. Run the checks in [CONTRIBUTING.md](../../CONTRIBUTING.md) and use the exact command lines in the [benchmark report](BENCHMARK_REPORT.md). Use an isolated environment, control thread counts when comparing timings, and record dependency versions with results.

## References

- NIST [FIPS 203](https://csrc.nist.gov/pubs/fips/203/final), [FIPS 204](https://csrc.nist.gov/pubs/fips/204/final), and [FIPS 205](https://csrc.nist.gov/pubs/fips/205/final).
- [PyMatching](https://github.com/oscarhiggott/PyMatching) and [Stim](https://github.com/quantumlib/Stim).
- [Qiskit Aer](https://github.com/Qiskit/qiskit-aer) and [IBM Runtime fake provider](https://github.com/Qiskit/qiskit-ibm-runtime/tree/main/qiskit_ibm_runtime/fake_provider).
- [CycloneDX 1.6 JSON reference](https://cyclonedx.org/docs/1.6/json/) and [GitHub SARIF support](https://docs.github.com/en/code-security/reference/code-scanning/sarif-files/sarif-support).
