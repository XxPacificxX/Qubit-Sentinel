# Test report

## Baseline

Clean main at 63fbaf807d2a3d0e8f36e440f7b7b8bcf1e74f3f passed all 13 existing tests on Windows and Python 3.12.16. A workspace-local pytest base directory resolved a host temporary-directory permission error. The original tests remain in the suite.

## Final local run

Windows 11 and Python 3.12.16 recorded **30 passed, 0 failed, 2 skipped** and **87% line coverage** (1,323 of 1,523 statements). The Windows token lacked symbolic-link creation privileges. The hard-link and property-based traversal tests passed. Linux CI also executes the symlink tests.

Scanner coverage was 94%, deterministic risk 98%, report formats 97%, policy 89%, and cross-platform file I/O 71% on Windows. Fidelity dataset and model coverage were 93% each, and QEC training coverage was 96%. The separate Streamlit smoke test rendered all four result tracks and their JSON downloads outside the pytest coverage run. Hypothesis 6.131.9 was used locally because Application Control blocked a native extension in the newer build.

Ruff, mypy (24 source files), and pre-commit configuration validation passed locally. The live Anthropic service and GPU execution were not exercised.

## Validation scope

- Existing surface-code algebra, PyMatching detector ordering, training model dimensions, fidelity dataset, demo scanner, and fake AI response tests.
- Regression and property tests for bounded paths, traversal, hard links, symlinks when privileges permit, rule aliases, deterministic IDs, report exports, standard-only gating, and baseline suppressions.
- Wilson endpoints, tied-rank Spearman, dataset fingerprint inputs, held-out data, seeded graph checkpoint recovery, Stim sampling, X.509 inventory, and cryptographic operation smoke tests.
- CycloneDX 1.6 and SARIF 2.1.0 reports from the bundled demo validated against their schemas.
- A fresh environment with the built wheel and no dependencies ran the scanner and emitted all six reports. The core did not install NumPy, PyTorch, Qiskit, Anthropic, or Streamlit.
- The dependency audit found no known vulnerabilities in the resolved local environment. Advisory coverage is limited to the installed packages and the service's published records.
- The initial Linux, macOS, and Windows GitHub runners each passed all 32 pytest cases, including the link tests. CodeQL passed. Runner-specific packaging and type-check findings prompted a follow-up change.

## Commands

~~~bash
python -m pytest --cov=qailab --cov-report=term-missing
python -m ruff check .
python -m mypy src/qailab
python -m pre_commit validate-config
python -m build
python -m pip_audit --local --skip-editable
~~~
