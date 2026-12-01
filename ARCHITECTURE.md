# Architecture

The qailab CLI dispatches to optional modules on demand. It can scan and summarize reports with only the Python standard library.

| Module | Responsibility |
| --- | --- |
| qailab.files | Directory checks, bounded local file reads, and atomic output replacement |
| qailab.pqc | Static rules, Python AST enrichment, certificate metadata, local policy, SARIF, CBOM, and inventory reports |
| qailab.qec | Surface-code tasks, detector models, training checkpoints, and paired evaluation |
| qailab.noise | Circuit generation, Qiskit Aer snapshots, cache fingerprints, features, and predictive evaluation |
| qailab.statistics | Binomial intervals |
| qailab.benchmark | In-process measurements of vetted cryptographic implementations |
| qailab.dashboard | Loopback Streamlit viewer for local JSON results |

Scanner policy controls severity before report generation. AST extraction resolves unambiguous import aliases and literal parameters. Text rules remain useful for other languages and as a heuristic for Python. Scan inputs are treated as data. POSIX file reads traverse directory descriptors without following links. Windows file reads check the final opened path before reading. File writes use temporary files and replacement within the chosen output directory. Protect the containing directory from concurrent untrusted writers, especially on Windows.

Research commands persist configuration and actual metrics in JSON. QEC checkpoints add model, optimizer, scheduler, and RNG state. Dataset cache IDs capture the generation configuration and simulator dependency versions. The dashboard consumes this output with no training, external API, or hardware execution.
