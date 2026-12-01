# Security report

## Findings and changes

| Observed on baseline | Change |
| --- | --- |
| File symlinks passed a following stat and read operation | Bounded regular-file reads, link and reparse point checks, POSIX no-follow descriptors, and Windows final-handle path verification |
| Model-supplied severity controlled report sorting and the CI exit status | Local deterministic severity and explicit policy drive reports and CI gates |
| AI review re-read raw source and transmitted file paths and context | Allowlisted built-in metadata and hashed IDs only, with opt-in and a per-request timeout |
| Reports included raw source snippets, and fixed output names were opened directly | Rule descriptions substitute for excerpts. Report writers replace entries atomically. HTML and CSV render untrusted fields defensively |
| Sequential IDs shifted with unrelated findings | SHA-256 IDs keyed by relative file, rule, family, and occurrence |
| Certificate markers assumed RSA or ECDSA. PQC library mentions were presented as active deployments | Generic markers are inventory evidence. The optional PEM parser returns only public algorithm and expiry metadata |
| Dependency checks and protected review workflows were absent | Added dependency auditing, CodeQL, CI, and a review branch |

A scan of the six bundled demo files found 18 indicators. Two were critical, a weak 1024-bit RSA configuration and the synthetic private-key marker. Nine were high, three medium, one low, and three informational. The sample indicator score was 20.0, based on three PQC and 12 quantum-migration indicators.

The tracked PEM example is placeholder text inside a PEM envelope. Repository checks inspected Git history for common credential markers and checked staged additions before publication. Secret pattern checks are heuristic. MIT licensing is retained.

The first GitHub Actions audit flagged the runner-provided setuptools 78.1.0. The follow-up requires setuptools 84.1 or newer in builds and upgrades the audit runner before scanning. It checks the upstream PyTorch release separately because the CPU wheel has a local version suffix that the PyPI advisory backend skips. See the [setuptools advisory](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w).

Remaining limitations include heuristic rule matching, incomplete language and manifest coverage, scanner blind spots around inaccessible inputs, and directory-mutation risks on shared output paths. PEM metadata does not establish trust or revocation status. The readiness indicator is specific to this project. External AI outputs require human review.
