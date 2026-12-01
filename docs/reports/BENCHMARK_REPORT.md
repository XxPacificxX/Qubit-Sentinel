# Benchmark report

These smoke measurements used Windows 11 and Python 3.12.16 on CPU. The research environment included NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.15.0, PyMatching 2.4.0, Qiskit 2.6.2, Qiskit Aer 0.18.4, IBM Runtime 0.52.1, and scikit-learn 1.9.1. Timing is indicative for this host and workload.

## Surface-code decoding

A graph network trained at distance 3 and independent X-error probability 0.03 with 0.01 adjacent-pair events and 0.03 measurement-flip probability. The configuration used 4,096 training shots, 512 validation shots, three epochs, batches of 128, and seed 0. Evaluation used 4,096 independent shots per distance. The hybrid fell back to matching when the absolute logit was below 0.5. Matching used per-qubit marginal weights and independent edges.

| Distance | No decoding errors | PyMatching errors | Graph errors | Hybrid errors | PyMatching µs/shot | Graph µs/shot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1,056 | 537 | 1,056 | 1,056 | 0.55 | 124.75 |
| 5 | 1,795 | 805 | 1,795 | 1,795 | 13.84 | 295.58 |

The exact paired McNemar p-values for graph versus matching were 2.15e-79 and 7.78e-140 respectively. PyMatching achieved lower error rates on both test sets. Neither graph nor hybrid improved on no decoding in these runs. The timings include batched inference and exclude matcher construction and shot sampling. They reflect one training seed.

~~~bash
python -m qailab qec --model graph --backend numpy --distance 3 --pair-p 0.01 --eval-distance 5 --train-shots 4096 --validation-shots 512 --test-shots 4096 --epochs 3 --batch-size 128 --hybrid-threshold 0.5
~~~

## Circuit output fidelity

The FakeManilaV2 smoke run used 80 mirror circuits, 512 shots per circuit, maximum depth 12, seed 0, 60 circuits for fitting, three training folds, and 20 held-out circuits.

| Estimator | MAE | 95% bootstrap MAE interval | R² | Spearman |
| --- | ---: | --- | ---: | ---: |
| Training-set mean | 0.1081 | 0.0720–0.1441 | -0.113 | Undefined |
| Raw ESP | 0.0239 | 0.0158–0.0324 | 0.944 | 0.970 |
| Calibrated ESP | 0.0296 | 0.0189–0.0433 | 0.905 | 0.969 |
| Gradient boosting | 0.0447 | 0.0313–0.0609 | 0.816 | 0.930 |

Raw ESP had the lowest measured error on this split. The intervals bootstrap circuits under fixed predictions. The fake-device snapshot provides a local simulation experiment. Hardware and calibration drift require separate studies.

~~~bash
python -m qailab noise --circuits 80 --shots 512 --max-depth 12 --folds 3
~~~

A separate cross-device smoke run fit 24 Hellinger circuits from FakeManilaV2 and evaluated 24 independently generated circuits on FakeLimaV2. It used 256 shots per circuit, maximum depth 8, and seed 0. Held-out MAE was 0.0287 for calibrated ESP and 0.0437 for gradient boosting.

~~~bash
python -m qailab noise --circuits 24 --shots 256 --max-depth 8 --target hellinger --evaluation-backend FakeLimaV2
~~~

## Classical and post-quantum cryptography

In-process results use cryptography 50.0.2 and OpenSSL 4.0.3. Each operation had one warm-up and 20 timed iterations. Values are median microseconds. Encoded PKCS#8 and SPKI sizes are representative samples. A separate traced call estimates Python-managed allocation peaks. It excludes native allocation and was outside the timed loop.

| Objective | Algorithm | Key generation µs | Operations µs | Private/public key bytes | Signature or ciphertext bytes |
| --- | --- | ---: | --- | --- | --- |
| Signature | RSA-3072 PSS SHA-256 | 350,858.5 | Sign 3,575.1, verify 119.1 | 1,792 / 422 | 384 signature |
| Signature | ECDSA P-256 | 24.7 | Sign 59.3, verify 136.0 | 138 / 91 | 71 signature |
| Signature | Ed25519 | 32.0 | Sign 33.0, verify 96.2 | 48 / 44 | 64 signature |
| Signature | ML-DSA-65 | 221.9 | Sign 1,470.5, verify 326.6 | 54 / 1,974 | 3,309 signature |
| Key establishment | ECDH P-256 | 29.4 | One party's exchange 71.8 | 138 / 91 | — |
| Key establishment | ML-KEM-768 | 210.2 | Encapsulate 54.7, decapsulate 71.2 | 86 / 1,206 | 1,088 ciphertext |

The ECDH row measures one peer operation. ML-KEM records distinct sender and recipient operations. Key serialization choices and ECDSA signature lengths can vary. No SLH-DSA result was produced. The installed library exposed ML-KEM and ML-DSA.

~~~bash
python -m qailab bench --iterations 20
~~~
