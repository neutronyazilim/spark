# Kaggle T4 experiment, version 2

The private `naevui/notebook7f46d35264/2` job completed successfully using
committed source `8de938d`. Both native CUDA fixture suites passed on Tesla T4
SM75. The pinned original GGUF passed its exact 5,993,834,848-byte size and
SHA256 verification. The original teacher and all candidates kept all 64
projection layers plus the output head resident on device 0. CPU embeddings,
FP32 auxiliary operations and recurrent/KV state are not included in that
projection residency statement. The second T4 was unused.

Four independent held-out sequences contain 101 scored positions. Calibration
uses eight different sequences with a global 128-record cap per projection;
therefore later calibration tokens may not contribute. This small corpus is a
diagnostic and does not establish general model quality.

| Candidate | Complete serialized bytes | Held-out perplexity | KL from original |
| --- | ---: | ---: | ---: |
| Original teacher | 5,993,834,848 | 32.359764 | — |
| Five-bit vector books | 2,953,509,888 | 12334.818305 | 6.820785 |
| Affine reconstruction | 2,984,705,024 | 1450.176512 | 4.966149 |
| Sensitivity-selected six-bit upgrades | 3,299,957,760 | 1298.008288 | 4.769274 |
| Original precision in boundary blocks | 3,267,461,888 | 697.981658 | 4.370642 |

Every compressed artifact meets the 3,300,000,000-byte ceiling. None recovers
usable quality. The affine, mixed and boundary candidates immediately emit EOS
on both generation probes; their accepted decoding rates are null. The raw
vector candidate emits repetitive incorrect text, so its approximately 2.6
tok/s is not an accepted-quality performance result. No 40–45 tok/s result is
established. The boundary result is worse than the earlier local diagnostic
574.226608 result under different calibration, so it is not a quality advance.

Codebook learning took 130.86 s, affine reconstruction 48.79 s and the 400-matrix
mixed-precision sweep 219.88 s. These are phase wall times including their I/O,
not isolated kernel benchmarks. Original corpus evaluation took 53.20 s;
compressed corpus evaluations took 49.97–60.42 s. Those times include full
logit serialization and must not be presented as decoding throughput.

The next implementation samples 16 tail tokens from each training sequence,
after warming its complete original prefix. It also evaluates refitting and
remaining-budget six-bit allocation on top of boundary protection. A batched
native PTX calibration path was added and checked against scalar calculations
for all supported index widths, affine frames and 33 distinct samples. Its
larger HtoD upload exposed an ordering race with the nonblocking compute
stream; an explicit legacy-upload-stream synchronization fixes it. A real GPU
regression test passes. No isolated speedup is claimed. This implementation
was not part of the completed version 2 run and requires its own T4 validation.

The run still uses per-projection affine fitting, not full nonlinear layer
reconstruction. Standalone archive loading without the source GGUF, broader
quality evaluation, hierarchical 262K context and native MTP remain unfinished.
