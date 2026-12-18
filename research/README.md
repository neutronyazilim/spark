# Spark low-bit research tools

This is the first implementation milestone for Bonsai 2.5 research. Full Bonsai
2.5 inference, a useful model below 3,000,000,000 bytes, a hierarchical production
cache and native MTP verification are **not yet implemented or demonstrated**.
Existing inference commands remain available; `cargo run` defaults to `spark`.

Build the independent native research binary:

```sh
cargo build --release --bin spark-research
```

Inspect every tensor's actual storage, metadata, attention layout and cache costs
without initializing CUDA, allocating a KV cache or expanding model weights:

```sh
target/release/spark-research audit MODEL.gguf > audit.json
# A bounded header download needs the actual complete object's byte length:
target/release/spark-research audit HEADER.gguf --object-bytes 5993834848
# This requires the complete source and scans every PTQ1 tensor:
target/release/spark-research audit MODEL.gguf --scan > distributions.json
```

The scan reports signed trit counts, adjacent correlations, empirical marginal
and first-order conditional entropy, scale-bit statistics, and complete SQ0_8
container cost. Entropy is a source statistic, **not a proof** of the best possible
lossless compressor. Conditional modeling, longer correlations and tensor/layer
structure may offer other reductions. Scales, header, directory and padding all
count against the byte budget.

Convert all PTQ1 matrices losslessly while preserving raw FP32 tensors and the
complete original tokenizer/architecture metadata:

```sh
target/release/spark-research pack MODEL.gguf MODEL.sqs --budget-bytes 3000000000
# Omitting the budget permits an experimental file larger than the target.
target/release/spark-research verify MODEL.gguf MODEL.sqs
```

Conversion uses one decoded 4096-weight tile and an offset table, never a decoded
matrix. The source is read-only mmap storage. Size planning occurs before output
creation. Output is written to an exclusively created partial file, flushed and
published without overwriting an existing destination. Verification compares
every signed trit, every FP16 scale bit (also for zero-scale groups), every copied
raw tensor byte and every original GGUF header byte. Checksums are not part of v1;
structural validation alone does not establish file integrity.

SQ0_8 is a provisional research name. v1 is lossless and does **not** promise 0.8
bits/weight. It selects all-zero, exact bipolar, dense ternary or sparse ternary
encoding independently for each tile. Binary encoding is used only when there
are no zero trits, so it introduces no ternary-to-binary loss. See
[SQ0_8.md](SQ0_8.md) for the complete binary layout. `spark run` does not yet load
this experimental container.

`quant::budget::allocate` searches measured tensor candidates under a complete
byte budget using a Pareto frontier. Candidates carry distortion, sensitivity
and a lossless flag; protected tensors require lossless choices. Fixed model
metadata overhead is explicit. The state cap fails rather than silently changing
an exact search into a heuristic. Calibration, candidate training and layer
reconstruction are not implemented.

`quant::validation::LogitComparison` accumulates baseline/candidate perplexity,
KL divergence and top-token agreement without retaining all positions. To
compare traces produced from matched inference runs:

```sh
target/release/spark-research compare-logits reference.jsonl candidate.jsonl
```

Each line is `{"position":0,"target":42,"logits":[0.1,0.2,...]}` with the complete
vocabulary. Both files must have identical, increasing position IDs and targets.
No real Bonsai logit baseline has been produced yet. These metrics do not replace
coding, reasoning, instruction-following or long-context retrieval evaluations.

Run validation:

```sh
cargo test --all-targets
cargo clippy --all-targets -- -D warnings
# GPU tests require actual device access, not a sandbox without /dev access:
cargo test --test cuda_ternary -- --nocapture
cargo test --test cuda_sq0_8 -- --ignored --nocapture
```

`CudaSqMatrix` uploads a validated compressed frame once, budgets allocations
against `cuMemGetInfo` including a caller reserve, and owns allocations/modules
through RAII cleanup. Its handwritten SM 8.6 PTX consumes the compressed frame
directly. Host-facing `gemv` includes activation/output copies and synchronization.
The sparse rank scan and dense digit decoding are correctness prototypes; no
throughput target is claimed. The older CUDA test returns early without CUDA;
the explicit SQ test fails if CUDA is unavailable.

`model::online_attention::PartialAttention` is the f64 scalar reference for
merging disjoint attention partitions with stable max/mass/weighted statistics.
It is tested across 262,144 samples, including an early attended token and a hot
suffix. This is a numerical primitive, not a complete hierarchical cache or a
long-context model-accuracy result. No token selection or eviction is involved.

See [LOG.md](LOG.md) for observations, failures, limitations and next experiments.
Official model snapshots and license attribution are under `upstream/`; derived
metadata and measurements are under `results/`. Large model files are ignored by
Git. Downloaded model weights remain Apache-2.0, separate from Spark's MIT code.

For a complete isolated released-matrix comparison on an accessible SM 8.6 GPU:

```sh
target/release/spark-research check-gpu MODEL.gguf blk.0.ffn_gate.weight
```

This verifies all converted trits/scales and compares direct compressed GPU GEMV
with the PTQ scalar reference. Its synthetic activations and host-call timing
are explicitly **not** a language-model inference benchmark.
