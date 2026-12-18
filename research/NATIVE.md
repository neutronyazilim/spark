# Native Bonsai 2.5 checkpoint — 2026-12-18

The serialized model limit has since been clarified: 3 GB is preferred and
3,300,000,000 bytes is the upper limit when quality improves. This is separate
from the runtime's VRAM reserve. The measurements below retain the earlier 3 GB
checkpoint; current experiments are described in [QUALITY33.md](QUALITY33.md).

Original-model inference now works in Spark. This continuation implements FP32
recurrent alpha/beta projections, release-specific signed Hadamard transforms,
inverse embeddings, grouped recurrent value-head output and native Unicode BPE
pretokenization. It fixes pending-token positions across decoding and turns.
The runtime, quantizer and kernels use Rust and handwritten PTX; no external ML
runtime or inference engine is used. `fancy-regex` supplies the release's Unicode
pretokenizer expression; BPE and all model math remain native Spark code.

The source is the official `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` PTQ release,
revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf`. Its SHA256 is
`929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` and its
actual length is 5,993,834,848 bytes. The validated lossless SQ0_8 reference
remains 6,256,371,200 bytes and fails the size target. No further simple lossless
repacking experiment was performed.

## Numerical and generation checks

Ten multilingual, numeric, code, combining-mark and ChatML tokenization fixtures
match token IDs derived from the official tokenizer. The signed transforms also
have independent dense-matrix and round-trip tests. Twelve teacher-forced ChatML
positions give CPU/hybrid mean directional KL 0.000007853699 and 100% top-token
agreement (perplexity 25.510386 versus 25.508429). This checks two native execution
paths; it is not an independent full-model oracle from the release runtime.

The original model generated `Hello! How can I help you today`, answered `4`
for `2 + 2`, and emitted the requested Python `add(a, b)` function. That function
passed three restricted-AST arithmetic checks. These are short fixed smoke
tests, not broad instruction, reasoning or coding benchmarks. An independent
build exported from the staged Git index, excluding pre-existing unrelated
workspace edits, also reproduced the original answer `4` and the mixed archive
immediate-EOS failure. Actual prompts,
IDs, timing, output and comparisons are under [results/bonsai25-native](results/bonsai25-native).

## Complete lossy archives and quality

All archive sizes below are actual filesystem lengths. Each includes the original
GGUF header/tokenizer metadata, tensor directory, alignment, original FP32 auxiliary
tensors, protected original embeddings/output head, codebooks, scales and indices.
Hashes are in [vector-artifacts.json](results/bonsai25-native/vector-artifacts.json).

| Candidate | Complete bytes | Separate math-prompt PPL | Mean KL vs original | Top-token agreement |
|---|---:|---:|---:|---:|
| Original PTQ | 5,993,834,848 | 74.67994 | 0 | 100% |
| Learned VQ5 | 2,953,509,888 | 4266.0139 | 5.5968 | 0% |
| VQ5 + affine projection reconstruction | 2,984,705,024 | 591.1397 | 3.7625 | 37.5% |
| Mixed VQ5/VQ6 + reconstruction, optimized kernel | 2,999,302,144 | 601.7559 | 3.7914 | 37.5% |

These are only 24 matched teacher-forced prompt positions, separate from the
calibration prompt. They are insufficient to estimate general model perplexity.
Every lossy candidate fails useful-quality validation. The mixed candidate emits
immediate EOS on the simple math generation prompt; its output is empty. No
quality-preserving compression or useful 3 GB model is claimed. On the earlier
12-position hello trace, raw VQ5 PPL was 28,991.98 versus original 25.51, with
zero top-token agreement. Different prompts must not be mixed into one table.

Training uses scale-squared weighted Lloyd clustering over the finite 6,561
possible eight-trit patterns. Sixteen, 32 or 64 learned vectors give 4/5/6 index
bits per eight weights, plus original FP16 group-of-128 scales. VQ5's backbone
uses 0.625 index bits plus 0.125 scale bits per weight, excluding small books and
protected tensors. The measured whole-model bytes, rather than this rate, decide
whether an experiment fits. All 400 unprotected PTQ projections were trained;
normalized weight SSE was about 0.4584, already a substantial loss.

Native activation capture recorded 20 original-model input/output pairs per
projection from one fixed Python-add prompt. Affine reconstruction fits each
output row's gain/bias on ten samples, selects corrections on five and reports
five held-out samples. Gain uses ridge regularization and a [0.25, 4] clamp.
Aggregate held-out projection NMSE improved from 0.30610 to 0.17704. This is
per-projection affine correction, **not full nonlinear transformer-layer
reconstruction**. The single-prompt sample coverage is a major limitation.

Sensitivity refinement probes 16 distorted projections with 64-vector books and
runs exact discrete Pareto allocation under the complete 3 GB budget. Fifteen
upgrades fit. Its operator proxy improves while full-model math PPL becomes
slightly worse than affine VQ5. The proxy does not capture propagated nonlinear
error. The earlier mixed trace used partial 59-layer offload and PPL 602.88;
the optimized all-64-layer run above uses AVX/FMA auxiliary math and different
floating-point accumulation. Both fail quality. Codebooks conditioned on
activation covariance and nonlinear block reconstruction are still needed.

## Runtime, headroom and performance limits

The native SM 8.6 fused kernel directly reads packed indices, FP32 codebooks and
FP16 scales. Each lane processes eight weights with vector loads and eight FMAs;
no dense matrix is expanded. It supports all three index widths and optional
reconstruction gain/bias. Real-device scalar comparisons cover all widths,
repeated uploads and an odd-shaped 5 × 1408 affine frame.

VRAM availability is queried after context, modules and execution buffers exist.
Default reserve is 256 MiB = 268,435,456 bytes. `SPARK_GPU_RESERVE_MIB` is clamped
to 200,000,000–300,000,000 bytes after conversion. This research-backend reserve
is independent of the clarified 3.3 GB serialized model allowance. Weight uploads
are bounded by both remaining memory and 3,000,000,000 bytes. Other graphics applications were left running.

With this reserve the mixed candidate has all 64 compressed projection layers
and the protected output head resident: 2,604,998,656 weight bytes. Embeddings,
FP32 auxiliary operators, recurrent states and KV cache still execute/reside on
CPU. This is **projection residency**, not a fully resident model graph. Runtime
currently opens the original GGUF plus the vector archive overlay; although
protected bytes exist inside the complete archive, archive-only binding is not
implemented. No standalone sub-3 GB process footprint is claimed.

The original model offloads about 30–32 layers plus its output head under the same
cap, so it remains slow. Its 17-token Python answer measured 0.4597 emitted tok/s,
36.98 s decoding and 65.16 s prefill; model loading and tokenization are excluded.
This is a short smoke sample with CPU fallback and competing graphics usage.
The first sampled token uses cached prefill logits. EOS is excluded from emitted
counts; fewer than two emitted tokens produce a null decoding rate. In particular,
immediate EOS must never be reported as thousands of accepted tokens per second.
Historical original-answer reports have corrected derived EOS accounting while
retaining their original raw timings and token IDs.

After kernel and AVX changes, the unusable mixed candidate's short teacher-forced
positions typically took 0.23–0.43 s after cold setup. These are not sustained
accepted generation or MTP throughput. Eight-position cold-inclusive operator
profiling reports QKV 45.6%, attention/recurrent work 15.0%, FFN gate/up 16.5%,
RMSNorm 8.3%, FFN down 8.1% and output head 2.4%. Copies and synchronization are
included in host GEMV calls. The profiler does not independently isolate PCIe
bytes, device bandwidth or per-kernel execution time. The 40–45 tok/s target is
unmet and cannot be inferred from isolated kernels or these short traces.

The device is an RTX 3050 Laptop 4 GiB, SM 8.6, on an i5-12450H host with about
16 GB RAM. This session's reported GPU power cap is 60 W. Neither 70 W operation
nor dedicated idle-device conditions were established.

## Formats and reproducibility

`SPARKVQM` archive v1 has a 64-byte little-endian header, exact original GGUF
header, one 32-byte directory entry per original tensor and 256-byte aligned
payloads. Entries contain tensor index, payload offset, length and raw/vector
codec ID. The header stores version/count, original header length, directory
offset, data start, complete length and two zero reserved u64 fields. Raw protected
payloads are original bytes. The mmap loader validates source header identity,
all tensor shapes/ranges, padding and encoded frames. Files have no embedded
cryptographic checksums; retain the external artifact SHA256 manifest.

A vector frame starts with `SPKVQ01\0` and a 64-byte header. At byte offsets
8/12/16/20 are u32 version, dimension 8, book size and index bits; offsets
24/32/40/48/56 hold u64 rows, columns, scale-group count, scale offset and index
offset. The K × 8 FP32 book follows the header, followed by original FP16 scales,
32-byte alignment and little-endian packed indices. Version 2 appends row gains
then row biases as FP32 arrays after aligning the index-stream end to 16 bytes.
Frame lengths, padding, finite books/scales/affine values and shape divisibility
are validated before native SIMD or PTX execution. Training and conversion work
one tensor at a time without expanding the full model into FP32.

```sh
cargo build --release --offline --bin spark-vq --bin spark-eval --bin spark-research
# Keep MODEL pointing at the complete official PTQ1_0 file.
target/release/spark-vq pack "$MODEL" candidate.svq > training.json
# Default policy protects token_embd.weight and output.weight, uses 5-bit
# indices, ten Lloyd iterations and an exact complete-file 3,300,000,000-byte cap.
# Set policy budget_bytes=3000000000 to reproduce the earlier preferred-size trial.
SPARK_CAPTURE_DIR=research/work/spark-calibration SPARK_CAPTURE_MAX_SAMPLES=20 \
  target/release/spark-eval trace "$MODEL" calibration-tokens.json original.jsonl hybrid
target/release/spark-vq reconstruct "$MODEL" candidate.svq research/work/spark-calibration \
  affine.svq > reconstruction.json
target/release/spark-vq refine "$MODEL" affine.svq research/work/spark-calibration \
  reconstruction.json mixed.svq > allocation.json
SPARK_VQ_MODEL=mixed.svq target/release/spark-eval trace \
  "$MODEL" heldout-tokens.json candidate.jsonl hybrid
target/release/spark-research compare-logits reference.jsonl candidate.jsonl
SPARK_VQ_MODEL=mixed.svq SPARK_EVAL_PROFILE=1 target/release/spark-eval generate \
  "$MODEL" prompt.txt output.json hybrid 32
cargo test --offline --all-targets
cargo clippy --offline --all-targets -- -D warnings
cargo test --release --offline --test cuda_vector -- --ignored --nocapture
```

Use fresh output paths; archive creation/refinement refuses overwrites. Current
`reconstruct` and `refine` accept an optional final byte budget; `refine` also
accepts a probe count (default 400). Pass `3000000000 16` to reproduce the earlier
small refinement sweep. Store large calibration/logit files on disk under the
ignored `research/work/`, since `/tmp` may be RAM-backed. JSON
policies accept `default_bits`, `tensor_bits`, `protected`, `iterations` and
`budget_bytes`; inspect `quant::vector_archive::Policy` for the exact schema.
Record full-model logits and actual serialized bytes after each candidate,
including failed experiments. Small trace summaries and prompts are committed;
large vocabulary traces, calibration records and model binaries remain local.

## Remaining objectives

A preflight now derives exact FP32 host KV/recurrent/convolution cache size and
rejects allocations above available host RAM with a separate 512 MiB host reserve.
It preserves the requested context in its error instead of silently shortening
it. The 262,144-token exact cache would require 34,516,631,552 bytes and is rejected
before allocation on this machine. The existing online softmax partition merge
is a tested primitive; quantized hierarchical cache tiers, paging, all-context
attention integration, retrieval validation and MTP execution/verification/
rollback remain unfinished. Seven-context performance/quality benchmarks remain
explicitly unrun in `results/bonsai25-benchmark-status.json`.

Before further rate tuning, improve calibration diversity and implement actual
activation-aware vector/code assignment with block-level nonlinear reconstruction.
Retain the affine candidate as the lowest measured KL baseline; reject proxy-only
mixed upgrades when held-out full-model quality regresses. Then optimize the
remaining host projection/rotation and synchronization overhead against actual
accepted generation, and integrate hierarchical KV and native MTP.
