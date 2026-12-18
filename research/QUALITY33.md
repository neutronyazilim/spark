# Quality recovery within 3.3 GB — 2026-12-18

The preferred serialized size is 3,000,000,000 bytes. The authorized upper limit
is now **3,300,000,000 bytes**, including metadata, protected tensors, books,
scales, reconstruction parameters and padding. The extra allowance concerns
model size; it is separate from the runtime's existing VRAM reserve. This work
continues on `codex/bonsai25-quant-research` and uses native Rust/PTX model math,
training, reconstruction and execution.

## Precision sweep

The earlier 3 GB allocation probed only 16 projections. This sweep trained and
measured 6-bit alternatives for all 400 unprotected projections, starting from
the 2,984,705,024-byte affine VQ5 archive. It uses the original 20-sample
calibration set and the same scale-weighted learned codebooks. Exact discrete
Pareto allocation selected 341 upgrades under the complete-file ceiling.

The resulting archive is **3,299,954,688 bytes**, leaving 45,312 bytes below the
ceiling. It includes protected original embeddings/head and raw FP32 auxiliaries.
Training/allocation/publication took 151.206 s, with observed peak child RSS
2,960,204 KiB. This RSS includes mapped files during offline processing and is
not inference peak RAM. Candidate frames are spooled to disk one at a time and
selected frames are rewritten from read-only mappings, avoiding a multi-GB
candidate heap. The planner retains its explicit state-cap failure behavior.

On the earlier separate 24-position math-prompt trace:

| Candidate | Complete bytes | PPL | KL vs original | Top-token agreement |
|---|---:|---:|---:|---:|
| Original PTQ | 5,993,834,848 | 74.67994 | 0 | 100% |
| Earlier affine VQ5 | 2,984,705,024 | 591.1397 | 3.7625 | 37.5% |
| Earlier small mixed sweep | 2,999,302,144 | 601.7559 | 3.7914 | 37.5% |
| Full mixed sweep, 3.3 GB budget | 3,299,954,688 | 453.0172 | 3.5235 | 29.17% |

The larger file improves PPL and KL while top-token agreement drops on this tiny
trace. It still generates immediate EOS for the simple arithmetic prompt. This
is an improvement in some diagnostic metrics, not recovered useful quality.

## More varied calibration and affine reconstruction

Native `spark-eval calibrate` now resets model state between independent texts.
Four short arithmetic, Python, translation and instruction sequences produced
95 original-model input/output records for each of 400 projections. These are
still very small calibration data. No quantized teacher or external ML runtime
is used. The fitter uses 47 training, 24 tuning and 24 held-out records.

Reconstruction fits an additional affine correction to the mixed archive's
existing output and composes it algebraically: `new_gain = old_gain * gain` and
`new_bias = old_bias * gain + bias`. Version 2 frames keep exactly one gain/bias
pair per output row. The archive remains **3,299,954,688 bytes**; no extra affine
arrays or hidden files are excluded from its cost. Composed parameters and
finite values are validated before publication.

On the held-out calibration records, aggregate projection-output NMSE improves
from 0.1528688 to 0.1213210. The baseline already includes the earlier 20-sample
affine correction and mixed precision. These numbers must not be compared as if
they were measured on the original single-prompt sample distribution. This is
per-projection affine reconstruction, not nonlinear transformer-layer training.

## Independent full-model quality protocol

A second four-query dataset is separate from calibration: different arithmetic,
Python doubling, an ASCII Turkish translation example and a JSON response.
Native `spark-eval corpus` resets all model state for each sequence and writes
complete vocabulary logits for matched targets with globally increasing position
IDs. A regression fixture compares every recorded logit with fresh independent
sessions, including the first token after a sequence boundary.

Full-model original/candidate comparisons, generation failures, residency and
per-sequence timings are recorded under
[results/bonsai25-quality33](results/bonsai25-quality33). Corpus summary
self-comparisons have zero KL by construction and do not establish candidate
quality; use the paired `*-comparison.json` files. Four short queries cannot
establish broad reasoning, coding, instruction or language quality. These are
teacher-forced diagnostics, not accepted generation throughput.

The four sequences contain 105 tokens and provide **101 matched scored
positions**, with all recurrent/KV state reset between them. Results are:

| Candidate | Complete bytes | PPL | KL vs original | Top-token agreement |
|---|---:|---:|---:|---:|
| Original PTQ | 5,993,834,848 | 32.35977 | 0 | 100% |
| affine3 | 2,984,705,024 | 1027.9918 | 4.4923 | 25.74% |
| mixed33 | 3,299,954,688 | 865.5191 | 4.3161 | 20.79% |
| mixed33-diverse | 3,299,954,688 | 865.8702 | 4.3948 | 21.78% |
| exact-recurrent-qkv | 3,295,284,224 | 1040.0544 | 4.3608 | 25.74% |
| exact-full-attention | 3,191,847,936 | 1050.9505 | 4.5195 | 21.78% |
| exact-boundary-blocks | 3,267,461,888 | 574.2266 | 4.0371 | 23.76% |

All candidates still fail useful quality. Broader affine calibration improves
the operator proxy but changes corpus PPL from 865.5191 to 865.8702 and worsens
KL; its math PPL also worsens from 453.0172 to 708.1490. It is rejected as a model
quality improvement despite the better projection NMSE.

The `restore` path spends bytes on original PTQ tensors rather than larger books.
Restoring all 48 recurrent QKV projections yields 3,295,284,224 bytes; restoring
all 64 full-attention projection matrices yields 3,191,847,936 bytes. Neither
improves the independent corpus over affine VQ5. These are architecture-guided
mixed-precision ablations, not new lossless repacking experiments.

Restoring every quantized projection in the first three and last three blocks
(37 matrices) produces **3,267,461,888 bytes**. This boundary-block candidate has
the lowest PPL in this measured batch: corpus PPL 574.2266 and math PPL 208.5519,
compared with affine VQ5's 1027.9918 and 591.1397. Its corpus KL is 4.0371 and
math KL is 2.9031. Top-token agreement remains low. All tested candidates,
including this one, produce immediate EOS and empty output on the arithmetic
generation prompt. A separate coding generation check with the boundary-block
candidate also emits immediate EOS. No acceptable model has been selected.

## VRAM and remaining limits

The 3.3 GB mixed archive has all 64 projection layers plus the protected output
head resident in **2,905,651,200 weight bytes** on the 4 GiB RTX 3050 Laptop GPU,
with the default 268,435,456-byte research reserve. The weight budget is still
bounded by actual free VRAM after context/modules/buffers and a separate
3,000,000,000-byte upload cap. GPU compatibility does not require uploading
original CPU embeddings, FP32 auxiliaries, recurrent state or KV cache; these
still execute/reside on the host. Archive-only binding is also unfinished: the
original GGUF remains required for current runtime bindings even though protected
bytes are included in the serialized archive.

An initial original-QKV-restored upload hit CUDA allocation error 2. Its CPU
fallback trace was stopped and excluded. Querying actual free memory between
separate matrix allocations retained 54 layers with 2,494,900,736 payload bytes
and 273,743,872 free bytes, but still left ten layers on CPU. That incomplete
trace is excluded as well.

The backend now plans 256-byte aligned payload slots and makes one native CUDA
weight-arena allocation, including alignment in its budget. It checks actual
free VRAM after allocation and retries at a complete-layer boundary if capacity
has changed. Matrix descriptors reference interior arena addresses; the arena
owns the allocation through RAII. The source and compressed frames stay encoded.
Original-QKV restoration then fits all 64 layers: 2,900,989,952 payload bytes,
2,901,057,344 arena bytes and 357,629,952 reported free bytes. Full-attention
restoration also fits 64 layers, with 460,390,400 free bytes in its generation
run. Boundary-block restoration uses 2,873,165,504 payload bytes and a
2,873,235,200-byte arena. Reported free memory varies with concurrent graphics
usage; these are allocation observations, not controlled peak-VRAM or speed
benchmarks. No unrelated application was stopped.

The 40–45 accepted tok/s target, useful model quality, hierarchical 262K cache,
native MTP and broad seven-context benchmarks remain unachieved. Higher precision
and projection reconstruction are judged by full-model traces, not only by their
operator proxy. Full nonlinear layer reconstruction and activation-aware vector
assignment remain the next quality work.

## Reproduction and storage

```sh
cargo build --release --offline --bin spark-vq --bin spark-eval --bin spark-research
mkdir -p research/work
# Original SOURCE is the complete official PTQ1_0 file; AFFINE/FIT are the
# earlier VQ5 affine archive and its matching reconstruction report.
target/release/spark-vq refine "$SOURCE" "$AFFINE" "$CALIBRATION20" "$FIT" \
  mixed33.svq 3300000000 400 > precision-allocation.json
# Architecture-specific allocation from the earlier AFFINE archive:
target/release/spark-vq restore "$SOURCE" "$AFFINE" \
  research/results/bonsai25-quality33/exact-boundary-blocks-names.json \
  boundary.svq 3300000000 > boundary.json
SPARK_CAPTURE_DIR=research/work/new-calibration SPARK_CAPTURE_MAX_SAMPLES=128 \
  target/release/spark-eval calibrate "$SOURCE" \
  research/results/bonsai25-quality33/diverse-calibration-texts.json calibration.json hybrid
target/release/spark-vq reconstruct "$SOURCE" mixed33.svq \
  research/work/new-calibration mixed33-diverse.svq 3300000000 > reconstruction.json
target/release/spark-eval corpus "$SOURCE" \
  research/results/bonsai25-quality33/heldout-texts.json research/work/reference.jsonl hybrid
SPARK_VQ_MODEL=mixed33-diverse.svq target/release/spark-eval corpus "$SOURCE" \
  research/results/bonsai25-quality33/heldout-texts.json research/work/candidate.jsonl hybrid
target/release/spark-research compare-logits \
  research/work/reference.jsonl research/work/candidate.jsonl
```

Use fresh archive names and an empty calibration directory. Large tensors,
calibration records and vocabulary traces belong on disk under ignored
`research/work/`. The first new capture exhausted the RAM-backed `/tmp` and was
discarded; Spark artifacts were relocated without touching unrelated files and
the capture was restarted in a fresh disk directory. An initial concurrent
full-model trace was stopped after partial residency and excluded. The successful
full-model runs execute sequentially. These initial attempts are recorded in
`initial-attempts.json`. Raw binaries/traces remain local; complete archive sizes,
hashes, commands, reports and small trace summaries are retained in Git.

## Validation

Working-tree tests, an independently exported staged-index build, all-target
checks and strict Clippy pass. Explicit real-device vector tests cover 4/5/6-bit
indices and composed affine frames; native PTQ/Q1/Q2 scalar comparisons also
pass. These tests validate implementation behavior, not model quality. A clean
index release build still produces original-model answer `4` after the arena
change, using 27/64 original projection layers under that run's available VRAM.
The same clean build reproduces the boundary candidate's empty coding output.
That later coding run uses 60/64 layers under lower available VRAM, retaining
279,707,648 free bytes instead of failing its upload. Full-residency corpus/math
runs and this adaptive partial-residency check are reported separately.

All measured new archive lengths are at or below the 3.3 GB ceiling, and complete
SHA256 hashes are in `archive-artifacts.json`. The hardware query identifies a
4096 MiB RTX 3050 Laptop, SM 8.6; its latest power-limit field is unavailable.
No power setting was changed and 70 W operation was not established. GPU sharing,
loading, serialization and short sequence lengths make these unsuitable for
sustained performance claims. Generation reports exclude EOS and return a null
accepted-output rate for empty or single-token responses.
