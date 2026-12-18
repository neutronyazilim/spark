# Spark research log

## 2026-12-18 — first native research milestone

This checkpoint implements and tests research infrastructure and a real packing
correction. It does **not** complete the full Bonsai inference stack or establish
the 3 GB, 262K context, quality or 40–45 accepted tokens/s objectives.

### Baseline and hardware

The starting checkout already contained substantial uncommitted CUDA/Qwen35 and
CLI work. It was preserved; the local research branch commits only this task's
changes. Nothing was pushed. The initial CPU suite passed (49 library tests and
2 main tests). Its CUDA integration test returned early inside the restricted
sandbox, which must not be interpreted as GPU validation.

An unrestricted read-only device check subsequently found the actual RTX 3050
Laptop GPU (4096 MiB, SM 8.6), i5-12450H and about 16 GB installed host RAM. The
NVIDIA status display reports a 60 W cap, unlike the requested 70 W target.
CUDA tests were then rerun with real device access. See `results/nvidia-smi.txt`
and `results/gpu-environment.csv`. No power setting was changed.

Existing Qwen2.5 0.5B Q4 smoke runs, not Bonsai measurements:

- CPU, 4 threads, greedy, 16-token request: 13-token prefill at 28.20 tok/s,
  generation at 43.16 tok/s in the initial run.
- GPU, 4 threads, greedy, 32-token request: 13-token prefill at 241.54 tok/s,
  benchmark reported 28 decoded tokens at 270.47 tok/s before stopping.

These very short, existing benchmark outputs are retained only as smoke checks.
They do not establish quality, steady-state generation, proper output accounting,
or any throughput result for Bonsai. Existing benchmark stopping/sampling/cache
semantics require independent scrutiny before serving as a research baseline.

An actual plain Bonsai initialization was attempted after downloading its entire
weight file and verifying its official SHA-256. It fails with:

```
error: tensor blk.0.ssm_alpha.weight has unsupported ggml_type 0
```

Thus no Bonsai prefill, generation, perplexity, reasoning/coding evaluation,
long-context retrieval or MTP acceptance result is available. The seven requested
context lengths and all unmeasured performance fields are explicitly recorded as
`not_run`/null in `results/bonsai25-benchmark-status.json`. They were not
extrapolated or fabricated. See [AUDIT.md](AUDIT.md) for the other execution gaps.

### Release and format discovery

Read the official plain, PQ2 and MTP GGUF headers at revision
`28a7093cc25bc151cc2b284c5570f12ce343fdcf`, including tokenizer metadata and every
tensor definition. The plain file is 5,993,834,848 bytes, SHA-256
`929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`.
Downloaded full plain weights match that hash. MTP is a separate 6,232,818,944-byte
file; only its header has been inspected. No vision payload was downloaded.
Official license and attribution are preserved.

Independent paired exports revealed the old PTQ1 assumption was incorrect:
ordinary little-endian base-3 digits, contiguous five-column groups and a 2-bit
tail do not describe the released format. PTQ1 uses rescaled base-3 fractions and
16/8/2-column planes, including its four-trit tail. Corrected CPU and existing
PTX decoding; preserved the other kernels. Added 128 real PTQ/PQ2 block pairs
that agree at every logical column and every scale bit. This avoids validating
two implementations against the same invented encoding.

### Complete distribution scan

Scanned every one of the 402 PTQ matrices, all 26,869,760,000 signed trits:

| Measurement | Result |
|---|---:|
| -1 count | 9,042,618,786 |
| zero count | 8,802,265,084 |
| +1 count | 9,024,876,130 |
| zero fraction | 0.3275900151 |
| weighted per-tensor marginal entropy | 1.5848460606 bits/trit |
| weighted adjacent conditional entropy | 1.5848018864 bits/trit |
| original FP16 scale bytes | 419,840,000 |
| original FP32 tensor bytes | 104,953,856 |
| ideal per-tensor marginal trits + original scales + FP32 + GGUF header | 5,858,969,008.77 bytes |
| ideal independent within-tensor scale entropy cost | 245,460,503.36 bytes |

The entropy values are empirical models, not universal compression bounds.
Adjacent correlations offer very little reduction at this order. Higher-order,
inter-row and architecture-specific modeling have not been ruled out. Even
ideal independent scale entropy would save only about 174 MB, far from the gap
to 3 GB. Correlations between scales and trits were not modeled here.

The scan took 131.895 s with a recorded child high-water RSS of 1,989,080 KiB,
including mapped source pages (the maximum may include the preceding release
build). This is offline source analysis, not inference throughput. Raw per-tensor
counts, pair tables, scale statistics and exact frame costs are retained in
`results/bonsai25-distributions.json`; summaries and resource caveats accompany it.

### Lossless SQ0_8 experiment — correct, size target failed

Implemented a native, documented framed/container format, streaming converter,
validated loader, bit-exact source verifier, CPU compressed GEMV and handwritten
SM 8.6 compressed GPU GEMV. Tiles choose among zero, exact bipolar, dense base-3
and sparse occupancy/sign payloads. No ternary zero is blindly forced to a sign.
Every tile retains the original FP16 group-scale bits.

Complete model size planning measures **6,256,371,200 bytes**, including original
metadata/tokenizer, FP32 tensors, tensor directory, all frame and tile headers,
scales, offsets and alignment: **4.3801% larger** than the original. This format is
a correctness/experimentation baseline, not a successful compression result and
not a 0.8-bit claim. Near-uniform trits plus tile/directory/alignment overhead
outweigh the adaptive special cases for this source. A simpler, lower-overhead
layout and native entropy streams are alternatives to evaluate, but the measured
marginals show they alone are unlikely to reach 3 GB.

Plain binary packing is also insufficient: one bit times the actual trit count
already needs 3,358,720,000 bytes, excluding every scale and other tensor. A lossy
binary conversion is therefore neither implemented nor proposed as a solution.

The exact budget planner accepts measured candidate distortions and protects
lossless tensors; a brute-force comparison validates its small-case optimum.
It does not yet generate candidates or claim a calibrated allocation. Learned
vector/residual/low-rank representations, reconstruction, activation/Hessian
calibration and scale/tensor sensitivity studies require a functioning original
model baseline before their model quality can be evaluated.

### GPU validation and failures

Both explicit GPU integration tests pass on the actual SM 8.6 device:

- Corrected PTQ1, existing Q1/Q2 and activation packing versus scalar references.
- SQ zero/bipolar/dense/sparse codecs, cross-row/cross-tile shapes, repeated
  resident execution, mismatched shapes, reserve-overflow rejection and real
  released weights versus CPU references. RAII handles partial allocations.

The first new SQ PTX load failed with CUDA error 218 because the file declared
PTX 7.0 with target SM 8.6. Raising the declaration to PTX 7.1 resolved it; the
subsequent numerical checks passed. This failure is recorded rather than hidden.

Whole real matrix comparisons (deterministic synthetic activations, not model
inference) also pass after verifying **every** encoded trit and scale:

| Tensor | Shape (rows × columns) | Source bytes | SQ frame bytes | Max absolute GPU/CPU error | Warm host call mean |
|---|---:|---:|---:|---:|---:|
| blk.0.ffn_gate.weight | 17408 × 5120 | 19,496,960 | 20,367,616 | 5.96e-7 | 7.030 ms |
| blk.0.ffn_down.weight | 5120 × 17408 | 19,496,960 | 20,367,616 | 2.86e-6 | 7.470 ms |
| blk.31.attn_q.weight | 12288 × 5120 | 13,762,560 | 14,377,216 | 8.34e-7 | 3.953 ms |

Each mean is 20 synchronized calls after one warmup, excluding one-time weight
upload and including activation/output copies. Weights remain resident in their
compressed form. These timings are not model token rates, measured DRAM bandwidth,
long-context performance or hardware bandwidth ceilings. The dense digit decoder,
sparse prefix rank, launch overhead and register/occupancy behavior still need
profiling and optimization before any performance claim.

### Context and quality foundations

Added stable f64 max/mass/weighted partial attention, checked against full scalar
attention across 262,144 synthetic positions and a strongly attended earliest
token. It handles empty/masked partitions and large scores without overflow.
This validates partition-merge math, not a production hierarchical KV cache or
real needle-retrieval quality. All-context paging, quantized host attention,
prefetch, pinned pools and cache commit/rollback remain to be integrated.

Oversized API prompt compaction is now opt-in and chat no longer resets history
on overflow. A stop ID from the older Qwen vocabulary no longer overrides an
ordinary token in this model's vocabulary. Native model context is not silently
substituted for validated active context.

Streaming logit numerics now compute directional KL, top-token agreement and
baseline/candidate perplexity from paired traces, validating shape, labels,
position identity and finite logits. No Bonsai trace or task-quality score has
been fabricated. Exact tokenizer parity, reference Hadamard/sign/inverse
embedding transforms, grouped recurrent V semantics and FP32 projection binding
are the next prerequisites for meaningful lossy experiments.

### Remaining objectives

- Native full original Bonsai forward and independent numerical oracle.
- Measured lossy candidates with sensitivity-aware calibrated rate allocation
  that might reach 3 GB while preserving useful quality.
- Direct compressed batched execution, scheduler integration and GPU profiling.
- Strict engine-wide VRAM/host budgeting and a complete hierarchical KV path.
- Native MTP head execution, distribution-correct verification, rollback and
  accepted-output accounting.
- Real seven-length inference benchmarks, perplexity/logit traces, coding,
  reasoning, instruction-following and multi-needle long-context evaluation.

No target outcome is claimed for these unimplemented items. Full-file conversion
and verification outcomes are recorded below.

### Complete conversion and source verification — finished

The actual converted file `Ternary-Bonsai-2.5-27B-SQ0_8.sqs` was written and
published successfully. Its filesystem length is **6,256,371,200 bytes**, exactly
matching the earlier complete-size calculation. It remains a local ignored
research artifact; the supported `spark run` path does not load it yet.

The native verifier then compared the complete source and container and passed
for **all 851 tensors**: every ternary value, every FP16 scale bit, every raw FP32
tensor byte and every original header/tokenizer/metadata byte. It took 135.418 s
and recorded a peak verifier RSS of 4,475,848 KiB, including both mapped files.
This is a process RSS observation during offline verification, not whole-system
peak RAM or a generation benchmark. See `results/bonsai25-verify.json`,
`results/bonsai25-pack.json` and `results/verify-resources.json`.

The final workspace checks passed: `cargo test --offline --all-targets`, strict
Clippy with `-D warnings`, and both explicit CUDA test commands with real GPU
access. The suite includes hostile GGUF counts/ranks/overlap, truncation and
corruption, conversion output overwrite/budget refusal, codec equivalence,
rate/distortion optimality on exhaustive small cases, attention partition merges,
model-specific stop handling and streaming logit metrics. The older GPU test's
sandbox early return is not counted as device validation; separate real-device
logs are retained. No additional checks were needed after documentation-only edits.

The candidate is numerically correct as a weight representation and fails the
compression target. No lossy full model was generated without a valid original
inference/quality baseline. The unresolved forward-path and quality prerequisites
remain the next engineering work; the end objective is not represented as done.


## Native inference and lossy implementation continuation — 2026-12-18

Implemented FP32 recurrent projection, release-specific signed Hadamard/inverse
embedding and recurrent output grouping, Unicode BPE parity fixtures and pending
decode/turn position correction. The original 27B source now completes native
hello, arithmetic and Python-add smoke generations. Twelve paired CPU/hybrid
positions agree on every top token, with mean KL 7.853699e-6. This is two native
paths, not an independent full-model release oracle.

Moved beyond the failed lossless reference: native learned eight-weight codebooks,
complete mmap archives, calibration capture, affine projection reconstruction,
sensitivity-aware 5/6-bit allocation and fused compressed SM 8.6 PTX now execute.
Actual complete archives are 2,953,509,888, 2,984,705,024 and 2,999,302,144 bytes.
All include original metadata, protected tensors, scales, books and padding.
SHA256 hashes, per-tensor reports and complete-file lengths are recorded.

Quality remains unacceptable. On a separate 24-position math prompt the original
PPL is 74.67994, raw VQ5 is 4266.0139, affine VQ5 is 591.1397 and optimized mixed
VQ is 601.7559. Reconstruction improves projection held-out NMSE from 0.30610 to
0.17704, but is only per-projection affine correction using one calibration
prompt. Mixed allocation improves its operator proxy while worsening full-model
PPL. Its math generation stops immediately with EOS. These are failed quality
experiments, not preserved model capability. Full nonlinear layer reconstruction
and activation-aware vector assignment are still pending.

The user's 200–300 MB headroom constraint is enforced for the active research
backend, default 256 MiB/268,435,456 bytes after module/buffer setup. All 64 mixed
projection layers plus protected head fit in 2,604,998,656 VRAM bytes, with CPU
auxiliary operators, embeddings, states and KV remaining. Original-model hybrid
inference fits about 30–32 layers. Other graphics applications remain untouched.
The original GGUF is still required alongside vector archive overlays; standalone
archive binding remains unfinished despite self-contained serialized payloads.

The mixed kernel decodes eight weights per lane and matches scalar math for
4/5/6-bit indices and affine frames on the actual GPU. Native AVX/FMA improves
remaining FP32 and recurrent work. The original generated 17-token Python answer
measured 0.4597 emitted tok/s, 65.16 s prefill and 36.98 s decoding; this short
hybrid sample is not a sustained benchmark. The unusable mixed model's short
teacher-forced steps usually take 0.23–0.43 s after cold initialization. Neither
meets or demonstrates 40–45 accepted tok/s. EOS accounting now excludes EOS from
emitted count and suppresses rates for fewer than two emitted tokens, avoiding a
false speed claim from an immediate cached EOS.

Exact host-cache preflight rejects the requested 262K FP32 cache before a
34,516,631,552-byte allocation rather than silently shrinking context. Hierarchical
KV tiers, native MTP and the seven-context benchmark remain unfinished. Current
benchmark status no longer incorrectly reports unsupported FP32 initialization.

Working-tree and independently exported staged-index tests and strict Clippy
passed. Explicit real-device PTQ, validated SQ reference and learned-vector CUDA
tests passed. The staged build excludes pre-existing unrelated uncommitted work.
See [NATIVE.md](NATIVE.md) and `results/bonsai25-native/` for commands, formats,
measured failures, profiling and the remaining quality/performance limitations.

The independently built clean staged snapshot also reproduced original math
answer `4` and mixed-archive immediate EOS, with the same 256 MiB reserve and
64-layer compressed projection residency. These results are recorded separately
as `clean-index-original-answer.json` and `clean-index-mixed-answer.json`.


## Quality-first 3.3 GB allowance and native weight arena — 2026-12-18

The user clarified that 3 GB is preferred and 3,300,000,000 bytes is the complete
serialized upper limit when quality benefits. The earlier 200–300 MB statement
concerned this model-size allowance, not additional VRAM headroom. Updated native
budget validation and contributor instructions; the backend reserve stays a
separate execution policy. No existing commit was rewritten or pushed.

Expanded measured codebook probing from 16 to all 400 compressed projections.
Native exact allocation selected 341 upgrades and wrote 3,299,954,688 bytes.
The 24-position math diagnostic improves from affine VQ5 PPL 591.1397 to 453.0172,
but generation still ends immediately. Complete file size includes all metadata,
scales, books, protected tensors, reconstruction parameters and padding.

Added native independent-sequence capture/evaluation and a state-reset logit
regression fixture. Four calibration sequences provide 95 original input/output
pairs per projection, split 47/24/24 for fitting/tuning/held-out reporting. Composed
affine correction keeps the same archive size and improves projection NMSE from
0.1528688 to 0.1213210. It does not improve full-model quality: on the independent
101-position corpus, PPL changes from 865.5191 to 865.8702 and KL worsens. The
original's PPL is 32.35977. Better operator calibration is not represented as
better model quality.

Added native architecture-specific exact restoration within a lossy archive.
Restored 48 recurrent QKV matrices (3,295,284,224 bytes) and 64 full-attention
matrices (3,191,847,936 bytes); both fail to improve the corpus over affine VQ5.
Restoring the first and last three complete blocks' 37 quantized projections
performs best in this batch: 3,267,461,888 bytes, corpus PPL 574.2266, math PPL
208.5519, compared with affine VQ5's 1027.9918 and 591.1397. This remains far below
useful quality. Arithmetic and coding generation both emit immediate EOS.

A restored-QKV upload exposed real allocation overhead/capacity failure. Keeping
actual free-memory checks with separate allocations retained 54 layers rather
than discarding the whole GPU upload; that partial diagnostic was stopped and
excluded. Implemented one 256-byte-aligned native CUDA weight arena, capacity
backoff at complete-layer boundaries and explicit head/residency/free-memory
reporting. The restored-QKV archive then fits all 64 layers with 2,900,989,952
payload bytes and 357,629,952 reported free VRAM bytes in the measured run. All
three architecture candidates have full projection residency in their completed
runs. GPU sharing varies; these are not controlled peak-VRAM or speed benchmarks.

Moved only Spark's large temporary artifacts from a full RAM-backed /tmp onto
workspace disk. A partial failed calibration capture was excluded and restarted
in a fresh directory. Existing lossless SQ remains unchanged as a validated
reference. New work is lossy compression and mixed precision, not another
lossless repacking attempt.

Tests and strict Clippy passed in the working tree and clean staged snapshot;
explicit SM 8.6 vector and PTQ/Q1/Q2 GPU checks passed. A clean release build
reproduced original-model arithmetic answer `4` after the allocator change and
the lossy candidate's empty coding response. Archive hashes, actual sizes,
commands, initial failures, paired comparisons and generation reports are under
`results/bonsai25-quality33/`. See [QUALITY33.md](QUALITY33.md) for complete detail.

Useful quality, 40–45 accepted tok/s, archive-only binding, nonlinear layer
reconstruction, hierarchical 262K context and native MTP remain unfinished.
