# Repository and release audit — 2026-12-18

This audit records the initial checkpoint. Subsequent implementation resolved
FP32 recurrent projection, release-specific transforms, tokenizer parity fixtures
and original-model end-to-end inference. Current lossy results and remaining
limitations are documented in [NATIVE.md](NATIVE.md). The historical findings
below are retained for provenance.

## Existing Spark paths

The checkout began with substantial uncommitted work: Qwen35 resident CUDA,
Q1 activation/scale packing, kernels, attention, configuration, CLI and README
changes. These are retained. This research does not replace their implementation.

- `loader/gguf.rs`: borrowed GGUF v2/v3 metadata/tensor definitions over mmap.
  Tensor binding is separate in `model/weights.rs`. The loader previously had
  no complete storage-accounting API. New accounting rejects unknown types,
  block tails, arithmetic overflow, duplicate names, overlap and file overrun.
- `model/weights.rs`: Q8_0, Q4_0, Q1_0, ternary and PTQ1 matrix bindings;
  FP32 normalization vectors and convolution matrices. Recurrent alpha/beta
  projections go through the quantized-matrix loader, which rejects the actual
  Bonsai 2.5 FP32 projection tensors. This blocks full inference before quality
  can be assessed. No compatibility claim is made based only on `qwen35`.
- `model/transformer.rs`: Qwen2 and Qwen35 CPU/hybrid forward paths. The Qwen35
  path implements gated full attention and recurrent convolution/DeltaNet.
  The generic path has a plain 1024-element Hadamard; the Qwen35 path does not
  implement this release's explicit sign vectors, tensor-specific forward and
  inverse transforms, or `gdn_v_grouped` semantics. Generic Hadamard support is
  not sufficient evidence of Bonsai 2.5 correctness.
- `kernel/`: scalar/AVX/AVX2, Q4/Q8/Q1/ternary math, persistent worker pool,
  GQA attention and recurrent operations. Existing PTQ unit/GPU tests used
  the same incorrect format assumption; real paired export fixtures now catch
  that mismatch. The PTQ CPU and PTX decoder have both been corrected.
- `backend/cuda/driver.rs`: dynamically loaded Driver API and native PTX module;
  streams, events, pinned/mapped memory and CUDA graph entry points already
  exist. `weights.rs` uploads ordinary quantized matrices; `qwen35.rs` primarily
  specializes Q1_0 matrices, including optional lossy U10 scales, and supports
  resident/hybrid execution. It rejects non-Q1 matrices. A full Bonsai PTQ
  resident execution pipeline is not implemented by the new SQ matrix backend.
- `kernels/gemv.ptx`: GEMV, fused projections/FFN, sampling, normalization,
  convolution/recurrent updates and Q4 attention tiles/combine. It is preserved
  apart from the PTQ decoder correction. The new, separate `sq0_8.ptx` is a
  correctness-first SM 8.6 prototype for direct compressed matrix execution.
- `model/kv_cache.rs`: full FP32 host KV for full-attention layers, plus FP32
  recurrent/convolution state. Allocation is eager. At full context it exceeds
  the 16 GiB host budget. Existing resident Qwen35 attention has a smaller GPU
  capacity. There is no integrated full-context hierarchical cache.
- `memory/arena.rs`: CPU bump scratch arena; existing GPU paths use Driver API
  allocations and some aggregate arenas. The new SQ matrix owns allocations
  and checks live free memory; this is not a global engine allocator migration.
- `tokenizer/bpe.rs`: metadata vocabulary/merges and a simplified pretokenizer.
  Exact parity with the release's `qwen35` pretokenization is unverified. A legacy
  hardcoded stop ID could override ordinary text in a different vocabulary;
  it now falls back only when that vocabulary entry is unavailable.
- `cli/runtime.rs`, `sampler/`: serial prefill/decode, CPU sampling and optional
  GPU sampling. Native MTP acceptance/verification and cache rollback are absent.
  Sampling parity between CPU and GPU (top-k, repetition penalties, random-number
  consumption), token-position/cache commit semantics between turns and proper
  reference tokenizer parity need dedicated validation before model-quality
  comparisons. Existing fast sampling is not proof of exact speculative sampling.
- `cli/bench.rs`, `profile.rs`, `benches/gemv.rs`: short-prompt timing, limited
  operator profiles and synthetic GEMV timing. No existing seven-length Bonsai
  benchmark with complete latency, power, transfer and quality measurements.
- `cli/serve.rs`, `cli/chat.rs`: oversized API prompts previously compacted by
  default and chat automatically reset history. Compaction now requires the
  request field `allow_prompt_compaction: true`; chat retains history on overflow.
  Exact serving must leave compaction disabled. Configured context can be smaller
  than native model capacity; it must not be advertised as validated full context.
- Packaging, MIT license, CLI names/options and existing inference commands are
  preserved. No prohibited inference libraries or new Cargo dependencies added.

## Official Bonsai 2.5 release

Pinned source: [PrismML GGUF revision 28a7093](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/28a7093cc25bc151cc2b284c5570f12ce343fdcf).
Metadata, tokenizer and tensor definitions were read from the actual released
GGUF headers, not inferred from previous Bonsai versions. Model card, Apache
license, upstream attribution, revision and official file hashes are retained in
`upstream/`. Full derived inventories, including each tensor's exact payload
length, are in `results/bonsai25-header-audit.json` and the matching MTP report.

The plain language file contains 851 tensors: 402 PTQ1_0/type-143 matrices and
449 FP32 tensors. Exact serialized length is 5,993,834,848 bytes, including an
11,120,992-byte tokenizer/metadata/tensor header and 5,982,713,856 payload bytes.
This artifact has zero additional tensor padding/trailing bytes. There are
26,869,760,000 ternary weights. A 3 GB budget would allow only 0.8932 bits per
ternary weight even if all other tensors and metadata were free. Plain binary
weights alone would cost 3,358,720,000 bytes, already exceeding the target.

The card identifies the base as Qwen3.8-27B; the serialized execution architecture
is `qwen35`. The header establishes: 64 blocks; hidden size 5120; SwiGLU width
17408; 24 query heads, 4 KV heads, 256 key/value dimensions; partial RoPE width
64 and base 10,000,000; RMS epsilon 1e-6; native context 262144. Actual tensor
presence identifies 48 recurrent and 16 full-attention layers, matching interval 4.
Recurrent metadata: convolution width 4, state dimension 128, 16 key groups,
48 value heads, inner width 6144. No optional vision tower is in this text file.

Hadamard metadata is version 1, block 1024, normalized Sylvester Walsh-Hadamard,
input-last-dimension axis, explicit signs. There are 401 forward-transformed
weight names and one inverse-transformed embedding name. Sign widths are 5120,
6144 and 17408 with 28672 explicit signs; grouped recurrent V semantics are
explicitly enabled. These operations must be bound by tensor identity.

The tokenizer is GPT2-family with `qwen35` pretokenization: 248320 vocabulary
entries, 247587 merge rules, BOS/pad 248044, EOS 248046, no automatic BOS. Its
control-token IDs differ from the older Qwen vocabulary. The model-specific
chat template, reasoning efforts and special-token behavior still need parity
validation. The original metadata bytes are retained by SQ conversion.

The MTP variant is a separate 6,232,818,944-byte artifact. Its header sets
`qwen35.nextn_predict_layers = 1` and adds `blk.64` attention/MLP and nextn
projection/norm tensors; these are Q4_0 and FP32, not another PTQ language block.
The non-MTP file has no draft head. The MTP artifact was audited via its complete
metadata header; its entire payload has not been downloaded or evaluated.

## Exact cache layout accounting

These are payload calculations, excluding allocator/runtime/activation/staging
costs and without asserting quantized-cache accuracy:

| Tokens | FP32 K+V | FP16 K+V | Q4_0 K+V |
|---:|---:|---:|---:|
| 512 | 67,108,864 | 33,554,432 | 9,437,184 |
| 2,048 | 268,435,456 | 134,217,728 | 37,748,736 |
| 8,192 | 1,073,741,824 | 536,870,912 | 150,994,944 |
| 32,768 | 4,294,967,296 | 2,147,483,648 | 603,979,776 |
| 65,536 | 8,589,934,592 | 4,294,967,296 | 1,207,959,552 |
| 131,072 | 17,179,869,184 | 8,589,934,592 | 2,415,919,104 |
| 262,144 | 34,359,738,368 | 17,179,869,184 | 4,831,838,208 |

FP32 recurrent state adds 150,994,944 bytes; convolution state adds 5,898,240 bytes.
All-context host Q4 storage is plausible within 16 GiB only with careful overall
budgeting; weight residency, page cache, application memory and CPU attention
bandwidth must be measured. Moving 4.83 GB of cold KV per generated token is not
an acceptable design. Stable exact partition merging is implemented as a reference
primitive; paging, host quantized attention and asynchronous integration remain.
