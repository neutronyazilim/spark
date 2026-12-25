# Spark

**High-performance, memory-efficient LLM inference.**

Spark is an LLM inference and optimization engine built from scratch in Rust, designed to make large language models accessible on consumer hardware.

By combining custom compute kernels, advanced model compression, and hardware-aware memory management, Spark aims to reduce the computational and memory requirements of modern language models without compromising their capabilities.

Developed by [Neutron Yazılım](https://github.com/neutronyazilim).

[Documentation](docs/) · [Issues](https://github.com/neutronyazilim/spark/issues) · [Pulsar](https://github.com/neutronyazilim/pulsar) · [Türkçe](README_tr.md)

---

## Overview

Running large language models should not require expensive enterprise hardware.

Spark explores a different approach to inference, focusing on efficient model representations, low-level compute optimization, and direct control over hardware resources.

Unlike inference engines built on top of heavyweight machine learning frameworks, Spark implements its own execution pipeline, from model loading and tokenization to quantized matrix operations and autoregressive generation.

## Highlights

- Built from scratch in Rust.
- Run 27B-parameter language models on GPUs with as little as 4 GB of VRAM.
- Custom CUDA kernels written directly in PTX.
- Native CPU inference with AVX and AVX2/FMA acceleration.
- Binary and ternary weight representations.
- Hardware-aware memory allocation and automatic GPU offloading.
- Memory-mapped model loading.
- OpenAI-compatible HTTP API.
- Streaming generation and interactive chat.
- No dependency on PyTorch, TensorFlow, ONNX Runtime, or Candle.
- No CUDA Toolkit required for GPU inference.

## Performance

Spark is designed to operate under strict hardware and memory constraints.

### Consumer GPU inference

The following results were measured using a Qwen3.5-based Bonsai 27B Q1_0 model on consumer laptop hardware.

| Hardware | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop |
| VRAM | 4 GB |
| CPU | Intel Core i5-12450H |
| System memory | 48 GB |

| Execution mode | Decode throughput |
|---|---:|
| Default resident mode | 19.47 tok/s |
| Exact-scale, short-context mode | ~26.5 tok/s |

The default resident configuration supports up to 1024 cached tokens under the tested 4 GB VRAM budget. The exact-scale benchmark uses a shorter 64-token cache.

Performance varies depending on model architecture, quantization format, context length, available memory, and hardware configuration.

### Compression research

Spark also includes ongoing research into compact model representations beyond conventional quantization.

An experimental 27B-parameter ternary model has been compressed from approximately 5.99 GB to 3.70 GB.

| Representation | Model size |
|---|---:|
| Original PTQ1_0 | 5.99 GB |
| Spark experimental V29 Coverage | 3.70 GB |
| Storage reduction | 38.3% |

The experimental representation has been tested on NVIDIA RTX 3050 Laptop and NVIDIA T4 hardware.

These results are part of ongoing research and do not represent a general-purpose compression guarantee. Model quality, runtime memory requirements, and inference throughput are evaluated separately.

## Supported Models

Spark currently focuses on the Qwen architecture family and compatible quantized models.

| Model family | Status |
|---|---|
| Qwen2 | Supported |
| Qwen2.5 | Supported |
| Qwen3.5 | Supported |
| Bonsai | Supported variants |
| Pulsar | In development |

Support for additional model architectures is planned.

### Pulsar

[Pulsar](https://github.com/neutronyazilim/pulsar) is a language model family developed by Neutron Yazılım alongside Spark.

While Spark focuses on efficient model execution, Pulsar explores model architectures and representations designed for resource-constrained inference.

Both projects are developed as complementary components of a broader machine learning research ecosystem.

## Model Formats

Spark supports GGUF v2 and v3 model files, including multiple quantized weight representations.

| Format | Representation |
|---|---|
| Q8_0 | 8-bit quantization |
| Q4_0 | 4-bit quantization |
| Q2_0 | 2-bit ternary blocks |
| Q1_0 | Binary weights |
| PTQ1_0 | Ternary weights |
| Spark experimental formats | Research |

Kernel availability and end-to-end model compatibility depend on the selected architecture and weight format.

## Compute Backends

Spark implements its compute backends directly, without relying on external machine learning execution frameworks.

| Backend | Status |
|---|---|
| Scalar CPU | Available |
| AVX | Available |
| AVX2 / FMA | Available |
| NVIDIA CUDA | Available |
| Apple Metal | Planned |
| Mobile acceleration | Planned |

### CPU

The CPU backend includes:

- Runtime CPU feature detection.
- Scalar and SIMD-optimized matrix-vector operations.
- Persistent worker thread pools.
- Static workload partitioning.
- Arena-based intermediate activation allocation.
- On-the-fly weight dequantization.

### CUDA

Spark communicates directly with the CUDA Driver API and loads handwritten PTX kernels at runtime.

The CUDA backend includes:

- Quantized matrix-vector operations.
- Fused QKV and FFN operations.
- GPU-based token sampling.
- Quantized activation processing.
- Multi-projection batching.
- Automatic GPU layer allocation.
- GPU-resident inference paths.
- CPU fallback.

The CUDA Toolkit is not required. A compatible NVIDIA GPU and driver are sufficient.

## Architecture

Spark maintains direct control over the inference pipeline.

```text
                   Model
                     |
              Model Loader
                     |
          Quantized Weight Storage
                     |
              Execution Engine
                     |
          +----------+----------+
          |                     |
      CPU Backend          CUDA Backend
          |                     |
          +----------+----------+
                     |
              State Management
                     |
             Output Projection
                     |
                  Sampler
                     |
              Token Generation
                     |
          +----------+----------+
          |                     |
         CLI                 HTTP API
```

Model weights remain in their quantized representation whenever possible. Dequantization is performed during computation instead of expanding the entire model into floating-point memory.

Spark manages attention caches, recurrent states, intermediate activations, and model weights according to the selected execution path and available hardware resources.

## Model Compression

Model compression is an active research area within Spark.

The objective is to reduce model storage and inference memory requirements while retaining as much of the original model's capabilities as possible.

Current research directions include:

- Binary and ternary weight representations.
- Lossless weight encoding.
- Learned codebooks.
- Layer-sensitive compression.
- Tensor-level precision allocation.
- Activation-aware optimization.
- Compressed GPU computation.
- Quantized attention caches.
- Hardware-aware memory budgeting.

Experimental representations are evaluated against reference models using perplexity, token-level comparisons, generation tests, and hardware benchmarks.

Research features may change substantially before becoming part of a stable release.

## Getting Started

### Requirements

- Stable Rust toolchain.
- A compatible GGUF model.
- An x86-64 CPU is recommended.
- NVIDIA GPU and driver for optional CUDA acceleration.

### Installation

Clone the repository:

```bash
git clone https://github.com/neutronyazilim/spark.git
cd spark
```

Install Spark for the current user:

```bash
./install.sh
```

Alternatively, build the executable directly:

```bash
cargo build --release
```

The executable will be available at:

```text
target/release/spark
```

For system-wide installation:

```bash
./install.sh --system
```

## Usage

### Text Generation

```bash
spark run model.gguf \
  --prompt "Explain how neural networks work." \
  --max-tokens 256
```

### Interactive Chat

```bash
spark chat model.gguf
```

### Benchmark

```bash
spark bench model.gguf
```

### CPU-only Inference

```bash
SPARK_NO_CUDA=1 spark run model.gguf \
  --prompt "Hello"
```

### GPU Offloading

Spark automatically determines how many model layers can fit into available GPU memory.

To manually configure GPU offloading:

```bash
spark run model.gguf \
  --prompt "Hello" \
  --gpu-layers 32
```

## API

Spark provides an OpenAI-compatible HTTP API for integration with existing applications, development tools, and AI agents.

Start the inference server:

```bash
SPARK_API_KEY=local-dev-key spark serve model.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --model-id spark-local
```

Send a request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-dev-key" \
  -d '{
    "model": "spark-local",
    "messages": [
      {
        "role": "user",
        "content": "Hello!"
      }
    ],
    "max_tokens": 256
  }'
```

### Supported Endpoints

| Method | Endpoint |
|---|---|
| GET | `/health` |
| GET | `/v1/health` |
| GET | `/v1/models` |
| POST | `/v1/chat/completions` |

### API Features

- Chat completions.
- Server-Sent Events streaming.
- Bearer token authentication.
- Tool definitions and function calls.
- Configurable generation parameters.
- Optional reasoning generation.

Spark can be integrated with applications that support compatible OpenAI Chat Completions endpoints.

## Development

Build Spark:

```bash
cargo build --release
```

Run tests:

```bash
cargo test
```

Run lint checks:

```bash
cargo clippy --all-targets --all-features -- -D warnings
```

Run matrix-vector operation benchmarks:

```bash
cargo bench --bench gemv
```

Enable operator-level profiling:

```bash
spark bench model.gguf --profile
```

## Packaging

Spark supports Debian and Arch Linux packaging.

### Debian

```bash
cargo install cargo-deb
cargo deb
```

### Arch Linux

Build using the provided `PKGBUILD`:

```bash
makepkg -si
```

## Roadmap

Spark is under active development.

### Inference

- [x] Native Rust inference engine.
- [x] CPU SIMD acceleration.
- [x] Native CUDA backend.
- [x] Binary and ternary inference.
- [x] Hybrid attention architectures.
- [x] Automatic GPU offloading.
- [x] OpenAI-compatible API.
- [ ] Additional model architectures.
- [ ] Extended context support.
- [ ] Multi-GPU execution.

### Research

- [x] Experimental compressed 27B model execution.
- [ ] Further reduction of model storage requirements.
- [ ] Improved compression quality.
- [ ] Extended quantized KV cache support.
- [ ] Hierarchical context management.
- [ ] Speculative decoding.
- [ ] Hardware-aware model optimization.

### Platforms

- [x] Linux.
- [ ] Native Apple Metal backend.
- [ ] Android.
- [ ] iOS.

### Ecosystem

- [ ] Pulsar model family integration.
- [ ] Spark Agent integration.
- [ ] Mobile inference applications.
- [ ] Expanded developer tooling.
- [ ] Comprehensive technical documentation.

Roadmap items represent development goals rather than release commitments.

## Project Status

Spark is an experimental inference and machine learning research project.

Although several inference paths are functional and have been tested on real hardware, not every model architecture, quantization format, or execution configuration is supported.

Experimental features should not be considered production-ready unless explicitly documented as such.

## Contributing

Contributions are welcome.

Areas of interest include:

- Compute kernel optimization.
- Model architecture support.
- Memory management.
- Quantization and compression research.
- Hardware backend development.
- Testing and benchmarking.
- Documentation.

For substantial architectural changes, please open an issue before submitting a pull request.

All contributions should comply with the repository's contribution and licensing policies.

## Support

Spark is independently developed by Neutron Yazılım.

We welcome collaboration with researchers, hardware manufacturers, infrastructure providers, and developers interested in efficient machine learning.

For research collaboration, hardware support, infrastructure sponsorship, or other inquiries, contact us through our official website.

[neutronyazilim.com.tr](https://neutronyazilim.com.tr)

## License

Spark is distributed under the [MIT License](LICENSE).

Model weights and third-party assets may be subject to separate licensing and distribution terms.

---

Developed by [Neutron Yazılım](https://github.com/neutronyazilim).
