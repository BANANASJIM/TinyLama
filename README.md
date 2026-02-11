# TinyLama

A minimal LLM inference engine for learning. ~3k lines of C++20, zero external dependencies.

## Features

- **GGUF parser** with mmap and quantization support (Q4_0, Q6_K, F16, F32)
- **BPE tokenizer** extracted from model vocab
- **Vulkan compute** backend with 16 Slang shaders
- **CUDA compute** backend with 16 hand-written PTX kernels
- **Dual-GPU inference** via `--split` flag
- **LLaMA architecture** (attention, RoPE, GQA, FFN)

## Build

```bash
# Vulkan only
cmake -B build
cmake --build build

# With CUDA support
cmake -B build -DTL_USE_CUDA=ON
cmake --build build
```

Requires: CMake 3.20+, Vulkan SDK, Slang compiler (optional, pre-compiled SPIR-V included). CUDA build requires CUDA Toolkit.

## Usage

```bash
# Vulkan (default)
./build/tinylama model.gguf "Once upon a time"

# CUDA
./build/tinylama model.gguf "Once upon a time" --cuda

# Dual GPU (Vulkan, split at layer 16)
./build/tinylama model.gguf "Once upon a time" --split 16
```

## Structure

```
src/
├── main.cpp          # CLI entry point
├── gguf.hpp          # GGUF file parser
├── tokenizer.hpp     # BPE tokenizer
├── tensor.hpp        # Tensor abstraction
├── buffer.hpp        # Memory buffer interface
├── backend.hpp       # Compute backend interface
├── ops.*             # Op dispatch (backend-agnostic)
├── vk_backend.*      # Vulkan implementation
├── cu_backend.*      # CUDA implementation
├── graph.*           # Computation graph
└── model/llama.*     # LLaMA model
shaders/
├── *.slang           # Vulkan compute shaders
└── cuda/*.cu         # CUDA kernels
```

## Philosophy

Educational project—prioritizes clarity over performance. All components (GGUF, tokenizer, GPU backends) implemented from scratch.
