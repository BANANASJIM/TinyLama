# TinyLama

A minimal LLM inference engine for learning. ~2.3k lines of C++20, zero external dependencies.

## Features

- **GGUF parser** with mmap and quantization support (Q4_0, Q6_K, F16, F32)
- **BPE tokenizer** extracted from model vocab
- **Vulkan compute** backend with 14 custom shaders
- **Dual-GPU inference** via `--split` flag
- **LLaMA architecture** (attention, RoPE, GQA, FFN)

## Build

```bash
cmake -B build
cmake --build build
```

Requires: CMake 3.20+, Vulkan SDK, Slang compiler (optional, pre-compiled SPIR-V included)

## Usage

```bash
# Single GPU
./build/tinylama model.gguf "Once upon a time"

# Dual GPU (split at layer 16)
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
├── vk_backend.*      # Vulkan implementation
├── graph.*           # Computation graph
└── model/llama.*     # LLaMA model
shaders/              # Slang compute kernels
```

## Philosophy

Educational project—prioritizes clarity over performance. All components (GGUF, tokenizer, GPU backend) implemented from scratch.
