# CUDA LayerNorm

GPU-accelerated LayerNorm implementation in CUDA, targeting NVIDIA Ampere
(specifically benchmarked on the RTX 3080 Ti).

## Status

- [x] Vector add (Phase 1: CUDA fundamentals)
- [x] Sum reduction with shared memory + tree pattern (Phase 1)
- [x] Naive LayerNorm: one block per row, two-pass mean/variance (Phase 2)
- [ ] Fused LayerNorm with warp shuffles (Phase 3)
- [ ] Benchmarking vs PyTorch + Apex FusedLayerNorm
- [ ] Nsight Compute profiling + roofline analysis

## Build

```bash
nvcc layernorm_naive.cu -o layernorm_naive
./layernorm_naive
```

## Requirements

- CUDA 12.x
- NVIDIA GPU with compute capability >= 7.0
