# NVFP4 Changes

## Human note

This fork adds the humans& nvfp4 bwd + bf16 bwd ([link](https://humansand.ai/blog/nvfp4-rl#putting-it-all-together-final-recipe)) to dist-moe.

Changes from original repo, at a high level:
1. add a nvfp4 reference with real quants and real nvfp4 gemms, with bitwise matching actual dist-moe kernels in the fwd and tight tolerance for the bwd (this enables safe hill climbing)
2. add q-dq in the right spots to hook up the pre-existing nvfp4 forward with the pre-existing bf16 bwd, and fix all planner, cuda graphs, etc wiring
3. API updates to enable nvfp4 in a training context, and pass either bf16 or nvfp4 weights to nvfp4 training pipeline
4. four-over-six support (https://github.com/mit-han-lab/fouroversix)
5. comprehesive testing + benchmarks
6. torchtitan RL integration (not landed, and not in this repo) showed small RL runs working as expected

At a high level the kernel changes here are:
A. add fast dequantization support to implement the basic recipe; weight and
   gathered-X dequantization use standalone kernels, while recompute H2 Q-DQ
   is emitted by the fused SwiGLU/W2 producer
B. add four-over-six support to all existing kernels that need it (no new kernels for this feature)

## Agent note below

This fork adds the following NVFP4 capabilities:

- Replaced the approximate NVFP4 reference and its loose tolerances with a
  real-NVFP4 reference. Forward is bitwise equivalent in matched single-GPU
  coverage, while backward uses very tight tolerances because the grouped CuTe
  kernels and the reference's `torch.mm` operations use different accumulation
  and reduction schedules.
- Hooked up the existing NVFP4 forward kernels to the existing BF16 backward by
  (i) adding the required activation and weight dequantization kernels and (ii)
  implementing the training glue: saved/recomputed activations, scratch
  planning, autograd state, distributed synchronization, FakeTensor/tracing,
  and CUDA graphs.
- Added API support to pass BF16 weights to NVFP4 forward and have them
  quantized dynamically; previously, NVFP4 forward required pre-quantized
  weights.
- Added API support to pass prepared NVFP4 weights to an NVFP4
  training-configured pipeline, enabling external TorchTitan/FSDP integration
  to manage and reuse packed weight buffers.
- Added optional in-kernel Four-over-Six adaptive scaling via
  `use_four_over_six`, with no additional kernel launches. It is supported by
  the source-activation quantizer `_QuantizeNvfp4PerTokenRow`, W13/W2 weight
  quantizer `_triton_quantize_blockscaled_row1d_cublas_blocked`, staged fused
  SwiGLU/H2 quantization kernel
  `dist_blockscaled_grouped_gemm_fprop_swiglu_fwd_combine`, and Mega fused
  forward kernel `chunked_mega_blockscaled_grouped_gemm_fprop_swiglu_fwd`;
  dequantization and GEMM arithmetic are unchanged.
- Added comprehensive testing for staged and Mega pipelines, full-save and
  recompute, distributed execution, autograd, FakeTensor/`make_fx`, and CUDA
  graph capture/replay.
- Added matched BF16, NVFP4 staged, and NVFP4 Mega benchmark and profiling
  support.
- Added detailed execution documentation covering kernel boundaries, saved
  tensors, HBM intermediates, and backward lifetimes.

## Four-GPU Qwen3-30B-A3B Performance

The following measurements use four NVIDIA B200 GPUs with expert parallelism
of four, `D=2048`, `F=768`, 128 global experts, and top-k 8. `T` is the local
token count on each rank. Values are maximum-rank CUDA-graph replay latency,
reported as the median of five windows with 20 iterations per window. A
positive delta means that NVFP4 is slower than BF16.

The training comparison measures one forward and backward using reusable
prepared weights. NVFP4 uses the regular-layout Mega training pipeline, not
the inference-only interleaved weight layout. Refreshing both NVFP4 weight
operands from BF16 is outside the iteration and measured 0.4723 ms separately.
The NVFP4 backward continues to use BF16 GEMMs.

| Local `T` | BF16 forward + backward | NVFP4 Mega forward + BF16 backward | NVFP4 delta |
| ---: | ---: | ---: | ---: |
| 16 | 0.4570 ms | 0.5779 ms | +26.5% |
| 32 | 0.4630 ms | 0.5804 ms | +25.3% |
| 64 | 0.4698 ms | 0.5898 ms | +25.5% |
| 128 | 0.4814 ms | 0.5949 ms | +23.6% |
| 256 | 0.4973 ms | 0.5832 ms | +17.3% |
| 512 | 0.5386 ms | 0.5876 ms | +9.1% |
| 1,024 | 0.6427 ms | 0.7249 ms | +12.8% |
| 2,048 | 0.9453 ms | 1.0415 ms | +10.2% |
| 4,096 | 1.5052 ms | 1.6398 ms | +8.9% |
| 8,192 | 2.6818 ms | 2.8597 ms | +6.6% |
| 16,384 | 5.1419 ms | 5.3349 ms | +3.8% |
| 32,768 | 10.1281 ms | 10.3313 ms | +2.0% |

The rollout comparison measures forward only. NVFP4 weight conversion is
excluded: W13 uses the inference-only fused-SwiGLU interleaved layout, W2 is
also prepared ahead of time, and both prepared operands are reused.

| Local `T` | BF16 forward | NVFP4 interleaved Mega forward | NVFP4 delta |
| ---: | ---: | ---: | ---: |
| 16 | 0.1240 ms | 0.0898 ms | -27.6% |
| 32 | 0.1271 ms | 0.0919 ms | -27.7% |
| 64 | 0.1277 ms | 0.0988 ms | -22.6% |
| 128 | 0.1302 ms | 0.1020 ms | -21.7% |
| 256 | 0.1476 ms | 0.1105 ms | -25.1% |
| 512 | 0.1725 ms | 0.1328 ms | -23.0% |
| 1,024 | 0.2069 ms | 0.1846 ms | -10.8% |
| 2,048 | 0.3261 ms | 0.2817 ms | -13.6% |
| 4,096 | 0.5226 ms | 0.4701 ms | -10.0% |
| 8,192 | 0.9036 ms | 0.8483 ms | -6.1% |
| 16,384 | 1.7119 ms | 1.6080 ms | -6.1% |
| 32,768 | 3.3591 ms | 3.5274 ms | +5.0% |

The rollout measurements are unchanged because H2 Q-DQ is only materialized
for the BF16 backward. The material performance change described below is in
recompute training; inference and full-save numerics are unchanged.

## Four-GPU T=4,096 Mega Training Breakdown

This full-save breakdown uses four NVIDIA B200 GPUs, expert parallelism of
four, local `T=4096`, `D=2048`, `F=768`, 128 global experts, top-k 8, CUDA
graphs, regular-layout prepared weights, and standard NVFP4 scaling
(`use_four_over_six=False`). The recorded prepared-weight direct measurements
are 1.5052 ms for BF16 forward + backward and 1.6398 ms for NVFP4 Mega
forward plus BF16 backward, a 134.6 us or 8.9% NVFP4 regression.

The phase measurements below are averages from ten profiled CUDA-graph
replays on rank zero. BF16-to-NVFP4 weight preparation is excluded; weight
dequantization required by the BF16 backward GEMMs remains included. Every
CUDA kernel is assigned to one phase and totals use the unrounded
measurements. These summed kernel times differ slightly from maximum-rank
end-to-end medians because they exclude GPU gaps and use one rank rather than
the maximum across ranks.

### Forward, excluding weight preparation

| Step | BF16 | NVFP4 Mega |
| --- | ---: | ---: |
| Input publication / NVFP4 quant | 6.6 us | 9.7 us |
| Routing, planning, and kernel preparation | 40.0 us | 40.2 us |
| BF16 W13 stage | 278.9 us | - |
| Persistent Mega forward | - | 425.6 us |
| BF16 W2 stage + combine | 162.1 us | - |
| Dequant/save gathered X | - | 59.0 us |
| Postprocess | 46.5 us | 53.8 us |
| **Total** | **534.0 us** | **588.2 us** |

The persistent Mega forward is one kernel that performs peer gather, W13,
SwiGLU quantization, W2, and peer scatter. The `D=2048`, `F=768`
high-throughput producer assigns one warp to each H2 row, running four
independent row chains per CTA instead of two two-warp chains. NVFP4 Mega
forward is 54.2 us slower in summed rank-zero kernel time.

### Backward, excluding weight preparation

| Step | BF16 | NVFP4 Mega |
| --- | ---: | ---: |
| Planning/recompute scaffolding | 25.8 us | 29.6 us |
| Reconstruct H2 | 50.7 us | 59.2 us |
| Gradient routing/scaling | 53.2 us | 57.2 us |
| Weight dequant for BF16 GEMMs | - | 65.6 us |
| All DGRAD/WGRAD kernels + output clears | 789.6 us | 798.9 us |
| Score gradient | 34.1 us | 34.0 us |
| **Total** | **953.4 us** | **1044.4 us** |

Current NVFP4 backward is 91.0 us, or 9.5%, slower in summed rank-zero
kernel time. There is no standalone H2 dequantization launch. In recompute,
the SwiGLU/W2 producer writes packed H2 for the unchanged NVFP4 W2 GEMM and
decodes the same register-resident qdata and E4M3 scale into BF16 H2 for
backward. Full-save uses its existing direct BF16 Q-DQ producer.

The weight-decoder measurement includes both W13 and W2. On the same B200,
isolated CUDA-graph measurements show the following effective bandwidth,
counting packed qdata and E4M3 scale reads plus BF16 output writes:

| Operand | Row-oriented decoder | Expert-linear decoder | Reduction |
| --- | ---: | ---: | ---: |
| W2 `[32, 2048, 768]` | 45.07 us, 2.86 TB/s | 24.61 us, 5.24 TB/s | -45.4% |
| W13 `[32, 1536, 2048]` | 50.80 us, 5.08 TB/s | 43.91 us, 5.87 TB/s | -13.6% |
| **Combined** | **95.87 us** | **68.52 us** | **-28.5%** |

The decoder uses 1,024 packed bytes per program, one warp, and the Triton
default of three pipeline stages. These parameters were selected from a
bitwise-checked sweep over 128--4,096 packed-byte tiles, one to eight warps,
and one to five stages.

### Recompute H2 Q-DQ fusion performance

The recompute SwiGLU/W2 producer now decodes the exact register-resident
qdata and E4M3 scale into BF16 H2 while preserving the packed H2 operand for
the NVFP4 GEMM. This removes the standalone packed-H2 read and dequantization
launch.

A matched four-B200 CUDA-graph check used the same `T=4096`, `D=2048`,
`F=768`, 128-expert, top-k-8 shape with dynamic weight preparation included.
Each value is the maximum-rank median of three 20-step windows. The first two
measurement columns record the matched H2-fusion comparison with the
row-oriented weight decoder. The final column refreshes each configuration
with the current expert-linear weight decoder.

| Memory decision / pipeline | Separate H2 dequant | Fused H2 Q-DQ | Current fused H2 + expert-linear weight DQ |
| --- | ---: | ---: | ---: |
| forced recompute, staged | 3.0804 ms | 3.0073 ms | 2.9756 ms |
| forced recompute, Mega | 2.9866 ms | 2.9090 ms | 2.8772 ms |
| full-save, Mega | 2.2506 ms | 2.2495 ms | 2.2225 ms |

The first transition isolates H2 Q-DQ fusion: full-save movement is
measurement noise because that path obtains BF16 H2 from its direct Q-DQ
producer, while recompute eliminates the packed-H2 HBM read and separate
decoder execution. The current column additionally includes the faster
expert-linear weight decoder used by both memory decisions.

## Training Peak Memory

For staged training at `T=4096` with the same model shape, one DistMoE context,
one activation slot spanning the full layer stack, dynamic BF16-to-NVFP4
weight preparation, and CUDA graphs, the measured peak allocation was:

| MoE layers | BF16 peak | NVFP4 peak | NVFP4 regression |
| ---: | ---: | ---: | ---: |
| 2 | 2444.796 MiB | 2543.807 MiB | +4.05% |
| 4 | 4301.296 MiB | 4456.338 MiB | +3.60% |
| 8 | 8014.296 MiB | 8277.338 MiB | +3.28% |

The regression approaches approximately 3% as the number of resident MoE
layers grows. NVFP4 saves 29.485 MiB in the context-wide scratch arena, but
that is a one-time saving. Its forward kernels pad each local expert to a
128-row multiple, increasing the saved BF16 X and H1 activation footprint by
27.125 MiB per resident layer for this shape. Dynamic packed-weight preparation
also contributes approximately 75.4 MiB of fixed transient storage because
only one layer's W13 and W2 operands are prepared at a time.

Consequently, the fixed scratch saving and weight-preparation transient become
less important for deeper stacks, while the per-layer padding cost remains.
From the measured four-to-eight-layer slopes, the asymptotic regression for
this isolated shape is approximately 2.9%.
