# NVFP4 Changes

## Human note

This fork adds the humans& nvfp4 bwd + bf16 bwd ([link](https://humansand.ai/blog/nvfp4-rl#putting-it-all-together-final-recipe)) to dist-moe.

Changes in this fork relative to current upstream, at a high level:

1. add a nvfp4 reference with real quants and real nvfp4 gemms, with bitwise matching actual dist-moe kernels in the fwd and tight tolerance for the bwd (this enables safe hill climbing)
2. add q-dq in the right spots to hook up the pre-existing nvfp4 forward with the pre-existing bf16 bwd, and fix all planner, cuda graphs, etc wiring
3. API updates to enable nvfp4 in a training context, and pass either bf16 or nvfp4 weights to nvfp4 training pipeline
4. four-over-six support (https://github.com/mit-han-lab/fouroversix)
5. comprehensive testing + benchmarks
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
- Added persistent on-disk caching for compiled CuTe launchables. Cache keys
  cover the fixed tensor ABI and all compile-time policy fields, and the
  source fingerprint includes the complete package kernel tree. Quantization,
  normalization, BF16, MXFP8, and NVFP4 compile sites all use the same
  persistent cache instead of upstream's process-local cache.
- For regular and Four-over-Six interleaved Mega decode, launches estimated at
  64--96 routed rows per local expert use one H2 quantization warp per row when
  `F <= 1536`. Lower occupancy, larger estimates, wider rows, and the
  regular-layout training path retain their existing producer policies.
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
positive delta means that the corresponding NVFP4 mode is slower than BF16.
The upstream baseline is revision `aebc6d1`; measurements were collected from
fork revision `a57bfdf`. The BF16 column follows the upstream runtime path,
while the NVFP4 training and policy changes are the fork paths described above.

The training comparison measures one forward and backward using reusable
prepared weights. NVFP4 uses the regular-layout Mega training pipeline, not
the inference-only interleaved weight layout. Refreshing the NVFP4 weight
operands from BF16 is outside the iteration. The NVFP4 backward continues to
use BF16 GEMMs.

| Local `T` | BF16 forward + backward | NVFP4 Mega forward + BF16 backward | NVFP4 delta | Four-over-Six NVFP4 Mega + BF16 backward | Four-over-Six delta |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.4381 ms | 0.5770 ms | +31.7% | 0.5829 ms | +33.0% |
| 32 | 0.4418 ms | 0.5796 ms | +31.2% | 0.5868 ms | +32.8% |
| 64 | 0.4495 ms | 0.5892 ms | +31.1% | 0.5975 ms | +32.9% |
| 128 | 0.4566 ms | 0.5939 ms | +30.1% | 0.6018 ms | +31.8% |
| 256 | 0.4793 ms | 0.5933 ms | +23.8% | 0.5987 ms | +24.9% |
| 512 | 0.5213 ms | 0.5975 ms | +14.6% | 0.6031 ms | +15.7% |
| 1,024 | 0.6243 ms | 0.7516 ms | +20.4% | 0.7641 ms | +22.4% |
| 2,048 | 0.9218 ms | 1.0845 ms | +17.6% | 1.1094 ms | +20.3% |
| 4,096 | 1.4966 ms | 1.7391 ms | +16.2% | 1.7840 ms | +19.2% |
| 8,192 | 2.6719 ms | 3.0593 ms | +14.5% | 3.1451 ms | +17.7% |
| 16,384 | 5.1195 ms | 5.7424 ms | +12.2% | 5.9190 ms | +15.6% |
| 32,768 | 10.1220 ms | 11.1511 ms | +10.2% | 11.5051 ms | +13.7% |

The rollout comparison measures forward only. NVFP4 weight conversion is
excluded: W13 uses the inference-only fused-SwiGLU interleaved layout, W2 is
also prepared ahead of time, and both prepared operands are reused. The two
NVFP4 modes differ only in whether Four-over-Six candidate selection is
enabled.

| Local `T` | BF16 forward | NVFP4 interleaved Mega forward | NVFP4 delta | Four-over-Six NVFP4 Mega forward | Four-over-Six delta |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.0872 ms | 0.0716 ms | -17.9% | 0.0728 ms | -16.5% |
| 32 | 0.0897 ms | 0.0708 ms | -21.1% | 0.0738 ms | -17.7% |
| 64 | 0.0926 ms | 0.0705 ms | -23.8% | 0.0741 ms | -20.0% |
| 128 | 0.0946 ms | 0.0704 ms | -25.6% | 0.0733 ms | -22.6% |
| 256 | 0.1091 ms | 0.0847 ms | -22.4% | 0.0906 ms | -16.9% |
| 512 | 0.1283 ms | 0.1156 ms | -9.9% | 0.1204 ms | -6.2% |
| 1,024 | 0.1749 ms | 0.1700 ms | -2.8% | 0.1814 ms | +3.7% |
| 2,048 | 0.2889 ms | 0.2770 ms | -4.1% | 0.2942 ms | +1.8% |
| 4,096 | 0.5032 ms | 0.4753 ms | -5.5% | 0.5133 ms | +2.0% |
| 8,192 | 0.8843 ms | 0.8612 ms | -2.6% | 0.9340 ms | +5.6% |
| 16,384 | 1.7157 ms | 1.6424 ms | -4.3% | 1.7959 ms | +4.7% |
| 32,768 | 3.3455 ms | 3.6088 ms | +7.9% | 3.9223 ms | +17.2% |

The `T=256` points estimate 64 routed rows per local expert and therefore
select the fork's one-warp-per-H2-row producer in both NVFP4 modes. The other
tabulated token counts lie outside its 64--96-row selection band. Forward-only
execution does not materialize the H2 Q-DQ operand used by the BF16 backward.

## Four-GPU T=4,096 Mega Training Breakdown

This full-save breakdown uses four NVIDIA B200 GPUs, expert parallelism of
four, local `T=4096`, `D=2048`, `F=768`, 128 global experts, top-k 8, CUDA
graphs, and regular-layout prepared weights. The recorded prepared-weight
direct measurements are 1.4966 ms for BF16 forward + backward, 1.7391 ms for
standard NVFP4 Mega forward plus BF16 backward, and 1.7840 ms with
Four-over-Six. The NVFP4 regressions are respectively 242.5 us or 16.2% and
287.4 us or 19.2%.

The phase measurements below are from one representative profiled CUDA-graph
replay on rank zero; a separate ten-replay profile confirmed the kernel names
and launch counts. BF16-to-NVFP4 weight preparation is excluded; weight
dequantization required by the BF16 backward GEMMs remains included. Every
CUDA kernel is assigned to one phase. These summed kernel times differ from
maximum-rank end-to-end medians because they exclude GPU gaps and use one rank
rather than the maximum across ranks.

### Forward, excluding weight preparation

| Step | BF16 | NVFP4 Mega | Four-over-Six NVFP4 Mega |
| --- | ---: | ---: | ---: |
| Input publication / NVFP4 quant | 6.5 us | 8.3 us | 11.2 us |
| Routing, planning, and kernel preparation | 38.0 us | 39.9 us | 39.9 us |
| BF16 W13 stage | 282.6 us | - | - |
| Persistent Mega forward | - | 543.2 us | 568.2 us |
| BF16 W2 stage + combine | 160.1 us | - | - |
| Dequant/save gathered X | - | 60.6 us | 51.9 us |
| Postprocess | 46.7 us | 49.3 us | 58.8 us |
| **Total** | **533.9 us** | **701.2 us** | **730.0 us** |

The persistent Mega forward is one kernel that performs peer gather, W13,
SwiGLU quantization, W2, and peer scatter. Standard NVFP4 Mega forward is
167.4 us slower than BF16 in summed rank-zero kernel time; Four-over-Six is
196.1 us slower.

### Backward, excluding weight preparation

| Step | BF16 | NVFP4 Mega | Four-over-Six NVFP4 Mega |
| --- | ---: | ---: | ---: |
| Planning/recompute scaffolding | 25.5 us | 34.1 us | 37.4 us |
| Reconstruct H2 | 50.6 us | 50.6 us | 64.2 us |
| Gradient routing/scaling | 51.5 us | 58.1 us | 58.2 us |
| Weight dequant for BF16 GEMMs | - | 67.9 us | 68.3 us |
| All DGRAD/WGRAD kernels + output clears | 793.1 us | 793.5 us | 793.0 us |
| Score gradient | 29.9 us | 29.2 us | 33.7 us |
| **Total** | **950.5 us** | **1033.4 us** | **1054.8 us** |

Standard NVFP4 backward is 82.9 us, or 8.7%, slower than BF16 in summed
rank-zero kernel time; Four-over-Six is 104.3 us, or 11.0%, slower. There is
no standalone H2 dequantization launch. In recompute, the SwiGLU/W2 producer
writes packed H2 for the unchanged NVFP4 W2 GEMM and decodes the same
register-resident qdata and E4M3 scale into BF16 H2 for backward. Full-save
uses its existing direct BF16 Q-DQ producer.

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
