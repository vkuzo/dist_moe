# NVFP4 Forward and Backward

The graphs compare the current upstream BF16 training baseline with the NVFP4
training path added by this fork. Each execution path is shown in its own
vertical section. Upstream-owned forward-only inference behavior is outside
this comparison unless the fork changes it. The canonical local contracts
remain in [`docs/bf16_execution.md`](docs/bf16_execution.md) and
[`docs/nvfp4_execution.md`](docs/nvfp4_execution.md).

Legend:

```text
[P] persistent activation slot
[S] reusable scratch
[SYM] peer-addressable symmetric HBM
MEGAKERNEL: one persistent launch; numbered parts are not separate launches
Producer/consumer parts may pipeline by tile; numbering shows data dependency
executes: condition for body; a captured launch may remain as a predicated no-op
M_dense: routed-row capacity before per-expert NVFP4 kernel padding
M_pad: routed-row capacity after per-expert NVFP4 kernel padding
q(a_bf16) -> a_nvfp4: packed qdata and every required scale
a_q_dq_bf16 = dq(a_nvfp4)
```

### Dynamic NVFP4 weight-preparation subgraph

Every “dynamic W13/W2 NVFP4 weight preparation” node below expands to this
sequence. The pointwise scale operations are separate eager launches; only
shape-only expansion of the per-expert scale is a view.

```text
w_bf16 [E,N,K]
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: per-expert infinity-norm reduction                   │
│ inputs: w_bf16 [E,N,K]                                      │
│ outputs: w_amax_f32 [E]                                     │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: clamp per-expert amax                               │
│ inputs: w_amax_f32 [E]                                      │
│ outputs: w_amax_clamped_f32 [E]                             │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: reciprocal per-expert amax                          │
│ inputs: w_amax_clamped_f32 [E]                              │
│ outputs: w_amax_inv_f32 [E]                                 │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: form per-expert global scale                        │
│ inputs: w_amax_inv_f32 [E], format numerator                │
│ outputs: w_global_scale_f32 [E]                             │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: quantize_block_scaled                               │
│ inputs: w_bf16 [E,N,K], broadcast w_global_scale_f32 [E]    │
│ outputs: w_qdata [E,N,K/2], w_block_scale                   │
│ four-over-six candidate selection, when enabled, is fused   │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: reciprocal per-expert global scale                  │
│ inputs: w_global_scale_f32 [E]                              │
│ outputs: w_global_scale_inv_f32 [E]                         │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
w_nvfp4 = {w_qdata, w_block_scale, w_global_scale_inv_f32}
```

### Forward-only inference differences from upstream

Relative to current upstream, this fork changes two NVFP4 kernel policies:

- Four-over-Six candidate selection is fused into source activation, weight,
  and H2 quantization. It changes scale/qdata selection but adds no launch and
  keeps the upstream NVFP4 wire layout.
- For interleaved Mega decode, regular and Four-over-Six launches estimated at
  64--96 routed rows per local expert use one H2 quantization warp per row when
  `F <= 1536`. Other row estimates, wider H2, non-interleaved weights, and the
  training path retain the upstream producer-group width.

The persistent CuTe cache changes compilation ownership, not the runtime
kernel graph, and is therefore not drawn below.

## BF16

### Forward

```text
BF16 FORWARD
-----------------------------------------------------------------------------------------
Inputs: x_bf16, w13_bf16, w2_bf16, topk_ids, topk_scores, slot_id
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: copy_routing_and_dispatch                            │
│ inputs: x_bf16, topk_ids                                     │
│ outputs: dispatch_x_bf16 [SYM], routing_ids,                 │
│          routing_token_count                                 │
└──────────────────────────────┬───────────────────────────────┘
                               └─ dispatch barrier ─┐
                                                    ▼
                     dist_dispatch_routing: four-kernel training pipeline
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _gather_routing_metadata_kernel                      │
                     │ inputs: routing_ids [SYM], routing_token_count               │
                     │ outputs: gathered_routing_ids [S], initialized counters      │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _triton_dispatch_routing_split                       │
                     │ inputs: gathered_routing_ids, dispatch/combine peer pointers │
                     │ outputs: per-rank counts, sparse fwd/bwd gather pointers,    │
                     │          sparse scatter pointers, recv_by_rank               │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _triton_dispatch_routing_prefix                      │
                     │ inputs: per-rank counts, recv_by_rank                        │
                     │ outputs: expert_counts, compact_offsets, padded recv_by_rank │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _triton_dispatch_routing_combine                     │
                     │ inputs: sparse pointers, per-rank counts, compact_offsets    │
                     │ outputs: fwd_gather_ptrs, bwd_gather_ptrs, scatter_ptrs      │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    │
                                                    ├── recv_count =
                                                    │   recv_by_rank[local_rank]
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: device forward planner                               │
                     │ inputs: recv_count, recv_by_rank, slot_id                    │
                     │ outputs: need_recompute, forward_state, recv_snapshot        │
                     └──────────────────────────────┬───────────────────────────────┘
                                 ┌─────────────────┴───────────────────────────┐
                                 │                                             │
                             full-save                                     recompute
                                 │                                             ▼
                                 │        ┌──────────────────────────────────────────────────────────────┐
                                 │        │ KERNEL: copy_dispatch_to_activation                          │
                                 │        │ inputs: dispatch_x_bf16 [local SYM view],                    │
                                 │        │         forward_state.x_offset, need_recompute               │
                                 │        │ outputs: x_saved_bf16 [P]                                    │
                                 │        │ executes: training recompute only                            │
                                 │        └──────────────────────────────┬───────────────────────────────┘
                                 │                                       │
                                 └───────────────────┬───────────────────┘
                                                     │ paths rejoin
                                                     ▼
┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: peer gather + BF16 W13 GEMM                      │
│ inputs: dispatch_x_bf16, fwd_gather_ptrs, expert_counts,     │
│         w13_bf16                                             │
│ outputs: x_gathered_bf16, h1_bf16; default presets also      │
│          fuse SwiGLU and output h2_bf16                      │
│                                                              │
│ part 1: peer gather dispatch X                               │
│   inputs: dispatch_x_bf16 [SYM], fwd_gather_ptrs,            │
│           expert_counts                                      │
│   outputs: x_gathered_bf16 [P or S; written to local HBM]    │
│ part 2: BF16 W13 GEMM                                        │
│   inputs: x_gathered_bf16 [HBM], w13_bf16                    │
│   outputs: h1_bf16 [P or S; written to HBM]                  │
│ part 3, eligible presets only: SwiGLU                        │
│   inputs: rounded h1_bf16 fragment or h1_bf16 [HBM]          │
│   outputs: h2_bf16 [S; written to HBM]                       │
└──────────────────────────────┬───────────────────────────────┘
                               ├── x_gathered_bf16 [P] or [S]
                               ├── h1_bf16 [P] or [S]
                               │          │ when W13 does not fuse SwiGLU
                               │          ▼
                               │  ┌───────────────────────────────────────────┐
                               │  │ KERNEL: standalone BF16 SwiGLU            │
                               │  │ inputs: h1_bf16                            │
                               │  │ outputs: h2_bf16 [S]                       │
                               │  │ executes: only when W13 does not fuse      │
                               │  │           SwiGLU                           │
                               │  └─────────────────────┬─────────────────────┘
                               │                        │
                               └── h2_bf16 [S] when ────┤
                                   fused in W13         │
                                                        │ paths rejoin
                                                        ▼
                                                  h2_bf16 [S]
                                                        │
                                                        ▼
┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: BF16 W2 GEMM + peer scatter                      │
│ inputs: h2_bf16, w2_bf16, expert_counts, scatter_ptrs        │
│ outputs: h3_route_bf16 [SYM]                                 │
│                                                              │
│ part 1: BF16 W2 GEMM                                         │
│   inputs: h2_bf16 [HBM], w2_bf16, expert_counts              │
│   outputs: h3_bf16 fragment [registers; not written to HBM]  │
│ part 2: peer scatter                                         │
│   inputs: h3_bf16 fragment, scatter_ptrs                     │
│   outputs: h3_route_bf16 [SYM; written to owner HBM]         │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
h3_route_bf16 [SYM] ── combine barrier
          │
          ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: score × h3_route_bf16 + top-k reduction              │
│ inputs: h3_route_bf16, topk_scores                           │
│ outputs: y_bf16; full-save also writes h3_saved_bf16 [P]     │
└──────────────────────────────────────────────────────────────┘

Full-save: [x_gathered_bf16 [M_dense,D], h1_bf16 [M_dense,2F],
            h3_saved_bf16 [T,K,D]]
Recompute: [x_saved_bf16 [T,D]]

Both save: weights, topk_ids/scores, expert_counts, recv_count,
fwd_gather_ptrs, bwd_gather_ptrs, scatter_ptrs, recv_snapshot,
need_recompute, forward_state, slot and postprocess state.

h2_bf16 is never persistent.
```

### Backward

```text
BF16 BACKWARD
-----------------------------------------------------------------------------------------
Inputs: grad_y_bf16 and all saved forward tensors
Native w13_bf16, w2_bf16
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: device backward planner                              │
│ inputs: need_recompute, forward_state, recv_count,           │
│         recv_snapshot                                        │
│ outputs: backward_offsets                                    │
└──────────────────────────────┬───────────────────────────────┘
             ┌───────────┴────────────┐
             │                        │
         full-save                 recompute
             │                        │
 x_gathered_bf16 [P,M_dense,D] x_saved_bf16 [P,T,D]
 h1_bf16 [P,M_dense,2F]            │
 h3_saved_bf16 [P]                 ▼
             │       ┌───────────────────────────────────────────────┐
             │       │ KERNEL: publish saved X                       │
             │       │ inputs: x_saved_bf16 [P]                      │
             │       │ outputs: dispatch_x_bf16 [SYM]                │
             │       │ executes: backward recompute only             │
             │       └───────────────────────┬───────────────────────┘
             │                               │ dispatch barrier
             │                               ▼
             │  ┌──────────────────────────────────────────────────────┐
             │  │ MEGAKERNEL: BF16 W13 reconstruction                  │
             │  │ inputs: dispatch_x_bf16, fwd_gather_ptrs,            │
             │  │         expert_counts, w13_bf16                      │
             │  │ outputs: x_gathered_recomputed_bf16 [S],             │
             │  │          h1_recomputed_bf16 [S]                      │
             │  │                                                      │
             │  │ part 1: peer gather dispatch X                       │
             │  │   inputs: dispatch_x_bf16, fwd_gather_ptrs,          │
             │  │           expert_counts                              │
             │  │   outputs: x_gathered_recomputed_bf16                │
             │  │            [S; written to local HBM]                 │
             │  │ part 2: BF16 W13 GEMM                                │
             │  │   inputs: x_gathered_recomputed_bf16 [HBM],          │
             │  │           w13_bf16                                   │
             │  │   outputs: h1_recomputed_bf16 [S; written to HBM]    │
             │  │ executes: backward recompute only                    │
             │  └──────────────────────────┬───────────────────────────┘
             └─────────────────────────────┤
                                           ▼
select x_for_bwd_bf16, h1_for_bwd_bf16
                        │
                        ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: standalone SwiGLU                                    │
│ inputs: h1_for_bwd_bf16                                      │
│ outputs: h2_bf16 [S]                                         │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: conditional BF16 W2 GEMM + peer scatter          │
│ inputs: h2_bf16, w2_bf16, expert_counts, scatter_ptrs        │
│ outputs: h3_candidate_bf16 [SYM]                             │
│                                                              │
│ part 1: conditional BF16 W2 GEMM                             │
│   inputs: h2_bf16 [HBM], w2_bf16, expert_counts              │
│   outputs: h3_bf16 fragment [registers; not written to HBM]  │
│ part 2: peer scatter, when part 1 executes                   │
│   inputs: h3_bf16 fragment, scatter_ptrs                     │
│   outputs: h3_candidate_bf16 [SYM; written to owner HBM]     │
│ executes: backward recompute only                            │
└──────────────────────────────┬───────────────────────────────┘
                               │ conditional combine barrier
                               ▼
select h3_for_bwd_bf16 = h3_saved or h3_candidate
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: score/reduction backward                             │
│ inputs: grad_y_bf16, topk_scores, h3_for_bwd_bf16            │
│ outputs: grad_h3_route_bf16 [SYM], grad_scores [OUT]         │
└──────────────────────────────┬───────────────────────────────┘
                               │ combine barrier
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: BF16 W2 DGRAD + peer gather                      │
│ inputs: grad_h3_route_bf16, scatter_ptrs, expert_counts,     │
│         w2_bf16                                              │
│ outputs: grad_h3_gathered_bf16 [S], grad_h2_bf16 [S]         │
│                                                              │
│ part 1: peer gather grad H3                                  │
│   inputs: grad_h3_route_bf16 [SYM], scatter_ptrs,            │
│           expert_counts                                      │
│   outputs: grad_h3_gathered_bf16 [S; written to local HBM]   │
│ part 2: BF16 W2 DGRAD                                        │
│   inputs: grad_h3_gathered_bf16 [HBM], w2_bf16               │
│   outputs: grad_h2_bf16 [S; written to HBM]                  │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: BF16 W2 WGRAD                                        │
│ inputs: grad_h3_gathered_bf16, h2_bf16, expert_counts        │
│ outputs: grad_w2                                             │
└──────────────────────────────┬───────────────────────────────┘
                               │ H2 consumed; grad_h2_bf16 carried forward
                               ├──────────────────────────────────────────────────────────────────┐
                               │                                                                  │
                         fused path                                                    fallback path
                               │                                                                  │
                               ▼                                                                  ▼
┌──────────────────────────────────────────────────────────────┐   ┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: SwiGLU backward + W13 DGRAD                      │   │ KERNEL: standalone SwiGLU backward                           │
│ inputs: grad_h2_bf16, h1_for_bwd_bf16, w13_bf16,             │   │ inputs: grad_h2_bf16, h1_for_bwd_bf16                        │
│         bwd_gather_ptrs                                      │   │ outputs: grad_h1_bf16 [S]                                    │
│ outputs: grad_h1_bf16 [S], grad_x_route_bf16 [SYM]           │   │ executes: only when fused W13 DGRAD is ineligible            │
│                                                              │   └──────────────────────────────┬───────────────────────────────┘
│ part 1: SwiGLU backward                                      │                                  ▼
│   inputs: grad_h2_bf16, h1_for_bwd_bf16                      │   ┌──────────────────────────────────────────────────────────────┐
│   outputs: grad_h1_bf16 [S; written to HBM]                  │   │ MEGAKERNEL: BF16 W13 DGRAD + peer scatter                    │
│ part 2: BF16 W13 DGRAD                                       │   │ inputs: grad_h1_bf16, w13_bf16, bwd_gather_ptrs              │
│   inputs: grad_h1_bf16 [HBM], w13_bf16                       │   │ outputs: grad_x_route_bf16 [SYM]                             │
│   outputs: grad_x_bf16 fragment [registers]                  │   │                                                              │
│ part 3: peer scatter                                         │   │ part 1: BF16 W13 DGRAD                                       │
│   inputs: grad_x_bf16 fragment, bwd_gather_ptrs              │   │   inputs: grad_h1_bf16 [HBM], w13_bf16                       │
│   outputs: grad_x_route_bf16 [SYM; written to owner HBM]     │   │   outputs: grad_x_bf16 fragment [registers]                  │
│ executes: backward when the fused W13 DGRAD is eligible      │   │ part 2: peer scatter                                         │
└──────────────────────────────┬───────────────────────────────┘   │   inputs: grad_x_bf16 fragment, bwd_gather_ptrs              │
                               │                                   │   outputs: grad_x_route_bf16 [SYM; written to owner HBM]     │
                               │                                   │ executes: only when fused W13 DGRAD is ineligible            │
                               │                                   └──────────────────────────────┬───────────────────────────────┘
                               └─────────────────────────────────┬────────────────────────────────┘
                                                                 │ paths rejoin
                                                                 ▼
                                                  grad_h1_bf16 [S],
                                                  grad_x_route_bf16 [SYM]
                                                                 │
                                                                 ▼
                                  ┌──────────────────────────────────────────────────────────────┐
                                  │ KERNEL: BF16 W13 WGRAD                                       │
                                  │ inputs: grad_h1_bf16, x_for_bwd_bf16, expert_counts          │
                                  │ outputs: grad_w13                                            │
                                  └──────────────────────────────┬───────────────────────────────┘
                                                                 │ grad_x_route_bf16 carried;
                                                                 │ stream order only
                                                                 ▼
                                                  dispatch barrier
                                                                 │
                                                                 ▼
                                  ┌──────────────────────────────────────────────────────────────┐
                                  │ KERNEL: reduce_from_topk                                     │
                                  │ inputs: grad_x_route_bf16 [SYM], topk_ids                    │
                                  │ outputs: grad_x_bf16 [OUT]                                   │
                                  └──────────────────────────────────────────────────────────────┘

Outputs: grad_x_bf16, grad_scores, grad_w13, grad_w2
```

## NVFP4

### Staged forward

```text
IMPLEMENTED NVFP4 TRAINING FORWARD
-----------------------------------------------------------------------------------------
Inputs: x_bf16, w13_bf16, w2_bf16, topk_ids, topk_scores, slot_id
┌──────────────────────────────────────────────────────────────┐
│ SUBGRAPH: dynamic W13 NVFP4 weight preparation               │
│ inputs: w13_bf16                                             │
│ outputs: w13_nvfp4 [S; not saved]                            │
│ expands to the dynamic weight-preparation sequence above     │
│ executes: only when W13 is supplied as native BF16           │
└──────────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────────┐
│ SUBGRAPH: dynamic W2 NVFP4 weight preparation                │
│ inputs: w2_bf16                                              │
│ outputs: w2_nvfp4 [S; not saved]                             │
│ expands to the dynamic weight-preparation sequence above     │
│ executes: only when W2 is supplied as native BF16            │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│ KERNEL: copy routing                                         │
│ inputs: topk_ids                                             │
│ outputs: routing_ids, routing_token_count                    │
└──────────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: q/publish input X                                    │
│ inputs: x_bf16                                               │
│ outputs: x_nvfp4 = q(x_bf16) [SYM]                           │
└──────────────────────────────┬───────────────────────────────┘
                               └─ dispatch barrier ─┐
                                                    ▼
                     dist_dispatch_routing: four-kernel training pipeline
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _gather_routing_metadata_kernel                      │
                     │ inputs: routing_ids [SYM], routing_token_count               │
                     │ outputs: gathered_routing_ids [S], initialized counters      │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _triton_dispatch_routing_split                       │
                     │ inputs: gathered_routing_ids, dispatch/combine peer pointers │
                     │ outputs: per-rank counts, sparse fwd/bwd gather pointers,    │
                     │          sparse scatter pointers, recv_by_rank               │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _triton_dispatch_routing_prefix                      │
                     │ inputs: per-rank counts, recv_by_rank                        │
                     │ outputs: expert_counts, compact_offsets, padded recv_by_rank │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _triton_dispatch_routing_combine                     │
                     │ inputs: sparse pointers, per-rank counts, compact_offsets    │
                     │ outputs: fwd_gather_ptrs, bwd_gather_ptrs, scatter_ptrs      │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    │
                                                    ├── recv_count =
                                                    │   recv_by_rank[local_rank]
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: hybrid device forward planner                        │
                     │ inputs: recv_count, recv_by_rank, slot_id                    │
                     │ outputs: need_recompute, recompute_condition,                │
                     │          forward_offsets, activation_offsets, recv_snapshot  │
                     └──────────────────────────────┬───────────────────────────────┘
                                 ┌─────────────────┴───────────────────────────┐
                                 │                                             │
                             full-save                                     recompute
                                 │                                             ▼
                                 │        ┌──────────────────────────────────────────────────────────────┐
                                 │        │ KERNEL: copy_dispatch_to_activation                          │
                                 │        │ inputs: original local x_bf16, forward_offsets.x_offset,     │
                                 │        │         recompute_condition                                  │
                                 │        │ outputs: x_saved_bf16 [P]                                    │
                                 │        │ executes: training recompute only                            │
                                 │        └──────────────────────────────┬───────────────────────────────┘
                                 │                                       │
                                 └───────────────────┬───────────────────┘
                                                     │ paths rejoin
                                                     ▼
┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: staged NVFP4 W13 GEMM + peer gather              │
│ inputs: x_nvfp4 [SYM], w13_nvfp4                             │
│         fwd_gather_ptrs, expert_counts                       │
│ outputs: x_gathered_nvfp4 [S], h1_bf16 [P] or [S]            │
│                                                              │
│ part 1: peer gather/copy X NVFP4                             │
│   inputs: x_nvfp4 [SYM], fwd_gather_ptrs, expert_counts      │
│   outputs: x_gathered_nvfp4 [S; written to local HBM]        │
│ part 2: NVFP4 W13 GEMM                                       │
│   inputs: x_gathered_nvfp4 [HBM], w13_nvfp4                  │
│   outputs: h1_bf16 [P or S; written to HBM]                  │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ├── x_gathered_nvfp4 [S]
                               │          │ full-save only
                               │          ▼
                               │  ┌───────────────────────────────────────────┐
                               │  │ KERNEL: dq(x_gathered_nvfp4)              │
                               │  │ inputs: x_gathered_nvfp4 [S]              │
                               │  │ outputs: x_q_dq_for_bwd_bf16 [P,M_pad,D]  │
                               │  │ executes: training full-save only         │
                               │  └─────────────────────┬─────────────────────┘
                               │                        │
                               └── h1_bf16 [P] or [S] ──┤
                                                        │ stream-order join
                                                        ▼
┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: q(SwiGLU) + NVFP4 W2 GEMM + peer scatter         │
│ inputs: h1_bf16, w2_nvfp4, expert_counts, scatter_ptrs       │
│ outputs: h2_nvfp4 [S], h3_route_bf16 [SYM]                   │
│                                                              │
│ part 1: q(SwiGLU(h1_bf16))                                   │
│   inputs: h1_bf16 [HBM], expert_counts                       │
│   outputs: h2_nvfp4 [S; written to HBM]                      │
│ part 2: NVFP4 W2 GEMM                                        │
│   inputs: h2_nvfp4 [HBM], w2_nvfp4                           │
│   outputs: h3_bf16 fragment [registers; not written to HBM]  │
│ part 3: peer scatter                                         │
│   inputs: h3_bf16 fragment, scatter_ptrs                     │
│   outputs: h3_route_bf16 [SYM; written to owner HBM]         │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
h3_route_bf16 [SYM] ── combine barrier
     │
     ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: score × h3_route_bf16 + top-k reduction              │
│ inputs: h3_route_bf16, topk_scores                           │
│ outputs: y_bf16; full-save also writes h3_saved_bf16 [P]     │
└──────────────────────────────────────────────────────────────┘

Full-save: [x_q_dq_for_bwd_bf16 [M_pad,D],
            h1_bf16 [M_pad,2F], h3_saved_bf16 [T,K,D]]
Recompute: [x_saved_bf16 [T,D]]

Fixed state retains every named metadata tensor:
expert_counts, fwd_gather_ptrs, bwd_gather_ptrs, scatter_ptrs,
recv_count, recv_snapshot, need_recompute, recompute_condition,
forward_offsets, activation_offsets, slot and postprocess state.
Native BF16 weights and topk_ids/scores are also retained.

x_gathered_nvfp4, h2_nvfp4, published x_nvfp4, w13_nvfp4, and
w2_nvfp4 are transient. Saved x_q_dq_for_bwd_bf16 and h1_bf16
retain the M_pad routed-row layout in this fork.
```

### Backward

```text
IMPLEMENTED NVFP4 TRAINING BACKWARD
-----------------------------------------------------------------------------------------
Same grad_y_bf16 and saved NVFP4-forward state
Native w13_bf16, w2_bf16
┌──────────────────────────────────────────────────────────────┐
│ SUBGRAPH: dynamic W13 NVFP4 weight preparation               │
│ inputs: w13_bf16                                             │
│ outputs: w13_nvfp4 [S]                                       │
│ expands to the dynamic weight-preparation sequence above     │
│ executes: only for native BF16 W13                           │
└──────────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────────┐
│ SUBGRAPH: dynamic W2 NVFP4 weight preparation                │
│ inputs: w2_bf16                                              │
│ outputs: w2_nvfp4 [S]                                        │
│ expands to the dynamic weight-preparation sequence above     │
│ executes: only for native BF16 W2                            │
└──────────────────────────────────────────────────────────────┘
Packed operands coexist; BF16 weight dequant is deferred.

┌──────────────────────────────────────────────────────────────┐
│ KERNEL: device backward planner                              │
│ inputs: need_recompute, recompute_condition,                 │
│         forward_offsets, activation_offsets, recv_count,     │
│         recv_snapshot, slot_id                               │
│ outputs: backward_offsets, backward_activation_offsets       │
└──────────────────────────────┬───────────────────────────────┘
             ┌───────────┴────────────┐
             │                        │
         full-save                 recompute
             │                        │
x_q_dq_for_bwd_bf16 [P,M_pad,D]  x_saved_bf16 [P,T,D]
h1_bf16 [P,M_pad,2F]              │
h3_saved_bf16 [P]                 ▼
             │       ┌───────────────────────────────────────────────┐
             │       │ KERNEL: conditional load saved X              │
             │       │ inputs: x_saved_bf16 [P]                      │
             │       │ outputs: local_x_bf16                         │
             │       │ executes: backward recompute only             │
             │       └───────────────────────┬───────────────────────┘
             │                               ▼
             │       ┌────────────────────────────────────────────────┐
             │       │ KERNEL: q/publish saved X                      │
             │       │ inputs: local_x_bf16                           │
             │       │ outputs: x_nvfp4 [SYM]                         │
             │       │ executes: every backward                       │
             │       │ output used only by recompute                  │
             │       └───────────────────────┬────────────────────────┘
             │                               │ dispatch barrier
             │                               ▼
             │  ┌──────────────────────────────────────────────────────┐
             │  │ MEGAKERNEL: NVFP4 W13 reconstruction                 │
             │  │ inputs: x_nvfp4, fwd_gather_ptrs,                    │
             │  │         expert_counts, w13_nvfp4                     │
             │  │ outputs: x_gathered_recomputed_nvfp4 [S],            │
             │  │          h1_recomputed_bf16 [S]                      │
             │  │                                                      │
             │  │ part 1: peer gather/copy X NVFP4                     │
             │  │   inputs: x_nvfp4 [SYM], fwd_gather_ptrs,            │
             │  │           expert_counts                              │
             │  │   outputs: x_gathered_recomputed_nvfp4               │
             │  │            [S; written to local HBM]                 │
             │  │ part 2: NVFP4 W13 GEMM                               │
             │  │   inputs: x_gathered_recomputed_nvfp4 [HBM],         │
             │  │           w13_nvfp4                                  │
             │  │   outputs: h1_recomputed_bf16 [S; written to HBM]    │
             │  │ executes: backward recompute only                    │
             │  └──────────────────────────┬───────────────────────────┘
             └─────────────────────────────┤
                                           ▼
select h1_for_bwd_bf16

Recompute X reconstruction:
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: dq(x_gathered_recomputed_nvfp4)                      │
│ inputs: x_gathered_recomputed_nvfp4 [S]                      │
│ outputs: x_q_dq_recomputed_bf16 [S]                          │
│ executes: backward recompute only                            │
└──────────────────────────────────────────────────────────────┘
x_q_dq_for_bwd_bf16 [P; full-save] ──────────┐
x_q_dq_recomputed_bf16 [S; recompute] ───────┤
                                              ▼
select x_q_dq_for_bwd_bf16

H2 reconstruction mode split (exactly one body executes).
Full-save path:
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: dq(q(SwiGLU(h1_for_bwd_bf16)))                       │
│ inputs: h1_for_bwd_bf16 [P]                                  │
│ outputs: h2_q_dq_bf16 [S]                                    │
│ executes: backward full-save only                            │
└──────────────────────────────────────────────────────────────┘

Recompute path:
┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: q(SwiGLU) + NVFP4 W2 GEMM + peer scatter         │
│ inputs: h1_for_bwd_bf16, w2_nvfp4, expert_counts,            │
│         scatter_ptrs                                         │
│ outputs: h2_nvfp4 = q(SwiGLU(h1_for_bwd_bf16)) [S],          │
│          h2_q_dq_bf16 [S],                                   │
│          h3_candidate_bf16 [SYM]                             │
│                                                              │
│ part 1: q(SwiGLU(h1_for_bwd_bf16))                           │
│   inputs: h1_for_bwd_bf16 [HBM], expert_counts               │
│   outputs: h2_nvfp4 [S; written to HBM for the GEMM],        │
│            h2_q_dq_bf16 [S; decoded from the same registers] │
│ part 2: NVFP4 W2 GEMM                                        │
│   inputs: h2_nvfp4 [HBM], w2_nvfp4                           │
│   outputs: h3_bf16 fragment [registers; not written to HBM]  │
│ part 3: peer scatter                                         │
│   inputs: h3_bf16 fragment, scatter_ptrs                     │
│   outputs: h3_candidate_bf16 [SYM; written to owner HBM]     │
│ executes: backward recompute only                            │
└──────────────────────────────┬───────────────────────────────┘
                               │ adapter combine barrier
                               ▼
                               h3_candidate peer-visible

full-save H2 producer ─────────────────────────┐
recompute fused H2 side output ────────────────┤
                                               ▼
                                  h2_q_dq_bf16 [S]

h3_saved_bf16 [P; full-save] ──────────────────┐
h3_candidate_bf16 [SYM; recompute] ────────────┤
                                               ▼
select h3_for_bwd_bf16 = h3_saved or h3_candidate

┌──────────────────────────────────────────────────────────────┐
│ KERNEL: shared BF16 score/reduction backward                 │
│ inputs: grad_y_bf16, topk_scores, h3_for_bwd_bf16            │
│ outputs: grad_h3_route_bf16 [SYM], grad_scores [OUT]         │
└──────────────────────────────┬───────────────────────────────┘
                               │ combine barrier
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: dq(w2_nvfp4)                                         │
│ inputs: w2_nvfp4                                             │
│ outputs: w2_q_dq_bf16 [S]                                    │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: shared BF16 W2 DGRAD + peer gather               │
│ inputs: grad_h3_route_bf16, scatter_ptrs, expert_counts,     │
│         w2_q_dq_bf16                                         │
│ outputs: grad_h3_gathered_bf16 [S], grad_h2_bf16 [S]         │
│                                                              │
│ part 1: peer gather grad H3                                  │
│   inputs: grad_h3_route_bf16 [SYM], scatter_ptrs,            │
│           expert_counts                                      │
│   outputs: grad_h3_gathered_bf16 [S; written to local HBM]   │
│ part 2: BF16 W2 DGRAD                                        │
│   inputs: grad_h3_gathered_bf16 [HBM], w2_q_dq_bf16          │
│   outputs: grad_h2_bf16 [S; written to HBM]                  │
└──────────────────────────────┬───────────────────────────────┘
                               │ w2_q_dq_bf16 released
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: shared BF16 W2 WGRAD                                 │
│ inputs: grad_h3_gathered_bf16, h2_q_dq_bf16, expert_counts   │
│ outputs: grad_w2                                             │
└──────────────────────────────┬───────────────────────────────┘
                               │ H2 consumed; grad_h2_bf16 carried forward
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: dq(w13_nvfp4)                                        │
│ inputs: w13_nvfp4                                            │
│ outputs: w13_q_dq_bf16 [S]                                   │
└──────────────────────────────┬───────────────────────────────┘
                               ├──────────────────────────────────────────────────────────────────┐
                               │                                                                  │
                         fused path                                                    fallback path
                               │                                                                  │
                               ▼                                                                  ▼
┌──────────────────────────────────────────────────────────────┐   ┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: shared SwiGLU backward + W13 DGRAD               │   │ KERNEL: shared standalone SwiGLU backward                    │
│ inputs: grad_h2_bf16, h1_for_bwd_bf16, w13_q_dq_bf16,        │   │ inputs: grad_h2_bf16, h1_for_bwd_bf16                        │
│         bwd_gather_ptrs                                      │   │ outputs: grad_h1_bf16 [S]                                    │
│ outputs: grad_h1_bf16 [S], grad_x_route_bf16 [SYM]           │   │ executes: only when fused W13 DGRAD is ineligible            │
│                                                              │   └──────────────────────────────┬───────────────────────────────┘
│ part 1: SwiGLU backward                                      │                                  ▼
│   inputs: grad_h2_bf16, h1_for_bwd_bf16                      │   ┌──────────────────────────────────────────────────────────────┐
│   outputs: grad_h1_bf16 [S; written to HBM]                  │   │ MEGAKERNEL: shared BF16 W13 DGRAD + peer scatter             │
│ part 2: BF16 W13 DGRAD                                       │   │ inputs: grad_h1_bf16, w13_q_dq_bf16, bwd_gather_ptrs         │
│   inputs: grad_h1_bf16 [HBM], w13_q_dq_bf16                  │   │ outputs: grad_x_route_bf16 [SYM]                             │
│   outputs: grad_x_bf16 fragment [registers]                  │   │                                                              │
│ part 3: peer scatter                                         │   │ part 1: BF16 W13 DGRAD                                       │
│   inputs: grad_x_bf16 fragment, bwd_gather_ptrs              │   │   inputs: grad_h1_bf16 [HBM], w13_q_dq_bf16                  │
│   outputs: grad_x_route_bf16 [SYM; written to owner HBM]     │   │   outputs: grad_x_bf16 fragment [registers]                  │
│ executes: backward when the fused W13 DGRAD is eligible      │   │ part 2: peer scatter                                         │
└──────────────────────────────┬───────────────────────────────┘   │   inputs: grad_x_bf16 fragment, bwd_gather_ptrs              │
                               │                                   │   outputs: grad_x_route_bf16 [SYM; written to owner HBM]     │
                               │                                   │ executes: only when fused W13 DGRAD is ineligible            │
                               │                                   └──────────────────────────────┬───────────────────────────────┘
                               └─────────────────────────────────┬────────────────────────────────┘
                                                                 │ paths rejoin
                                                                 ▼
                                                  grad_h1_bf16 [S],
                                                  grad_x_route_bf16 [SYM]
                                                                 │
                                                                 ▼
                                  ┌──────────────────────────────────────────────────────────────┐
                                  │ KERNEL: shared BF16 W13 WGRAD                                │
                                  │ inputs: grad_h1_bf16, x_q_dq_for_bwd_bf16, expert_counts     │
                                  │ outputs: grad_w13                                            │
                                  └──────────────────────────────┬───────────────────────────────┘
                                                                 │ w13_q_dq_bf16 released;
                                                                 │ grad_x_route_bf16 carried
                                                                 ▼
                                                  dispatch barrier
                                                                 │
                                                                 ▼
                                  ┌──────────────────────────────────────────────────────────────┐
                                  │ KERNEL: shared BF16 reduce_from_topk                         │
                                  │ inputs: grad_x_route_bf16 [SYM], topk_ids                    │
                                  │ outputs: grad_x_bf16 [OUT]                                   │
                                  └──────────────────────────────────────────────────────────────┘

Outputs: grad_x_bf16, grad_scores, grad_w13, grad_w2; slot rewound
```

### Mega forward

```text
IMPLEMENTED NVFP4 MEGA TRAINING FORWARD
-----------------------------------------------------------------------------------------
Inputs: x_bf16, w13_bf16, w2_bf16, topk_ids, topk_scores, slot_id
┌──────────────────────────────────────────────────────────────┐
│ SUBGRAPH: dynamic W13 NVFP4 weight preparation               │
│ inputs: w13_bf16                                             │
│ outputs: w13_nvfp4 [S; not saved]                            │
│ expands to the dynamic weight-preparation sequence above     │
│ executes: only when W13 is supplied as native BF16           │
└──────────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────────┐
│ SUBGRAPH: dynamic W2 NVFP4 weight preparation                │
│ inputs: w2_bf16                                              │
│ outputs: w2_nvfp4 [S; not saved]                             │
│ expands to the dynamic weight-preparation sequence above     │
│ executes: only when W2 is supplied as native BF16            │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│ KERNEL: copy routing                                         │
│ inputs: topk_ids                                             │
│ outputs: routing_ids, routing_token_count                    │
└──────────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: q/publish input X                                    │
│ inputs: x_bf16                                               │
│ outputs: x_nvfp4 = q(x_bf16) [SYM]                           │
└──────────────────────────────┬───────────────────────────────┘
                               └─ dispatch barrier ─┐
                                                    ▼
                     dist_dispatch_routing: four-kernel training pipeline
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _gather_routing_metadata_kernel                      │
                     │ inputs: routing_ids [SYM], routing_token_count               │
                     │ outputs: gathered_routing_ids [S], initialized counters      │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _triton_dispatch_routing_split                       │
                     │ inputs: gathered_routing_ids, dispatch/combine peer pointers │
                     │ outputs: per-rank counts, sparse fwd/bwd gather pointers,    │
                     │          sparse scatter pointers, recv_by_rank               │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _triton_dispatch_routing_prefix                      │
                     │ inputs: per-rank counts, recv_by_rank                        │
                     │ outputs: expert_counts, compact_offsets, padded recv_by_rank │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: _triton_dispatch_routing_combine                     │
                     │ inputs: sparse pointers, per-rank counts, compact_offsets    │
                     │ outputs: fwd_gather_ptrs, bwd_gather_ptrs, scatter_ptrs      │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    │
                                                    ├── recv_count =
                                                    │   recv_by_rank[local_rank]
                                                    ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ KERNEL: hybrid device forward planner                        │
                     │ inputs: recv_count, recv_by_rank, slot_id                    │
                     │ outputs: need_recompute, recompute_condition,                │
                     │          forward_offsets, activation_offsets, recv_snapshot  │
                     └──────────────────────────────┬───────────────────────────────┘
                                 ┌─────────────────┴───────────────────────────┐
                                 │                                             │
                             full-save                                     recompute
                                 │                                             ▼
                                 │        ┌──────────────────────────────────────────────────────────────┐
                                 │        │ KERNEL: copy_dispatch_to_activation                          │
                                 │        │ inputs: original local x_bf16, forward_offsets.x_offset,     │
                                 │        │         recompute_condition                                  │
                                 │        │ outputs: x_saved_bf16 [P]                                    │
                                 │        │ executes: training recompute only                            │
                                 │        └──────────────────────────────┬───────────────────────────────┘
                                 │                                       │
                                 └───────────────────┬───────────────────┘
                                                     │ paths rejoin
                                                     ▼
┌──────────────────────────────────────────────────────────────┐
│ MEGAKERNEL: persistent NVFP4 forward                         │
│ inputs: x_nvfp4 [SYM], w13_nvfp4, w2_nvfp4,                  │
│         fwd_gather_ptrs, scatter_ptrs, expert_counts         │
│ outputs: x_row_nvfp4 [S; qdata + block scales + row inverse  │
│          scales in HBM],                                     │
│          h1_bf16 [P or S; HBM], h2_nvfp4 [S; HBM],           │
│          h3_route_bf16 [SYM]                                 │
│                                                              │
│ Parts pipeline by chunk; they are not separate launches.     │
│ part 1: peer gather/copy X NVFP4                             │
│   inputs: x_nvfp4 [SYM], fwd_gather_ptrs, expert_counts      │
│   outputs: x_row_nvfp4 [S; written to local HBM]             │
│ part 2: NVFP4 W13 GEMM                                       │
│   inputs: x_row_nvfp4 [HBM], w13_nvfp4                       │
│   outputs: h1_bf16 [P or S; written to HBM]                  │
│ part 3: q(SwiGLU(h1_bf16))                                   │
│   inputs: h1_bf16 [HBM]                                      │
│   outputs: h2_nvfp4 [S; written to HBM]                      │
│ part 4: NVFP4 W2 GEMM                                        │
│   inputs: h2_nvfp4 [HBM], w2_nvfp4                           │
│   outputs: h3_bf16 fragment [registers; not written to HBM]  │
│ part 5: peer scatter                                         │
│   inputs: h3_bf16 fragment, scatter_ptrs                     │
│   outputs: h3_route_bf16 [SYM; written to owner HBM]         │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ├── h1_bf16 [P or S; HBM]
                               ├── h2_nvfp4 [S; HBM]
                               ├── h3_route_bf16 [SYM] ─────────────────────────────┐
                               │                                                    │
                               └── training full-save save-X side path              │
                                            │                                       │
                         ┌──────────────────┴──────────────────┐                    │
                         │                                     │                    │
              canonical scale rows                    paged scale rows              │
              BLOCK_SIZE_N % 128 == 0               BLOCK_SIZE_N % 128 != 0       │
              (usually larger-token schedules)      (usually smaller-token)       │
              reuse x_row_nvfp4                               ▼                    │
                         │        ┌──────────────────────────────────────────────┐   │
                         │        │ KERNEL: peer gather/copy NVFP4 X             │   │
                         │        │ inputs: x_nvfp4 [SYM], fwd_gather_ptrs,       │   │
                         │        │         recv_count                            │   │
                         │        │ outputs: x_gathered_nvfp4 [S; canonical]      │   │
                         │        │ executes: training full-save, paged scale     │   │
                         │        │           layout only                         │   │
                         │        └──────────────────────┬───────────────────────┘   │
                         └──────────────────┬────────────┘                           │
                                            │ select x_for_bwd_nvfp4                │
                                            │ dispatch-lifetime barrier             │
                                            ▼                                       │
             ┌──────────────────────────────────────────────────────────────┐       │
             │ KERNEL: dq(x_for_bwd_nvfp4)                                 │       │
             │ inputs: x_row_nvfp4 [S] or x_gathered_nvfp4 [S; canonical]  │       │
             │ outputs: x_q_dq_for_bwd_bf16 [P,M_pad,D]                    │       │
             │ executes: training full-save only                           │       │
             └──────────────────────────────┬───────────────────────────────┘       │
                                            └───────────────────────────────────────┤
                                                                                    ▼
h3_route_bf16 [SYM] ── combine barrier
     │
     ▼
┌──────────────────────────────────────────────────────────────┐
│ KERNEL: score × h3_route_bf16 + top-k reduction              │
│ inputs: h3_route_bf16, topk_scores                           │
│ outputs: y_bf16; full-save also writes h3_saved_bf16 [P]     │
└──────────────────────────────────────────────────────────────┘

Full-save: [x_q_dq_for_bwd_bf16 [M_pad,D],
            h1_bf16 [M_pad,2F], h3_saved_bf16 [T,K,D]]
Recompute: [x_saved_bf16 [T,D]]

Fixed state retains every named metadata tensor:
expert_counts, fwd_gather_ptrs, bwd_gather_ptrs, scatter_ptrs,
recv_count, recv_snapshot, need_recompute, recompute_condition,
forward_offsets, activation_offsets, slot and postprocess state.
Native BF16 weights and topk_ids/scores are also retained.

x_row_nvfp4, fallback x_gathered_nvfp4, h2_nvfp4, published x_nvfp4,
w13_nvfp4, and
w2_nvfp4 are transient. Saved x_q_dq_for_bwd_bf16 and h1_bf16
retain the M_pad routed-row layout in this fork.
```

At the shared BF16 gradient-math boundary, NVFP4 supplies these reconstructed
operands:

```text
BF16:   x_for_bwd_bf16, h2_bf16, w13_bf16, w2_bf16
NVFP4:  x_q_dq_for_bwd_bf16,
        h2_q_dq_bf16,
        w13_q_dq_bf16,
        w2_q_dq_bf16

w2_q_dq_bf16 and w13_q_dq_bf16 are materialized just in time for their
respective DGRAD kernels and never coexist.
```
