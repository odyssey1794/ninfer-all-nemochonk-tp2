# Mistral 5 (NemoChonk Nano 95B-A7B) TP2 in ninfer-all — design

Status: iteration 10 draft (2026-12-18). Goal: run
`NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer` on 2x V100-32GB with
`--tensor-parallel` (ranks = 2), device experts, in one process on Ares.

## Current state (upstream bc820f912)

- `runtime/engine/mistral5_core.cpp:28` rejects `device.size() != 1 || options.tensor_parallel`
  ("Mistral 5 Nano runs on one GPU with context lookup or up to three MTP drafts").
  `docs/mistral5.md`: "CPU expert products, tensor parallelism and pipeline stages are
  unavailable for this model."
- The executor (`src/models/mistral5/executor.{h,cpp}`, `Executor(const Model&, DeviceContext&,
  Options)`) is monolithic single-device: `stream = device.entry().stream`, one WorkspaceArena,
  one ExpertDelivery, one set of sequence slots. `model.cpp:load()` binds whole matrices; no
  shard/share concept.
- `core/tensor_parallel.{h,cu}` exists and is proven by qwen3_5 (63 refs), qwen4_exp,
  deepseek_v41, flint: `TensorParallelExchange` (ranks(), slot_bytes(), forms Words/Whole/
  Scatter/ScatterFlags, transports Host/PeerRead/PeerWrite), `TensorParallelSum` (AddBf16/
  StoreBf16/StoreFp32). Runs in one process across devices (DeviceContext with several ranks).
- Shared-memory / host transport works between any two cards (PCIe P2P not assumed; V100-PCIE
  + V100-SXM2 on Ares will use Host transport).
- Upstream is actively improving mistral5 single-GPU perf (PR #946 prompt TC/layer-by-layer,
  #947 decode-speed, #948 batches). Watch for a TP PR; rebase often.

## Weight layout (from the v4 artifact bindings)

Global (rank-agnostic in single-GPU today): `text/tok_embeddings/weight` [262144,3072],
`text/output/weight` [262144,3072], `text/norm/weight` [3072], `text/wide_residual_readout/read_logit` [3].

72 sublayers (pattern): 32 'M' GDP mixers, 8 '*' DSA attention, 4 '-' dense FFN, 28 'E' MoE
markers (an 'E' follows the sublayer that also carries a shortcut MoE block).

Per GDP ('M') sublayer (hidden 3072, 24 qk heads x 128, 24 v heads x 64, 3 Householder):
- `attention/wq` [3072,3072], `wk` [9216,3072], `wv` [4608,3072]  (k = 24*3*128, v = 24*64*3)
- `q_conv1d` [3072,4], `k_conv1d` [9216,4], `v_conv1d` [4608,4]
- `w_decay` [24,3072], `w_beta` [72,3072] (=24*3), `decay/A_log` [24], `decay/dt_bias` [24]
- `wo_gate` [1536,3072], `o_norm` [1536] (=24*64), `wo` [3072,1536]
Per DSA ('*') sublayer (16 query heads x 256, 1 shared KV head 256, indexer 4 heads x 128):
- `attention/wq` [4096,3072], `wk` [256,3072], `wv` [256,3072], `wo` [3072,4096]
- `indexer/wq_b` [512,3072], `indexer/wk` [128,3072], `indexer/weights_proj` [4,3072],
  `indexer/q_input_norm` [3072]+bias, `indexer/k_norm` [128]+bias
Per '-' sublayer: `ffn/ffn/w1` [12288,3072], `ffn/ffn/w2` [3072,12288]
Per MoE block: `gate/weight` [512,3072] + `router_biases` [512], `routed_expert_down_proj`
[768,3072], `routed_expert_norm` [768], `routed_expert_up_proj` [3072,768],
`shared_experts/w1` [4096,3072], `shared_experts/w2` [3072,4096],
`experts/w1` [512*4096,768] and `experts/w2` [512*768,4096] (GGUF MXFP4, ungated),
`shortcut_moe_reader/read_logit` [3], `shortcut_moe_pre_norm` [3072]
Connections (per sublayer, both mixer and ffn): `*_connection/reader/read_logit` [3],
`writer/write_logit` [3], `writer/discount/retention_logit` [3], `*_norm/weight` [3072].
MTP block: `mtp/norm_e|norm_h|norm` [3072], `linear` [3072,6144], and `mtp/layers/0/...`
(one DSA layer + MoE, w1/w2 banks).

## Memory budget on 2x 32 GB V100 (device experts)

- Total 63.3 GB: routed experts 47.9 GB (44.6 GiB) + fixed 9.3 GiB.
- TP2 splits experts 256/256 = 22.3 GiB/rank.
- Splitting the fixed part by heads/rows/vocab: GDP ~1.95, DSA ~0.2, dense FFN 0.3, MoE dense
  (router+compress/expand/shared) ~0.8, embeddings+head 1.6 (vocab split) -> ~5 GiB/rank.
- Per rank ~27.4 GiB -> ~4.6 GiB left for KV, workspace, graph pools. Feasible on 32 GB.
- KV: DSA KV is tiny (1 kv head x 256 dims), per rank duplicated; GDP recurrence state per
  head shards.

## Sharding proposal (ranks = 2)

| Tensor | Split | Exchange |
|---|---|---|
| tok_embeddings | vocab rows 131072/rank (or rank0 whole + broadcast) | gather / rank0 send |
| output head | vocab rows 131072/rank; logits gathered or argmax per rank | logits need full vocab for sampling: exchange rows |
| GDP q/k/v/conv/decay/beta/a_log/dt/o_norm/wo_gate | heads 12/12 | row-split wo partial -> Sum (bf16 add) |
| GDP state (recurrence, conv history) | per-head shard, no exchange | none |
| DSA wq (16 q heads -> 8/8), wo rows split | heads 8/8 | partial -> Sum |
| DSA wk/wv (1 KV head) | replicate (both ranks) | none |
| DSA indexer (4 heads, topk 2048) | replicate weights, identical topk both ranks | none |
| Dense FFN w1/w2 | intermediates 12288 -> 6144/rank | partial -> Sum |
| MoE router/bias | replicate; top-10 selection identical | none |
| MoE experts w1/w2 | experts 512 -> 256/rank (bank slice by expert range) | weighted sum partial -> Sum |
| MoE compress/expand/latent_norm | replicate (or split expand rows) | none / Sum |
| shared_experts w1/w2 | split 2048/rank or replicate | Sum / none |
| connections (read/write/retention/norm) | replicate (3-vector logits) | none |
| MTP layer | same as a DSA layer + MoE block (replicate stem on rank0 like qwen3_5) | same |

Exchange points per sublayer: after wo (GDP/DSA), after dense FFN down, after MoE block sum.
Residual + wide-residual streams (3 residual vectors of 3072) replicated identically: all ranks
apply the same exchange result (protocol: reduce in rank order, single bf16 rounding).

## Implementation steps

1. `mistral5_core.cpp`: relax the guard for `device.size() == 2 && options.tensor_parallel`
   (reject other combos); build `shares` (like qwen3_5's TensorShare: gdp_head_begin/end,
   dsa_head_begin/end, ffn_begin/end, expert_begin/end, kv replicas) and
   `TensorParallelExchange` (Host transport on V100 PCIe).
2. `model.cpp:load()`: add shard parameters — bind per-rank weight slices (using artifact
   Binding parts cropping by head row ranges; for experts, slice of the packed bank rows) and
   allocate expert banks per rank (256 experts each). Keep a replica/scalar path for the
   replicated tensors.
3. `executor.cpp`: run a pass for both ranks in lockstep; after each row-parallel output
   projection (GDP attention out, DSA out, dense FFN down, MoE expert sum, shared expert),
   do a TensorParallelSum exchange; use exchange slots alternating like qwen3_5.
   Sequence state: GDP head states/KV pages per rank (duplicate for DSA KV).
   Decode graphs: capture per rank like qwen3_5.
4. Kernels: check row widths are runtime (from shapes) — mostly no change; MoE routing uses
   expert offset per rank (expert_begin 0/256).
5. Logits: either gather rows to rank0 (memcpy/exchange) or sample per rank and combine —
   pick gather for correctness first.
6. Tests: start with TP2 vs TP1 logit parity on a short prompt (compare first token), then
   pp/dec numbers on the Ares V100 pair.

## Open questions

- Does `TensorParallelExchange`'s Host transport need both GPUs in one process (yes,
  DeviceContext with ranks) and does it require same-driver peer access? (Host transport
  avoided that in qwen3_5.)
- Does the `quant` layout of GGUF MXFP4 expert banks support row slicing by expert range
  (the bank is a flat [E*W, L] parent; slicing rows per expert must stay on the quantified
  block boundaries -> E*W is a multiple of blocks, fine).
- Interaction with `--expert-residency host/disk` (TP2 should still work with host experts;
  then experts are pinned in host RAM, each rank only its 256 -> 22.3 GiB each, but both
  ranks in one process share the host pool).
