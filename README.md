# NInfer-all — Tesla V100 (sm_70) fork with NemoChonk Nano TP2

Fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) adding two-GPU
tensor-parallel execution for **Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview** (MXFP4 v4
artifact) on Tesla V100: the routed expert bank is divided across two cards over a flint-style
expert exchange; dense weights stay on rank 0 apart from `wk` for narrow calls, the upper half
of the verify logits head, and its Q5_0 draft copy on rank 1. The Volta path adds FP16
tensor-core dense and prepacked MXFP4 expert products, SIMT attention, and a Q5_0 draft head.

- **KV cache:** stored in E4M3 rows by default (`--kv-dtype fp8`): keys, values and index keys as
  E4M3 codes plus one power-of-two exponent per 128, 656 B/token/layer against 1,280 B in BF16;
  the MTP layer keeps BF16.
- **Vision:** `--vision --vision-residency overlay` streams the 30 Pixtral encoder blocks (3.05 GiB)
  from pinned host RAM through two 104 MiB device slots; only the patch embedding, merger,
  projector and norms stay on the card.

Run: `ninfer-serve <model>.ninfer --devices 0,1 --tensor-parallel --expert-residency device --embedding-residency host --vision --vision-residency overlay --max-context 262144`

## Benchmarks

NemoChonk-Nano-95B-A7B-Preview MXFP4, 2× Tesla V100 32 GB, TP2 (flags above), 2 MTP drafts,
temperature 0, 128 new tokens per request, measured 2026-12-19:

| Context (prompt tokens) | Prefill (tok/s) | TTFT | Decode (tok/s) | Draft acceptance |
| ---: | ---: | ---: | ---: | ---: |
| 4,143 | 2,119 | 1.96 s | 116.2 | 57.4% |
| 8,114 | 2,315 | 3.51 s | 109.6 | 50.0% |
| 16,356 | 2,187 | 7.48 s | 108.7 | 50.0% |
| 33,018 | 1,952 | 16.91 s | 99.1 | 46.2% |
| 65,684 | 1,592 | 41.25 s | 94.6 | 45.5% |
| 131,538 | 1,171 | 112.33 s | 91.9 | 50.0% |

Decode runs the automatic 2 MTP drafts, so its rate follows each request's draft acceptance.
The 1.5 GiB token embedding sits in pinned host RAM (`--embedding-residency host`) to leave room
for the 262,144-token cache. Image request (768×512 PNG, 587-token prompt including 252 image
tokens): 1.3 s TTFT, 2.9 s total, 95.6 tok/s decode.

For reference, upstream NInfer-all on one Tesla V100 SXM2 32 GB with RAM experts (release
2026-12-18.12): 1,600 tok/s prefill, 2.6 s TTFT and 57.3 tok/s decode (64.1 with two drafts) on a
4,096-token prompt.

## Credits

- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) — the engine, Mistral 5 / NemoChonk support, E4M3 cache rows and vision overlay (PR #962, #963, commit 1e0601e24), releases and single-V100 figures; all contributors are listed in [CONTRIBUTORS.md](CONTRIBUTORS.md).
- [Neroued/ninfer](https://github.com/Neroued/ninfer), [Don-Chad/ninfer-3090](https://github.com/Don-Chad/ninfer-3090), [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) — upstream engine lineage.
- [drcain1/ninfer-volta](https://github.com/drcain1/ninfer-volta) — the Volta sm_70 engine port this fork's device path follows.
- [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) and the vLLM SM70 (PP3KIT23) tile kernels — MXFP4 prepack fragment layout used by the Volta expert path.
- [jackjusko/volta-f16q8v-flash-attention](https://github.com/jackjusko/volta-f16q8v-flash-attention) — Volta attention reference reviewed.
- [Mistral AI](https://huggingface.co/mistralai) — NemoChonk-Nano-95B-A7B-Preview weights.

Upstream documentation: https://iamwavecut.github.io/ninfer-all/docs/ · License: Apache-2.0, as upstream.
