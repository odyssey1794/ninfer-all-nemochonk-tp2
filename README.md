# NInfer-all — Tesla V100 (sm_70) fork with NemoChonk Nano TP2

Fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) adding two-GPU
tensor-parallel execution for **Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview** (MXFP4 v4
artifact) on Tesla V100: the routed expert bank is divided across two cards over a flint-style
expert exchange; dense weights stay on rank 0 apart from `wk` for narrow calls, the upper half
of the verify logits head, and its Q5_0 draft copy on rank 1. The Volta path adds FP16
tensor-core dense and prepacked MXFP4 expert products, SIMT attention, and a Q5_0 draft head.

Run: `ninfer-serve <model>.ninfer --devices 0,1 --tensor-parallel --expert-residency device --max-context 65536`

## Benchmarks

NemoChonk-Nano-95B-A7B-Preview MXFP4, temperature 0:

| Setup | Prompt | Prefill (tok/s) | TTFT | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| **This fork — TP2**, 2× Tesla V100 32 GB, device experts, 2 MTP drafts | 2,573 tok | **2,855** | **0.90 s** | **120.1** (77.6% draft acceptance) |
| Upstream NInfer-all, 1× Tesla V100 SXM2 32 GB, RAM experts (release 2026-12-18.12) | 4,096 tok | 1,600 | 2.6 s | 57.3 (64.1 with 2 drafts) |
| Starting point: NInfer-all 2026-12-17.4, 1× Tesla V100, RAM experts | ~3,000 tok | 70.8 | 43.6 s | 38.4 |

Fresh prompts measured 2,802–2,858 tok/s prefill (TTFT 0.90–0.92 s); warm decode 119.9–121.4 tok/s
at 77.6% draft acceptance.

## Credits

- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) — the engine, Mistral 5 / NemoChonk support, releases and single-V100 figures; all contributors are listed in [CONTRIBUTORS.md](CONTRIBUTORS.md).
- [Neroued/ninfer](https://github.com/Neroued/ninfer), [Don-Chad/ninfer-3090](https://github.com/Don-Chad/ninfer-3090), [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) — upstream engine lineage.
- [drcain1/ninfer-volta](https://github.com/drcain1/ninfer-volta) — the Volta sm_70 engine port this fork's device path follows.
- [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) and the vLLM SM70 (PP3KIT23) tile kernels — MXFP4 prepack fragment layout used by the Volta expert path.
- [jackjusko/volta-f16q8v-flash-attention](https://github.com/jackjusko/volta-f16q8v-flash-attention) — Volta attention reference reviewed.
- [Mistral AI](https://huggingface.co/mistralai) — NemoChonk-Nano-95B-A7B-Preview weights.

Upstream documentation: https://iamwavecut.github.io/ninfer-all/docs/ · License: Apache-2.0, as upstream.
