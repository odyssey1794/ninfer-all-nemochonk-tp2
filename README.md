# NInfer-all — Tesla V100 (sm_70) fork: NemoChonk Nano TP2

Fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) adding two-GPU
tensor-parallel execution for **Mistral 5 Nano / NemoChonk Nano 95B-A7B** on 2× Tesla V100 PCIe
32 GB: the
routed expert bank is divided across two cards over a flint-style expert exchange; dense weights
stay on rank 0 apart from `wk` for narrow calls, the upper half of the verify logits head, and its
Q5_0 draft copy on rank 1. The Volta path adds FP16 tensor-core dense and prepacked MXFP4 expert
products, SIMT attention, and a Q5_0 draft head.

## Model

- **Base model:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  (Mistral AI + NVIDIA) — 95.2B total / 6.7B active parameters, hidden 3,072, 512 routed experts
  (10 a token, plus 1 shared), 8 sparse-attention layers with a 128-wide indexer, 32 GDP mixer
  layers, a 30-block Pixtral image encoder, one MTP block, NoPE context up to 1,048,576.
- **Quant / artifact used:** [WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all),
  file `NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer` (63.3 GB / 58.1 GiB):
  MXFP4 routed experts (E8M0 scale + 32 E2M1 codes per block), dense matrices BF16, router
  biases and norms FP32, BF16 token embedding. At load this fork converts the dense matrices to
  FP16 in memory and permutes the expert codes into the Volta `mma.m8n8k4` (prepacked) layout;
  the artifact file is used as published.
- **License:** engine code Apache-2.0 (as upstream); weights under the
  [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).
  The vision encoder is enabled in this fork; video is not supported.

```bash
hf download WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer --local-dir models
```

## Build (sm_70)

Tested on 2× Tesla V100 PCIe 32 GB (sm_70), Debian 12, gcc-12/g++-12, CMake ≥ 3.28, CUDA 12.9
(`nvcc` 12.9.86). Full upstream prerequisites: [docs/build-linux.md](docs/build-linux.md). Media sources (ffmpeg, dav1d, mbedtls)
are fetched by `scripts/fetch-media-sources.sh`; `meson` is needed for dav1d.

```bash
scripts/fetch-media-sources.sh
cmake -S . -B build-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-12 -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=OFF \
  -DNINFER_BUILD_BENCHMARKS=OFF
cmake --build build-sm70 --parallel 4
```

## Launch

Tested on two 32 GB Tesla V100 PCIe cards (sm_70, CUDA 12.9 build). Host RAM holds the pinned token embedding
(1.5 GiB), the streamed vision blocks (3.05 GiB) and the default 8 GiB context cache — leave
~16 GiB or more free.

```bash
./build-sm70/apps/ninfer-serve models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --host 0.0.0.0 --port 8095 --model-id nemochonk-nano \
  --devices 0,1 --tensor-parallel --expert-residency device \
  --embedding-residency host --kv-dtype fp8 \
  --vision --vision-residency overlay --max-context 262144
```

| Flag | Purpose |
| --- | --- |
| `--devices 0,1 --tensor-parallel` | both V100s share every layer; routed experts are divided by free VRAM and bandwidth (208 experts on GPU0, 304 on GPU1 on 2× V100) |
| `--expert-residency device` | all 58.1 GiB of text weights live on the two cards |
| `--embedding-residency host` | puts the 1.5 GiB BF16 embedding in pinned host RAM, read in place; leaves VRAM for the 256K KV cache |
| `--kv-dtype fp8` | default for Mistral 5 here: E4M3-row cache — keys, values and index keys as E4M3 codes plus one power-of-two exponent per 128, 656 B/token/layer (vs 1,280 B BF16); MTP layer stays BF16 |
| `--vision --vision-residency overlay` | enables the Pixtral image encoder; its 30 blocks (3.05 GiB) stay in pinned host RAM and stream through two 104 MiB device slots |
| `--max-context 262144` | 256K context ceiling; KV ~1.6 GiB, rank 0 has ~100 MiB free after startup |
| `--host 0.0.0.0 --port 8095 --model-id nemochonk-nano` | OpenAI/Anthropic-compatible server endpoints (`/v1/chat/completions`, `/v1/models`) |

Images use OpenAI-style content parts (`{"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}`).
Decode uses the automatic 2 MTP drafts (`--spec mtp --draft-tokens N` overrides, `--spec none` disables).

## Benchmarks

### Volta TP2 kernel comparison

For wide FP8 prefill, Volta widens K/V once into the index workspace after selection. For
64-way split decode, four heads share cache loads. Three-token MTP verification uses a
specialized projection when every matrix is FP16. These paths retain the FP8 cache and
use no additional persistent GPU buffers.

The following pass packs the 128-value index keys into the score workspace after reserving
64 score rows, so the Volta SIMT indexer reuses BF16 key pairs across tokens instead of
widening each FP8 key again. Wide narrow FP16 projection lists use two-row warp tiles for
higher occupancy. The FP8 cache, 262K context, vision overlay and projection
precision are unchanged.

End-to-end comparison on one 32 GB V100 PCIe and one 32 GB V100 SXM2 on a PCIe adapter
(150/175 W), 262,144 context, vision overlay, automatic MTP, temperature 0, seed 12.
Nine uncached prompts (3,917–32,789 tokens, two types of railway prose) and three cache-hit
replays generated 192 tokens each. Rates are totals over server-reported phase times;
decode excludes each first token. The same messages and finish reasons were returned on
both builds. Draft acceptance can vary even between runs of the same build.

| Phase | Previous (tok/s) | First pass (tok/s) | Change |
| --- | ---: | ---: | ---: |
| Uncached prefill | 2,196.2 | 2,411.9 | +9.8% |
| Decode after uncached prefill | 105.2 | 113.7 | +8.1% |
| Decode on cache hits | 105.3 | 114.8 | +9.1% |

Second pass (same hardware, flags and 15-request suite):

| Phase | First pass (tok/s) | Current (tok/s) | Change |
| --- | ---: | ---: | ---: |
| Uncached prefill | 2,411.9 | 2,609.2 | +8.2% |
| Decode after uncached prefill | 113.7 | 115.1 | +1.2% |
| Decode on cache hits | 114.8 | 116.1 | +1.1% |

The current build matched all 15 message and finish-reason hashes and the same 769/1407
aggregate draft acceptance.

### Earlier context sweep (before these kernel changes)

NemoChonk-Nano-95B-A7B-Preview MXFP4, 2× Tesla V100 PCIe 32 GB, TP2 (flags above), 2 MTP drafts,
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
Image request (768×512 PNG, 587-token prompt including 252 image tokens): 1.3 s TTFT, 2.9 s
total, 95.6 tok/s decode.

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
