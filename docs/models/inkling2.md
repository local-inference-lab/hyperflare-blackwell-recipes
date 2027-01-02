# Inkling 2 recipes

Covers `inkling2` (`Inkling-2-Small-NVFP4`), `inkling2_mini` (`Inkling-2-Mini`
and `TML-d24-varloop-research`), and `inkling2_parallax`
(`Inkling-2-Small-NVFP4-CSF` single-GPU SM103 Parallax). All three use native
TMLv0 prompt encoding/parsing (default reasoning effort `0.9`),
`SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1)` with fixed inclusive
filter ranges (`top_p=1.0`, `top_k=-1`, `min_p=0.0`, because DSpark's target
sampling computes an unfiltered full softmax), 1,048,576-token context, vision
support, and bundled DSpark drafting (7 drafts default).

## `inkling2` (`inkling-2-small-nvfp4`)

- **Checkpoint and topology:** Local `/data/models/Inkling-2-Small-NVFP4`
  (320.7 GiB stored / device, bundled `mtp.safetensors`, 128-token pages) on
  4× SM120 single-host or 4× SM121 multi-host RoCE (one rank/host; cross-host
  RoCEnante reductions round partial sums to BF16 vs FP32 on single-host).
  Target NVFP4 experts use A4 prefill and A16 decode/verification, routing
  prefill capacities up to 2,048 tokens through W4A16 on SM121; layers stored
  with `float8_e4m3fn` MXFP8 routed experts (in `MXFP8` or `MIXED_PRECISION`
  checkpoints) load automatically via W8A8-MX for prefill, decode, and
  verification while keeping NVFP4 layers unchanged. DSpark uses
  MXFP8 FFNs, BF16 attention projections, FP8 E4M3 draft KV caches, and BF16
  recurrent state. Vision uses padded 20-pixel
  patches with 2×2 merge (4 images/request, 4 concurrent image slots).
- **Optional flags (`Inkling2Parameters`):** `--kv-cache-dtype fp8|nvfp4`
  (default `fp8`; `nvfp4` stores the 8 global target layers in SM120/SM121
  block-16 `nvfp4_4o6k` four-plane pages, shrinking global target KV page bytes
  by 43.75% while keeping local sliding-window rings and DSpark draft KV layers
  in FP8 E4M3), `--packed-prefill` (text-only
  packed `TERMINAL_PREFILL` shapes, disabling vision and row-sharding on packed
  shapes), `--expert-scale-compression csf`
  (saves ~3.58 GiB/rank estimated at TP4 with two shared scale scratch buffers),
  `--online-mxfp8` (`--online-mxfp8-scope
  all|with-vocabulary-head|q8|q8-head|q8-all`: `all` stores the fused attention
  projections and the attention output as MXFP8, `with-vocabulary-head` also
  stores the target vocabulary head as MXFP8, and `q8`, `q8-head`, `q8-all`
  store those same groups as Q8_0; the router keeps checkpoint precision and
  the default scope stays `all`; on SM121, under the MXFP8 attention scopes
  (`all`, `with-vocabulary-head`), prefill attention projections in prepared
  prefill graphs with capacity `tokens >= 2,048` and `out_features >= 1,536`
  use native MXFP8 W8A8, while the Q8_0 attention scopes (`q8`, `q8-all`),
  narrow projections, shorter prefill graphs, decode, verification, and SM120
  stay on A16),
  `--draft-head-quantization nvfp4|mxfp8`,
  `--draft-body-quantization mxfp8`, `--markov-head-quantization nvfp4|mxfp8|fp8`,
  and `--row-shard-prefill` (multi-host TP4 RoCE prefill chunks `>= 2,048`
  tokens). These optional flags have unit and SM120 CUDA parity checks; full
  exported-core throughput/accuracy qualification is tracked in
  [docs/TODO.txt](../TODO.txt).
- **DGX Spark disk and memory notes:** Rank 0 stores the full ~327 GiB core;
  each peer needs ~81 GiB for prepared payloads plus ~81 GiB for its received
  serving rank slice (drop page cache before export/serving so file cache does
  not exhaust unified DRAM). At concurrency 32 / 8,192-token chunks on 4× GB10
  (`121 GiB`/host), native loading takes ~90.2 GiB/rank: `--memory-limit=-0G`
  yields 16.5 GiB KV cache (106 snapshots), while the default 4 GiB reserve
  yields 12.4 GiB KV cache (78 snapshots).
- **Qualification:** Qualified at default reasoning effort on 4× RTX PRO 6000
  Blackwell SM120 (concurrency 8, chunk 4096, 1M-token context check; measured
  without the SM120 relative-attention operator path) and on 4× GB10 SM121
  switched RoCE (concurrency 32, chunk 8192). SM120 export and serving
  qualification with the shared SM120 relative-attention path, effort-zero
  output, long-context/large-vision numerics, single-host SM120 at concurrency
  32, `--roce-ring`/`--roce-chain`, BF16-vs-FP32 cross-host reduction parity,
  FP8 E4M3 draft KV qualification on Small TP4/SM121, and full 48-layer TP4
  exported-core serving of mixed NVFP4/MXFP8 checkpoints remain open in
  [docs/TODO.txt](../TODO.txt).

## `inkling2_mini` (`inkling-2-mini`, `tml-d24-varloop-research`)

- **Checkpoints (TP1 SM120/SM121, 128-token pages, default concurrency 8 /
  chunk 8192 / 64 packed target rows):**
  - `inkling-2-mini`: `thinkingmachines/Inkling-2-Mini@ed40e7da` (18.2 GiB
    stored / 18.9 GiB device).
  - `tml-d24-varloop-research`: `thinkingmachines/TML-d24-varloop-research@657b53ba`
    (same looped geometry/vision/DSpark with `loop_config.is_varloop: true`).
- **Architecture:** 24 stored layers where layers 6–17 execute 3 times (48
  layer visits, each with separate KV and short-conv histories preserved across
  prefix restore), reading per-layer NVFP4/MXFP8 formats from
  `hf_quant_config.json`. Layers 0–19 use NVFP4 with four-or-six activation
  quantization; layers 20–23 use MXFP8 with upward-rounded UE8M0 block scales.
  SM120/SM121 routed experts run via `b12x.moe.situ_moe` (retaining prepared
  Triton expert kernels as fallback when `b12x.moe.situ_moe` is unavailable or
  invoked without a preparation session on uncompressed weights). Optional
  `--expert-scale-compression csf` losslessly compresses NVFP4 expert scales on
  layers 0–19 into 16-row CSF slabs decoded inline by `b12x.moe.situ_moe` while
  leaving MXFP8 layers 20–23 uncompressed (`scale_compressed_device_bytes["csf"]
  = 19,068,838,224` bytes, `609,373,872` bytes below `device_bytes`, estimated
  from layer 0 across 20 NVFP4 layers for both `inkling-2-mini` and
  `tml-d24-varloop-research`; `b12x.moe.situ_moe` passes SM120 checkpoint
  accuracy, CUDA graph replay, and AOT `ForwardCache` restore checks, while
  exported-core `flare run` qualification and resident-byte reconciliation are
  tracked in [docs/TODO.txt](../TODO.txt)). Cross-pass routing/message-gating,
  sliding-window KV rings, and attention-residual mixture normalization run as
  fused Triton kernels. DSpark (3 BF16 layers, FP8 E4M3 draft KV caches, and
  BF16 recurrent context) taps unfolded visits 5/23/41 and
  final norm (`--speculative-method dflash2` also supported).
- **Optional flags:** `--kv-cache-dtype fp8|nvfp4` (global target visits only;
  local rings and DSpark draft KV layers stay FP8 E4M3), `--packed-prefill`
  (text-only packed `TERMINAL_PREFILL`
  shapes), `--draft-head-quantization`, `--draft-body-quantization`,
  `--markov-head-quantization`, `--online-mxfp8` (`--online-mxfp8-scope
  all|with-vocabulary-head|q8|q8-head|q8-all`), `--expert-scale-compression`.
  The MXFP8 scopes (`all`, `with-vocabulary-head`) convert the fused attention
  projections, the attention output, and (under `dflash2`) the DFlash2 body to
  MXFP8 without touching DSpark; `with-vocabulary-head` also converts the target
  vocabulary head to MXFP8. On SM121, the MXFP8 attention scopes (`all`,
  `with-vocabulary-head`) route attention projections in prepared prefill graphs
  with capacity `tokens >= 2,048` and `out_features >= 1,536` to native MXFP8
  W8A8, while the Q8_0 attention scopes (`q8`, `q8-all`), narrow projections,
  shorter prefill graphs, decode, verification, and SM120 stay on A16. The Q8_0
  scopes (`q8`, `q8-head`, `q8-all`) convert the selected target groups with
  Q8_0 weight-only storage and leave the router, embedding, and drafter body
  (both DSpark and DFlash2) in checkpoint precision unless
  `--draft-body-quantization mxfp8` is set. Without
  `--draft-head-quantization`, DSpark and DFlash2 reuse the target
  `weights.head` for proposals (so `with-vocabulary-head` uses MXFP8 and
  `q8-head`/`q8-all` use Q8_0), while DSpark's Markov head folds from the BF16
  checkpoint head unless `--markov-head-quantization` is set. Matched throughput
  qualification for `--online-mxfp8`, `--draft-body-quantization mxfp8`, and
  `--markov-head-quantization fp8` is tracked in [docs/TODO.txt](../TODO.txt).
- **Q8_0 accuracy (prior-branch eval):** Q8_0 is an explicit opt-in, not a
  default. On a pre-port `inkling-2-mini` TP1/SM120 export evaluated against the
  checkpoint's BF16 reference over an external 64-passage (6,389-position)
  corpus (not re-scored on this head), `q8` measured KL 0.017530 (95 % CI
  0.016595-0.018483), top-1 agreement 94.835 % (95 % CI 94.271-95.367 %), and
  NLL +0.001764 (perplexity +0.177 %); `q8-all` measured KL 0.027363 (95 % CI
  0.025475-0.029407) and top-1 agreement 93.030 %. `q8-head` accuracy has not
  been measured separately (tracked in [docs/TODO.txt](../TODO.txt)). The
  divergence is tail-dominated (median KL 0.003800 for `q8`; prose 0.031128,
  Dutch 0.026031, code 0.004451), so Q8_0 remains an explicit opt-in rather than
  a default.
- **Qualification and harnesses:** `inkling-2-mini` passed end-to-end
  exported-core qualification on GB10 (SM121) without the SM121 split-K router
  and vectorized residual-mix paths; `tml-d24-varloop-research` is untested on
  GB10. On RTX PRO 6000 Blackwell Max-Q Workstation Edition (SM120), the 4D-TMA
  relative-attention, single-launch two-source vectorized residual-mix
  (`PreparedVecResidualMix`, admitting `sources == 2`, `1 <= tokens <= 32`, and
  `0 < hidden <= 2304` divisible by 256), and split-K router
  (`PreparedInkling2SplitKRouter`, admitting `1 <= tokens <= 8`,
  `16 <= experts <= 1024` divisible by 16, and `hidden >= 128` divisible by 64)
  paths activate when the installed `flashinfer` exports those `b12x` symbols
  (available on `local-inference-lab/flashinfer` `main` and validated from
  revision `1a4ac8ba` onward). These SM120 paths pass unit parity checks in
  `tests/recipes/test_inkling2_sm120_cuda.py` and are not yet qualified end to
  end through `ignition export` and `flare run` with
  `tests/server/test_inkling2_mini.py`. On GB10 (SM121),
  `PreparedInkling2SplitKRouter` (`experts <= 256`, `hidden <= 4608`,
  `experts * hidden <= 589_824`) and `PreparedVecResidualMix` (`sources == 2`,
  `1 <= tokens <= 16`, `0 < hidden <= 2304` divisible by 256) also activate when
  `flashinfer` exports those `b12x` symbols; these SM121 paths pass CUDA parity,
  CUDAGraph, and 40-SM portability checks in
  `tests/components/test_inkling2_router_vec_residual_sm121_cuda.py` and are not
  yet qualified end to end through `ignition export` and `flare run` (tracked in
  [docs/TODO.txt](../TODO.txt)). Without those SM120 operator paths (on
  FlashInfer `994df9c4` and `NVIDIA/hyperflare-inference` revision `b9cac839`),
  both `inkling-2-mini` and `tml-d24-varloop-research` passed the checkpoint
  CUDA unit suites and exported-core plain, fixed-draft, and adaptive serving
  tests. Generate vLLM reference fixtures with `qualify/inkling2_mini_reference.py` and
  `qualify/inkling2_mini_vision_reference.py`, compare logits with
  `qualify/inkling2_mini_logits.py`, benchmark expert kernels with
  `scripts/benchmark_inkling2_mini_experts.py --snapshot PATH`, and run suites:

```sh
FLARE_RUN_CUDA_TESTS=1 FLARE_INKLING2_MINI_SNAPSHOT=/path/to/Inkling-2-Mini \
  FLARE_INKLING2_MINI_REFERENCE=/tmp/mini-experts-reference.safetensors \
  .venv/bin/python -m pytest tests/recipes/test_inkling2_mini.py tests/recipes/test_inkling2_kernels_cuda.py -q
FLARE_INKLING2_MINI_TEST_URL=http://127.0.0.1:8000 FLARE_INKLING2_MINI_TEST_DRAFTS=7 \
  .venv/bin/python -m pytest tests/server/test_inkling2_mini.py -q
```

- **Single-stream draft depth:** The recipe captures 7 drafts by default and a
  core serves only the draft depths it captured: the default export captures
  combined rounds on width 8 and rejects `--mtp-draft-tokens 2` with "no
  captured speculative width fits the requested draft depth and fixed width"
  before GPU allocation, while `--mtp-verification-token-budget` selects among
  the captured row budgets instead of adding a shallower width. A depth-2 core
  needs its own export; `--speculative-token-capacity 3` fixes the captured
  round catalog when the core is prepared (a serve-time value cannot add rows
  the core did not capture) and acts as a concurrency-1 trim: at concurrency 1
  it captures the same width-3 rounds as the recipe capacity, while at
  concurrency 8 it keeps combined rounds for batches 1-2 only, where the recipe
  capacity (64 for Mini, 128 for Small) keeps batches 1, 2, 4, 6, and 8. On one
  RTX PRO 4500 Blackwell (SM120, 32 GB) at concurrency 1, 300-token prose
  completions at `temperature=0.6`, a matched A-B-A of the default export, the
  depth-2 export, and the default export again measured 123.670, 113.890, and
  123.580 tok/s (15.61, 15.02, and 15.62 GPU ms/round; 1.942, 1.701, and 1.942
  emitted tokens per round). The depth-2 round is 3.8% shorter but emits 12.4%
  fewer tokens per round, so that export produces 7.9% fewer tokens per second
  at concurrency 1: a shallower draft shortens a round, it does not raise
  single-stream throughput. `inkling2` accepts the same flags; Small depth-2
  speed and both recipes at concurrency 8 are unmeasured (tracked in
  [docs/TODO.txt](../TODO.txt)). Export and serve the depth-2 core with:

```sh
.venv/bin/ignition export inkling-2-mini --gpus 0 --max-concurrency 1 \
  --mtp-draft-tokens 2 --speculative-token-capacity 3
flare run CORE --max-concurrency 1 --mtp-draft-tokens 2
```

## `inkling2_parallax` (`inkling-2-small-parallax`)

Single-GPU GB300 SM103 + Grace Parallax recipe (`world_size=1`, local
`/data/checkpoints/Inkling-2-Small-NVFP4-CSF`, 488.9 GiB stored / 213.5 GiB
device, 64-token pages, concurrency 32, 8,192-token prefill chunks,
`autotune_effort="off"`, `compiled_forwards=False`, 7 drafts with 256-row packed
target cap and 32-graph budget, defaulting to `--draft-head-quantization mxfp8`
and `--markov-head-quantization nvfp4`). Stages routed experts dynamically
between Grace host memory and GPU HBM (`hbm_active_slots=232`, `spare_slots=2`,
selective prefill staging).
