# GLM-5 / GLM-5.3 (`glm5`)

Single-GPU TP1 SM103 Parallax recipe for `GlmMoeDsaForCausalLM` on NVIDIA DGX
Station GB300 (SM103 HBM + Grace LPDDR5X C2C). Supports 202,752-token logical
context, 64-token pages, 4,096-token default prefill chunks, text-only serving
(no vision), `--prompt-logprobs`, `TERMINAL_PREFILL`, and both legacy L=78 MTP
and SM103-native DFlash2 block-diffusion speculation. Sampling defaults follow
the [zai-org/GLM-5 model card](https://huggingface.co/zai-org/GLM-5):
`temperature=1.0`, `top_p=0.95`, `top_k=-1`, with declared ranges
`temperature in [0.7, 1.0]` and `top_p in [0.95, 1.0]`.

## Checkpoints and memory profile

| Alias | Repository | Stored / HBM / Grace C2C | Target & draft arithmetic |
| --- | --- | ---: | --- |
| `glm-5.3-nvfp4` | `AxionML/GLM-5.3-NVFP4@db7d7d4f` | 432.9 / 238.6 / 185.1 GiB | 78 target layers (3 dense SwiGLU + 75 MoE with 256 routed NVFP4 experts, top-8 + 1 shared expert), 656 B MLA latent KV + 21 full / 57 shared 132 B FP8 DSA indexers. `embed_tokens` lives on Grace C2C MappedHost; dense projections and `lm_head` run BF16 by default (or MXFP8 with `--online-mxfp8`). Default L=78 MTP adds ~2.95 GiB HBM (`draft_bytes`); DFlash2 (`incoai/GLM-5.3-DFlash2`) adds ~4.58 GiB BF16 (~2.42 GiB MXFP8) plus 24 MiB/row FP8 continuation rings. |

- **Pinned chat-template patch:** Applies a fail-closed, SHA-256-verified
  offset patch (`hyperflare_recipes/recipes/glm5/assets/chat_template.patch.json`)
  to the checkpoint's bundled `chat_template.jinja` without redistributing
  upstream template text.

## Single-GPU TP1 Parallax residency and MegaMoE

By default, each MoE layer partitions its 256 routed NVFP4 experts with
`dynamic_mover` enabled (`8` persistent worker SMs, `32` movable slots, `1`
spare HBM swap slot, Uncapped TinyLFU eviction with `max_score_multiplier=0`):
**134 HBM slots / 122 Grace LPDDR5X C2C slots** for default legacy L=78 MTP and
target-only (`--no-mtp`) modes, and **130 HBM slots / 126 Grace LPDDR5X C2C
slots** for `--speculative-method dflash2` (shifting 4 routed experts per layer
to Grace C2C to accommodate BF16 DFlash2 weights and FP8 continuation rings on a
single 256 GiB GB300 at default `--max-concurrency 16`).

- **Decode (`M <= 64`):** Uses the fused SM103 NVFP4 MegaMoE kernel
  (`kuiper_megamoe`), combining routing, activation quantization, HBM experts,
  and a dedicated Grace C2C TMA lane (`--mega-lane-clusters`, default `4`).
  Because `glm53_route_mega_kernel` launches `48 + T` co-resident CTAs with
  cross-CTA barriers, `kuiper_megamoe` requires at least `48 + max_tokens`
  (`112` for default `M <= 64`) even compute SMs (after subtracting any
  persistent mover worker SMs). `sm100_glm53_nvfp4_mega_impl` derives
  `num_sms = gridDim.x` and `num_clusters = gridDim.x / 2` at runtime (so one
  cubin supports any even SM103 compute-SM partition `>= 48 + max_tokens`),
  while `launch_mega` launches a fixed 2-CTA-cluster grid (`gridDimX = self.sms`,
  `clusterDim.x = 2`) with static first-wave claims and `done_ctas == num_sms - 1`
  epoch close that require full grid co-residency. Both launches record their
  exact fixed-grid `min_compute_sms` floor during CUDA graph capture via
  `require_min_compute_sms` (`48 + T`, up to `112` for `M <= 64`, for routing
  and `self.sms` for MegaMoE, plus explicit `COOPERATIVE_GRID_POLICY_FIXED`
  when cooperative policy tracking is active), so exported cores require
  `>= self.sms` compute SMs and fail closed on smaller partitions rather than
  attempting runtime grid clamping. Internal wait timeouts
  fail closed by recording fault bits into the plain device `error_flag`
  bitmask (`.sys` release) and executing `trap;` (`DEFAULT_MEGA_TRAP_ON_TIMEOUT
  = True`). Passing `--no-mega-moe` falls back to per-shape
  TRT-LLM tier runners (`hbm` and `cold_direct`), whose additional metadata and
  graph state cap default `134 HBM / 122 Grace` legacy MTP on a 256 GiB GB300 at
  `--max-concurrency 15` (use `--max-concurrency 15`, `--online-mxfp8`, or a
  custom `--tier-placement-json` when disabling MegaMoE).
- **Prefill (`M > 64`):** Uses a 1-buffer selective TMA prefill stager
  (`ParallaxPrefillStager`) with a Dekker snapshot/exit protocol and direct
  mapped-host fallback when the persistent mover worker is inactive.
- **Export requirement:** Because both Grace Tier-3 expert backing (~185 GiB
  MappedHost) and `dynamic_mover` require exported `CoreStorage`, GLM-5 TP1
  Parallax preparation requires `ignition export` rather than
  `ignition debug-serve` (any configuration with `dynamic_mover` enabled or
  Tier-3 Grace experts fails fast with `UsageError` when `core_storage` is
  absent).
- **CoreStorage dynamic VA ceilings:** `CoreStorage` reserves all dynamic
  `STATE_ROWS` and `KV_PAGES` extents inside its 512 GiB upper-half device VA
  window alongside persistent HBM weights. GLM-5 caps these virtual reservations
  at **64 GiB** for continuation state rows (`_MAX_STATE_ROW_VA_BYTES`) and
  **160 GiB** for KV pages (`_MAX_KV_PAGE_VA_BYTES` — `49,765` pages /
  `3,184,960` tokens at `3,452,160 B/page` with 78 MLA + 21 full indexers, or
  `49,167` pages / `3,146,688` tokens at `3,494,144 B/page` with default L=78
  shared-index MTP). Explicit `--pages` values exceeding the 160 GiB CoreStorage
  VA window fail fast with `UsageError` during preparation.
- **MegaMoE JIT C++ header discovery:** `kuiper_megamoe` auto-discovers
  DeepGEMM and CUTLASS/CuTe C++ headers from installed packages (`deep_gemm`,
  `flashinfer`, `cutlass_library`) and standard system include directories
  (`/opt/deep_gemm/include`, `/usr/local/include/deep_gemm`,
  `/opt/cutlass/include`) when invoking `nvcc` (no custom environment-variable
  overrides).

## Speculative decoding

- **Legacy L=78 MTP (`--speculative-method mtp`, default):** Runs 2 draft tokens
  by default (max 3) using layer 78. By default, L=78 reuses the target's top-k
  DSA index positions (`54,596 B/tok`); pass `--no-mtp-index-share` to allocate
  a dedicated L=78 FP8 index cache (`54,728 B/tok`).
- **DFlash2 (`--speculative-method dflash2 --draft-checkpoint <PATH>`):** Runs
  the 6-layer SM103-native DFlash2 block-diffusion draft (up to 15 draft tokens,
  packed verification with default `--speculative-graph-budget 64` and
  depth-matched `--speculative-token-capacity 16` on TP1 Parallax; explicit
  `--speculative-graph-budget` and `--speculative-token-capacity` still
  override).

## Recipe-specific flags (`Glm5Parameters`)

- `--tier-placement-json JSON_OR_PATH`: JSON object or path configuring per-layer
  HBM / Grace C2C expert partitions (must have at least 1 Tier-1 HBM expert per
  MoE layer and `0` Tier-2 experts for TP1) and optional `dynamic_mover`
  parameters.
- `--no-mega-moe`: Disable the fused SM103 NVFP4 MegaMoE decode kernel and fall
  back to per-shape TRT-LLM tier runners (caps default `134 HBM / 122 Grace`
  legacy MTP at `--max-concurrency 15` on a 256 GiB GB300).
- `--mega-lane-clusters N`: Number of 2-CTA SM103 MegaMoE clusters dedicated to
  the Grace C2C TMA lane (`1..32`, default `4`; must satisfy
  `1 <= N < even_compute_sms // 2`).
- `--mega-steal`: Allow idle HBM MegaMoE clusters to steal remaining Grace C2C
  tiles.
- `--draft-checkpoint PATH`: Local directory containing a DFlash2 draft
  checkpoint (e.g. `incoai/GLM-5.3-DFlash2`); requires
  `--speculative-method dflash2`.
- `--no-mtp-index-share`: Allocate a dedicated L=78 FP8 DSA index cache instead
  of sharing target top-k positions.
- `--online-mxfp8`, `--no-stream-overlap`, `--native-dense-activations`.

## Verification and qualification

- **CPU contract tests:** `pytest tests/recipes/test_glm5_parallax_cpu.py`
- **SM103 CUDA parity tests:** `pytest tests/recipes/test_glm5_parallax_cuda.py`
- **Qualification:** On single-GPU TP1 NVIDIA DGX Station GB300 (`SM103`),
  Layer-2 SM103 CUDA parity (`tests/recipes/test_glm5_parallax_cuda.py`) passed
  11/11 on GB300 at `50cad25`; post-rewrite Layer-3 `ignition export` + native
  `flare run` qualification under strict `allow_pinned=False` transient scoping
  and the updated MegaMoE/mover kernels remains pending on GB300:
  - Layer-2 CUDA numerical parity (`tests/recipes/test_glm5_parallax_cuda.py`):
    11/11 passed on GB300 at `50cad25` (`64.71s`, including end-to-end
    `launch_route` + `launch_mega` / `flare::glm53_nvfp4_megamoe` exact
    ModelOpt W4A4 reference parity `rel_w4a4 = 0.000528–0.001413`, bit-exact
    mover swap `rtol=0, atol=0`, and `_parallax_*` prefill Triton kernels;
    re-run pending after the `mover_kernels.cu` host-fallback
    `fence.proxy.async.global` addition).
  - Default legacy L=78 MTP (`134 HBM / 122 Grace`, `--max-concurrency 16`),
    SM103-native DFlash2 (`130 HBM / 126 Grace`, `--max-concurrency 16`,
    `--speculative-graph-budget 64`), and `--no-mega-moe` fallback
    (`--max-concurrency 15` ceiling at default `134 HBM / 122 Grace` placement)
    remain to be qualified end-to-end on GB300 via `ignition export` + native
    `flare run` on the final post-rewrite kernels under strict
    `allow_pinned=False` transient scoping.
  - A dedicated `qualify/` checkpoint reference parity harness and live serving
    qualification for optional flag combinations (`--no-mtp-index-share`,
    `--online-mxfp8`, `--prompt-logprobs`) remain tracked in
    [docs/TODO.txt](../TODO.txt).
