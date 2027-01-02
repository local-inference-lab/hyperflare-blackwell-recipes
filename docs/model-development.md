# Recipe and component development

This guide covers `hyperflare-recipes`-specific contracts: `RecipeParameters`,
reusable components in `hyperflare_recipes/components/`, recipe frontend assets,
and qualification harnesses. Shared engine contracts live in
`NVIDIA/hyperflare-inference`:

- [Core model development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md):
  canonical Transformers semantics, weight precision, projection fusion,
  prompt-renderer invariants, and width-one speculative decode.
- [Core preparation development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/preparation-development.md):
  b12x tuning batches, persistent `CoreStorage` arenas, compiler-owned serving
  temporaries, TP compilation, runtime patches, and native core export.
- [GPU performance work](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/performance-work.md):
  measurement discipline, comparative `flare run` baselines, and cross-model
  scratch planning.
- [Direct execution](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/direct-execution.md):
  diagnostic `ignition debug-serve --direct [--eager]` fault isolation.

## Recipe declarations and `RecipeParameters`

Each recipe package under `hyperflare_recipes/recipes/` defines `RECIPE` (and
optional sibling recipes such as `MINI_RECIPE` or `QWEN4_35B_RECIPE`), a
`Recipe` from
[`ignition/declaration.py`](https://github.com/NVIDIA/hyperflare-inference/blob/main/ignition/declaration.py),
registered in [`hyperflare_recipes/recipes/__init__.py`](../hyperflare_recipes/recipes/__init__.py).
Keep `recipe.py` free of PyTorch and GPU imports so `ignition export MODEL --help`
and offline CLI planning run without loading CUDA dependencies.

Every recipe attaches a frozen `RecipeParameters` instance (`ignition.parameters`)
to `Recipe.parameters`. That instance is the single source of truth for CLI
flags, `MODEL --help`, defaults, bounds/choices, cross-field validation,
planning/memory adjustments, startup summaries, `Plan.to_dict()`,
`reproduction_args`, and `PreparationManifest` entries:

- Attach core Helios-ABI capability groups (`SpeculationParameters`,
  `VisionParameters`, `PromptLogprobsParameters`, `MixedPrefillParameters`) from
  `ignition.parameters` when supported, or leave them `None`.
- Compose reusable recipe-domain groups from
  [`hyperflare_recipes/parameters.py`](../hyperflare_recipes/parameters.py):
  - `KvCacheDtypeParameters` (`--kv-cache-dtype fp8|nvfp4|bf16`; per-recipe
    choices come from `supported_dtypes`, covering block-16 `nvfp4_4o6k`
    paged global KV caches on SM120/SM121 128-token-page recipes and native
    BF16 KV caches when a picklable `bf16_rank_costs_fn` is supplied, failing
    closed with `UsageError` when unset)
  - `NativeDenseActivationsParameters` (`--native-dense-activations`)
  - `PackedPrefillParameters` (`--packed-prefill` / `--no-packed-prefill`,
    default off, shared `W_req = 128` text-only `TERMINAL_PREFILL` catalog)
  - `StreamOverlapParameters` (`--no-stream-overlap`)
  - `ContextParallelParameters` (`--no-context-parallel`) and
    `HybridContextParallelParameters` (`--dcp-size`)
  - `ExpertScaleCompressionParameters` (`--expert-scale-compression native|csf`)
  - `OnlineMXFP8Parameters` (`--online-mxfp8`, `--online-mxfp8-scope`)
  - `DraftQuantizationParameters` (`--draft-head-quantization`,
    `--draft-body-quantization`, `--markov-head-quantization`)
  - `TieredMoeOffloadParameters` (`--enable-offload`, `--offload-only`,
    `--offload-predictor auto|learned|direct|none`,
    `--offload-predictor-weights`, `--offload-extents-dir`,
    `--offload-max-concurrency`): on SM120/SM121 packed FP4 MoE recipes,
    `--enable-offload` exports one unified core with fixed-residency and 3-tier
    offload deployments sharing 4 KiB-aligned routed-expert slabs. Unified
    exports strip resident `--max-concurrency`, `--speculative-token-capacity`,
    and `--speculative-graph-budget` for the offload deployment (clamping it to
    concurrency `4` unless `--offload-max-concurrency N|TP:N,...` sets an
    explicit concurrency, and clamping any larger explicit `--image-concurrency`
    on the offload child). Add `--offload-only` to omit the resident deployment,
    which clamps omitted concurrency/speculation defaults to leaner offload
    bounds.
- Put single-recipe options on a recipe-local `RecipeParameters` subclass via
  `param(...)`, overriding hooks (`validate`, `filter_world_sizes`,
  `adjust_weights_bytes`, `adjust_rank_costs`, `manifest_parameters`,
  `reproduction_args`) only where needed.
- Subclass `BasePreparationConfig` (`ignition.preparation.bootstrap`) and embed
  `plan.parameters` via `common_preparation_kwargs`. `PreparationManifest`
  serializes exclusively from resolved `RecipeParameters` and checkpoint
  provenance.

## Reusable model components

Keep model-specific composition, checkpoint mapping, state layouts, and graph
catalogs in `hyperflare_recipes/recipes/`, and place reusable b12x/Triton/CUDA
building blocks in `hyperflare_recipes/components/` so recipes can compose them
independently without a shared model framework:

- **Projections, MoE, and offload:** `linear.py` (`UnquantizedProjection` for
  BF16 weights with FP32 accumulation/output; `QuantizedProjection`),
  `moe.py`, `moe_sm103.py`, `sm103_nvfp4_csf_moe.py`, `megamoe*.py` (SM103
  MegaMoE using the external `local-inference-lab/DeepGEMM` fork at preparation
  time), `tiered_moe*` / `tiered_moe_offload.py`, and `sm103_expert_mover.py`.
- **Overlap, fusion, and TP collectives:**
  - `expert_overlap.py` (`ConcurrentSharedExpert`) and `projection_overlap.py`
    (`ConcurrentProjectionChain`) manage auxiliary-stream forks and joins with
    explicit pending records exposed to Inductor. `ConcurrentSharedExpert(...,
    defer_launch=True)` records routed kernels before shared kernels;
    `select_shared_expert_schedule` and `tune_shared_expert_schedules` race
    `serial`, `overlap_immediate`, and `overlap_deferred` (plus
    `split_down_pre_route` and `split_down_post_route` when `split_down=True`)
    via cold-L2 `race_compositions` once per unique `(hidden, sh_intermediate,
    routed_signature, rows, active_sms)` and materialized child-plan cohort
    when autotuning is enabled (`deepseek4`, `deepseek41`, `ergo`, `glm53`,
    `glm54`, `minimax_m3`, `nemotron_h`, `qwen38`, and `step5` wire this after
    `session.tune()`, while `--autotune-effort off` keeps conservative defaults
    with zero extra compilation). Schedules are compared with the elementwise
    median of three reference runs, because BF16 atomic adds round in a
    different order in each run. `ergo` has its own per-slice validator.
  - DeepSeek V4.1 tunes standard FFNs with stream overlap through 128 physical
    rows in decode, verify, draft, and overlap-enabled CUDA prefill. Decode,
    verify, and draft include both split-down orders through 16 rows when RoCE
    L2 prefetch is enabled. Split mHC supplies MXFP8 expert inputs when the
    selected plan accepts them. Uncompiled decoders, offloaded or hot-mapped
    experts, and experts prepared with explicit input scales keep their
    default schedules. Standard FFNs run serially above 128 rows or without
    overlap. Row-sharded DMA and RoCE prefill, pipelined FFNs, and persistent
    decode use separate execution paths outside the tuner.
  - `mhc.py` (`PreparedMHC`) supports fused post/pre hyperconnection mixing;
    `vocabulary.py` (`PreparedVocabularyProjection`) shards contiguous
    vocabulary partitions across TP ranks before designated-rank sampling.
  - On Qwen3.8 Flash, QSA index projection/selection overlaps QKV projection,
    normalization, RoPE, and KV writes on single-host PCIe paths (through 16
    rows unsharded, and for group-split sharded QSA decode capacities), while
    multi-host RoCE TP2 and TP4 runs execute group-split sharded QSA serially on
    the single captured stream.
- **Batching, speculation, and steering:** `paged_batch.py` (`PreparedBatch`,
  `RotaryBatch`), `packed_prefill.py` (shared `W_req = 128` packed
  `TERMINAL_PREFILL` catalog and schema guards), `mixed_batch.py`
  (`PreparedMixedBatch`, `PreparedMixedGeneration`, enforcing `cu[prefill_row]`
  indexing and cross-role duplicate-slot rejection), and `dspark.py`
  (`PreparedFeedbackCapture`, `PreparedContext`) support additive packed
  multi-request text-only prefill (`B >= 2`, see
  [`packed-prefill-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/packed-prefill-design.md))
  and shared `MIXED` prompt/decode batching. `steering.py` implements
  per-request subspace steering sidecars driven by
  `core_parameters.steering_scale` in `[0, 1]`. Schema v2 admits rank 1..3
  orthonormal write bases with scalar or per-direction vector `strength` and an
  optional unnormalized `read_basis` for `post_o_proj` reduced-output reads.
  GLM-5.3 also accepts `pre_o_proj` with a required input-width `read_basis`.
  For each head partition, read the BF16 projection input with the matching
  columns of `read_basis` and subtract the FP32 correction from the partial
  output before reduction. The write basis stays replicated. Row-sharded
  attention uses all read columns and only its own token scales. Neither
  layout requires a scale collective. See [GLM-5.3](models/glm53.md) for
  checkpoint dimensions and qualification limits.
  [Qwen3.8 Flash Next and Qwen4-35B-A3B](models/qwen38.md#attention-output-steering)
  bound both scalar and vector strengths to `[0, 2]` for v2 and retain the
  uncapped scalar for rank-2 v1 files.
  [Mistral 5](models/mistral.md#runtime-steering) applies schema-v2
  `post_o_proj` steering across all post-reduction dense residual writers in
  each selected fused backbone block (`0..len(blocks)-1`).
  [Muse Glimmer](models/gemma4-and-muse.md#muse_glimmer-muse-glimmer-15-30b-nvfp4)
  applies schema-v2 `post_o_proj` steering to post-MLP block residual outputs
  across selected layers (`0..51`). Declare the sidecar
  tensors as weights
  and include the file digest in target weight identity so a rebuild cannot
  reuse different directions from the same path.
  `grammar_delivery.py` (`attach_recipe_grammar_delivery`,
  `resolve_grammar_delivery`, `grammar_delivery_enabled`) sizes
  `max_packed_rows` across recipe speculative shape catalogs and attaches
  asynchronous in-graph grammar delivery onto `DeviceRequestState` across
  single-rank, single-host multi-rank TP (up to 16 local ranks), and multi-host
  TP topologies; recipes that already allocate a `ReadinessTimings` table (such
  as `qwen38` PLE/Tether PLE and `deepseek41` Engram) reserve a disjoint
  `readiness_interval` for grammar readiness on every rank. Pass `shard=shard`
  uniformly across recipe bootstraps so every tensor-parallel rank emits an
  identical `Execution.grammar_delivery` descriptor and matching per-graph
  flags for Helios's cross-rank topology validation (multi-rank cores
  require Helios at or after `NVIDIA/hyperflare-inference#1364`, commit
  `e3fd1a29`).
- **Mixed rank catalogs during TP tuning:** When ranks hold unequal local
  catalogs on identical devices with matching scratch limits,
  `RecordedPreparationSession._mixed_tuning_batches` exchanges dependency-closed
  component keys and fingerprints via `CollectivePreparation.gather_tuning_metadata`,
  sharding identical local components first and running remaining rank-private
  or collective requests afterward while non-owning ranks still join completion
  and failure relays.
- **Temporary lifetimes:** Prefer invocation-local tensors allocated in compiled
  forwards over caller-owned scratch pools. Ergo Parallax and Muse Glimmer
  retain caller-owned graph-buffer pools whose cursors must reuse storage only
  after the last consumer while keeping concurrent branches and draft context
  disjoint. Preserve model-specific retention boundaries (Qwen image validation
  before active metadata and prefill target residuals through feedback
  absorption; recurrent correction/compressor records through accepted-state
  commit; DeepSeek bounded decoder suffix disjoint from full prefill).
- **Cooperative kernels and SM-count portability:** Cores exported on a larger
  GPU SKU (for example, a 48-SM GB10) must load on smaller-SM SKUs of the same
  architecture (for example, 40-SM SM121 parts) and under Helios CUDA Green
  Context SM partitions (persistent workers and GPU KV compression). Any kernel
  launched with `CU_LAUNCH_ATTRIBUTE_COOPERATIVE` must:
  1. Derive persistent worker or producer-consumer role splits at runtime from
     `gridDim` / `tl.num_programs(0)` rather than compiling export-device CTA or
     SM counts as `tl.constexpr` constants.
  2. Cap or size the captured grid from `active_sms * blocks_per_sm` (launching
     fewer CTAs when a bounded-work kernel has fewer tasks than resident slots,
     and keeping lockstep or non-cooperative fallback prewarmed when residency
     drops below the kernel's minimum floor).
  3. Register `policy="clamp_largest_axis"` and only the kernel's true minimum
     SM floor in `min_compute_sms` via `declare_cooperative_grid_policy` or
     `record_cooperative_kernel_capture` from
     `ignition.runtime_patches.static_triton` (never pinning `min_compute_sms`
     to the export device's full SM count unless the algorithm is provably
     non-clampable).
  4. Verify CUDA parity on the **same compiled kernel specialization** across
     reduced launch grids (including smaller-SM SKU CTA counts, Green Context
     partition sizes, and the kernel's minimum CTA floor) alongside CPU contract
     tests asserting the recorded policy and `min_compute_sms`.

## Sampling and frontend assets

Follow
[sampling and frontend metadata](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md#sampling-and-frontend-metadata)
and
[prompt renderers and checkpoint boundaries](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md#prompt-renderers-and-checkpoint-boundaries)
in `NVIDIA/hyperflare-inference`: verify `Recipe.sampling_defaults` manually
against each model card (citing the source at the declaration; never infer from
`generation_config.json` or another model) and declare `SamplingDefaults.ranges`
only from author recommendations.

Recipe frontend asset conventions in this repository:

- **Insertion patches (`assets/*.patch.json`):** Bundled patch files store only
  message-mark offsets, pinned HF source location, and exact source/result
  SHA-256 digests—never upstream template text.
- **Step-5 (`hyperflare_recipes/recipes/step5/frontend.py`):** Replaces
  `generation`/`endgeneration` training-span tags before applying its patch.
- **Kimi K3 and K3.1:** Bundle segmented XTML templates as project code in
  `hyperflare_recipes/recipes/{kimi3,kimi31}/assets/chat_template.jinja`.
- **DeepSeek V4 and V4.1:** Use programmatic Rust encoders (`deepseek-recipe` in
  Helios) with no template asset.
- **Gemma 4:** Fetches Google's canonical templates via the hub cache for every
  publisher/quantization, selected by hidden size:
  `chat_template.google-e2b-e4b.patch.json` (`google/gemma-4-E4B-it@ee0ef602`)
  for 1536/2560 (E2B/E4B) and `chat_template.google.patch.json`
  (`google/gemma-4-26B-A4B-it@4d7ae498`) for 2816/3840/5376 (12B/26B-A4B/31B,
  appending an empty thought channel when thinking is disabled).
- **GLM-5.3 calibrated checkpoint (`glm-5.3-flash-nvfp4`):** Fetches the
  canonical template from `zai-org/GLM-5.3-Flash@46a050be` rather than using the
  checkpoint's bundled copy (which writes literal `None` for null-content
  tool-only messages).

To run recipe template-patch tests, populate `FLARE_TEST_TEMPLATE_DIR` using
`tests/frontend/prepare_templates.py` from `NVIDIA/hyperflare-inference` (fetches
pinned templates only, no weights):

```sh
python /path/to/flare/tests/frontend/prepare_templates.py --output /tmp/flare-test-templates
FLARE_TEST_TEMPLATE_DIR=/tmp/flare-test-templates \
  .venv/bin/python -m pytest tests/preparation/test_template_patches.py tests/recipes/test_frontend_fixtures.py -q
```

## Qualification and performance harnesses

Comparative serving benchmarks against other runtimes must use exported cores
through `flare run` (never `ignition debug-serve`). Within this repository, use:

- **`ignition bench MODEL`:** Supported on `qwen3.8-27b`, `qwen3.5-9b`,
  `qwen3.5-2b` (`--prefill` only), `qwen3.5-4b` (`--prefill` only),
  `kimi-k3.1-pro`, and `nemotron-bolt-24gb`
  (`benchmark_world_sizes` on `Recipe`); times complete speculative rounds or
  `--prefill --prefill-chunk-size N` chunks with CUDA events without export or
  HTTP ([benchmark CLI](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#gpu-graph-latency-benchmark)).
- **`qualify/gpu_replay.py` and `qualify/replay_floor.py`:** Measure complete
  multi-rank GPU graph duration (including vocabulary projection, collectives,
  and sampling) and replay floor. `--check-compiled` compares logits, completion
  records, and final request/hybrid/KV state over 256 steps against uncompiled
  graphs (requires deterministic kernels; nondeterministic reductions use
  repeatability bounds).
- **Component & subsystem benchmarks:**
  - `scripts/benchmark_csf_conversion.py --snapshot PATH [--tp-size N --tp-rank R]`
    measures CSF scale reads, GPU regrouping, native preparation, and upload.
  - `scripts/benchmark_qwen38_moe.py`, `scripts/benchmark_inkling2_mini_experts.py`,
    `scripts/benchmark_minimax_graph.py`, and `scripts/benchmark_server.py`.
- **Qualification & parity drivers:** `qualify/host_cache.py`,
  `qualify/host_cache_isolation.py`, `qualify/inkling2_mini_{reference,vision_reference,logits}.py`,
  `qualify/muse_spark_{logits,reference_layers}.py`, `tools/kimi31_draft_probe.py`,
  `tests/components/test_ple_delivery_cuda.py`, and `tests/recipes/test_qwen38_ple.py`.
