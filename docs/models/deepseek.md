# DeepSeek V4 and V4.1 recipes

Both recipes use native programmatic Rust prompt encoders (`deepseek-recipe` in
Helios, tokenizer asset only, atomic `<｜deepseek_image｜>` token ID `129264`),
defaulting to thinking enabled with `high` effort (`low`, `high`, `xhigh`,
`max`; rejecting `drop_thinking`, assistant continuation, and
`add_generation_prompt=false`). DeepSeek V4.1 also accepts integer scores
`1..=100` in `reasoning_effort` (prompt hint, not a token budget).

## `deepseek41` (`deepseek-v4.1-flash`, `deepseek-v4.1-flash-1214`)

- **Checkpoints and topology:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` and
  `deepseek-ai/DeepSeek-V4.1-Flash-1214` (475.2 GiB stored / 285.5 GiB device,
  1,048,576-token context, 128-token logical pages,
  `SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1)`). Supports TP3, TP4,
  TP6 (plus TP1 and TP2 with `--enable-offload`, and explicit SM103 TP1). When a
  snapshot-local TrellisMX sidecar (`trellismx_tp{W}/` or canonical
  `trellismx_tp2/` resharded on the fly for `W` in `{1, 2, 3, 4, 6}`) is present,
  resident TP2 is also supported without `--enable-offload`, and unified multi-TP
  exports share canonical TrellisMX atoms across resident and offloaded topologies.
  Uniform-per-layer EXL3 `mul1` checkpoints (`quant_method == "exl3"`,
  `codebook == "mul1"`, sentinel `0x83DCD12D`, routed expert bitrates `1.5`,
  `2`, `2.5`, `3`, `3.5`, `4`, `5`, and `6`) are implemented on SM120 and
  SM121 for resident TP1, TP2, TP3, and TP6 (TP4 is excluded because
  128-channel EXL3 Hadamard blocks require `2304 % (TP * 128) == 0`). EXL3
  checkpoints take precedence over co-located TrellisMX sidecars, clear the
  implicit `csf` expert scale-compression default, and reject SM103,
  `--enable-offload` / `--offload-extents-dir`, and TrellisMX sidecars
  fail-closed. Unquantized floating-point dense projections without `.scale`
  (such as FP16 `layers.{1,14}.engram.wkv.weight`) are quantized to MXFP8 at
  load time; full export requires the external FP8 Engram tables
  (`layers.{1,14}.engram.embed.weight` and `.scale`, e.g. `model-00047` and
  `model-00048` from the matching base checkpoint) to be present and indexed
  in the checkpoint snapshot. Present EXL3 qualification covers
  integer-bitrate two-host TP2 exported-core serving on SM121 (NVIDIA GB10).
  Half-bit SM121 verification covers synthetic dense and routed-expert parity
  at `1.5`, `2.5`, and `3.5` bpw, plus
  `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` routed-expert parity at
  Layers 0 (`3` bpw) and 18 (`2.5` bpw) and FP16-to-MXFP8 Engram projection
  loading at Layer 1. Half-bit exported-core serving (single-host or two-host)
  and discrete SM120 EXL3 execution remain unqualified.
  TP3 splits 2,304-wide experts cleanly into 768-wide shards, pads 8 attention
  output groups to 9 (zero query/output weights on rank 2's extra group), and
  shards vocabulary into 43,136-row slices (excluding 128 padded logits before
  sampling). On SM120/SM121, multi-TP resident MXFP4 exports (`lcm_shards > 1`,
  for example `--tp 4,6`, `--tp 3,6`, or `--tp 3,4`) automatically share
  2-tensor canonical logical FP4 routed-expert atoms across deployments while
  preserving per-TP CSF block scales and repacking weights in place at startup
  via `w4a8_resident_repack` (pre-encoded `mxfp4_csf` checkpoints using
  `w13_layout="w31"` fall back cleanly to unshared resident weights; remaining
  multi-GPU topologies and `--enable-offload` coexistence smoke are tracked in
  `docs/TODO.txt`).
- **Engram tables:** Stored once in the core in checkpoint row order — 188.8 GiB
  with the default `--engram-quantization fp8` (`FP8_E4M3_E8M0`, 264 B/row) or
  103.0 GiB with opt-in `--engram-quantization nvfp4` (`NVFP4_E4M3_GLOBAL`,
  144 B/row: 128 B packed E2M1 nibbles + 16 B block-16 FP8 E4M3 scales with
  `global_scale = 1/32` selected by 7-point MSE optimization during preparation).
  Each host holds the full table; local ranks share reader/cache; TP4 assigns
  2 bigram, 2 trigram, and 2 four-gram heads round-robin per rank; TP3 divides
  24 heads evenly. Disk delivery defaults on; `--embedding-table-resident-scales`
  defaults on discrete GPUs and off on unified memory (additive to row cache);
  `--embedding-table-storage ram` loads full tables into host RAM. Engram
  n-grams do not cross image boundaries.
- **Precision, scales, and MLA:** Target vocabulary head stays BF16 weights with
  FP32 logits. `--expert-scale-compression` defaults to `csf` (shared expansion
  scratch, ~3% conservative weight reduction estimate; pass `native` to keep
  uncompressed scales). `--mla-compute-mode` defaults to `bf16` (`auto` lets
  b12x select arithmetic while preserving packed KV).
- **Speculation (`dspark` / `dfly2`):** Defaults to DSpark (7 drafts, 128-row
  packed target cap, 64-graph budget; `--speculative-method dfly2` selects
  DFLY2, max 5 drafts, required for `--draft-body-quantization`). Independent
  draft head overrides: `--draft-head-quantization nvfp4|mxfp8` (keeps a
  separate BF16 target head by default and adds a draft copy outside the
  initial weight estimate) and
  `--markov-head-quantization nvfp4|fp8` (row-scaled E4M3 with FP32 scales).
  Re-export fresh weights when first changing head quantization.
- **Recipe-specific options (`DeepSeek41Parameters`):**
  - `--pack-vocabulary-head` shares the NVFP4 DSpark codes and scales with the
    BF16 target on SM120 and SM121. It requires `--tp 1`, `--enable-offload`,
    `--offload-only` and `--draft-head-quantization nvfp4`. Re-export weights
    when changing layouts. Each vocabulary row stores 5,120 byte deltas, 160
    group offsets and space for 240 verbatim BF16 words. If a row needs more
    than 240 exceptions or a group of 32 needs more than 16, preparation keeps
    the full BF16 head. Otherwise it checks every reconstructed word against
    the checkpoint before capture. The memory report records the selected
    layout in `vocabulary_head_storage`. Decode, resume and prompt scoring
    reconstruct weights in registers. FP32 accumulation over 128-column
    tiles can round logits differently from the dense projection. GPU replay
    and serving qualification are tracked in [docs/TODO.txt](../TODO.txt).
  - `--engram-quantization {fp8,nvfp4}`: selects the Engram embedding table
    encoding prepared into the core (default `fp8`, 188.8 GiB). Passing `nvfp4`
    re-quantizes Engram tables during preparation to `NVFP4_E4M3_GLOBAL`
    (103.0 GiB, -45.4% / -85.8 GiB) using Helios's existing `NVFP4_E4M3_GLOBAL`
    table contract; requires an `ignition` build with `EngramInputs.allocate`
    `packed_fp4`/`scale_bytes` support and rejects the SM103 reference path.
    Unit, Triton kernel, `CUDAGraph`, and stock `flare_heliopause.EmbeddingTables`
    round-trip checks are verified on SM121; full-checkpoint `ignition export`
    and live `flare run` qualification on SM121 and SM120 remains open in
    [docs/TODO.txt](../TODO.txt).
  - `--packed-prefill`: prepares up to four text-only `TerminalPrefill` shapes
    by default (up to five on SM121 resident RoCE, adding `(8, 128, 256)`)
    with `W_req <= 128`, `P <= 2,048`, executing all 40 layers without bounded
    decoder-suffix truncation; see
    [`packed-prefill-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/packed-prefill-design.md).
  - `--vocabulary-parallel-sampling`: keeps proposal/verification probabilities
    on vocabulary-owning ranks (admits TP2, TP4, and TP6, plus TP3 on
    cross-host RoCE ranks, SM121, or when PCIe `DcpAllToAll` supports TP3; also admits
    TP1 with `--enable-offload` for non-DFly2 unified exports, where TP1
    executes single-GPU full-vocabulary sampling while retaining the
    vocabulary-parallel `markov_head` LCM partition layout). Requires positive
    draft depth and BF16 or FP8 Markov weights (rejects NVFP4 Markov). Supports
    distributed inclusive top-k, top-p, and min-p target filtering when declared
    by the recipe sampling policy, while fixed-unfiltered policies omit the
    radix passes. Changes Markov partition layout (needs fresh
    weight export). Qualified at TP4 concurrency 1; TP2 and higher concurrency
    remain open in [docs/TODO.txt](../TODO.txt).
  - `--row-shard-prefill` / `--row-shard-attention`: row-sharded prefill (and
    sequence-parallel attention when both are set; `--row-shard-attention`
    requires `--row-shard-prefill`). Admits TP2 and TP4 on SM120/SM121, plus TP3
    on cross-host RoCE ranks, SM121, or when PCIe `DcpAllToAll` TP3 support is available.
    Rejected on standalone `--enable-offload` runs; permitted on unified
    `--enable-offload` exports where offloaded entries strip `--row-shard-prefill`
    and `--row-shard-attention` while resident entries retain them. On non-EXL3
    TP2 and TP4 exports when `zero_rep_attention=False`, decode `wq_b` and
    `wo_a` alias slices of the replicated encoder attention tensors directly
    with zero gather latency and intact fused `q_b` dense RoPE, reducing
    standalone fixed device weights by 742.50 MiB/GPU at TP2 and 371.25 MiB/GPU
    at TP4 (the conservative `33/32` allocation without retained `scale_rows`,
    matching measured `CoreStorage` to 0 B; `34/32` = 765.00 / 382.50 MiB/GPU
    when `scale_rows` is retained). Direct-view aliasing automatically defers
    when `zero_rep_attention=True` (such as TP3 all-resident or opt-in tight-VRAM
    on-demand PCIe gather modes, which trade ~58–75 ms of 20-layer gather
    latency and unfused `q_b` rotary for ~2.13–2.14 GiB/GPU of additional VRAM
    savings), so both paths coexist without conflict. Cached TP2/TP4
    `--row-shard-attention` cores storing separate decode and replicated
    `wq_b`/`wo_a` copies require a one-time fresh export without
    `--reuse-weights` (see [docs/model-preparation.md](../model-preparation.md)).
    In unified multi-TP LCM
    exports (`lcm_shards > 1`) with `--row-shard-attention`, marking shared
    replicated `wq_b`/`wo_a` parents `Opaque` increases PayloadId-deduplicated
    on-disk core size relative to single-copy `Replicated` storage by +1.45 GiB
    (`--tp 2,3`), +2.18 GiB (`--tp 2,4`), or +4.35 GiB (`--tp 3,4`) without
    retained `scale_rows` while keeping per-rank runtime VRAM reduced. Qualified
    for text serving at TP4 on single-host SM120 PCIe (including direct-view
    aliasing); SM103, SM121, TP2, TP3, TP6, RoCE, vision, and scored prefill
    remain open in [docs/TODO.txt](../TODO.txt).
  - `--shard-embed-tokens` (target-weight scope): partitions the GPU token
    embedding table by vocabulary row on SM120 and SM121. The target and
    drafter reduce lookup results across ranks. Device shards take precedence
    over automatic host placement of the token table, without changing vision,
    Markov or Engram placement. Unified exports pad the vocabulary to a common
    multiple of the TP widths. Changing this layout requires a fresh weight
    export. SM103 rejects the option.
  - `--zero-rep-attention` (deployment scope): requires `--row-shard-attention`,
    stream overlap, and at least one eligible single-host PCIe DMA row-sharded
    prefill capacity. Eligible DMA prefill layers gather MXFP8 projections and
    FP32 sinks from decode shards once for both halves. Without this flag,
    automatic TP3 projection gathering retains the replicated sinks. Unified
    exports strip the flag from offloaded entries. Both flags default to off;
    multi-GPU qualification is tracked in [docs/TODO.txt](../TODO.txt).
  - `--enable-offload`: unified fixed-residency + 3-tier MoE offload export on
    SM120/SM121 (enables TP1 and TP2 on standard checkpoints, and rate-grouped
    TrellisMX P8 offload / canonical multi-TP LCM sharing when a snapshot-local
    TrellisMX sidecar is present).
  - `--trellismx-duo-layout local512`: share a weight layout across TrellisMX
    deployments by projecting Engram locally in chunks of up to 512 rows.
    Requires a TrellisMX checkpoint and discrete SM120 GPUs on one host. TP1
    requires offload; TP2 permits resident or offloaded experts. Unified exports
    require LCM=2. Omit `--row-shard-prefill`, `--row-shard-attention`, and
    `--speculative-method dfly2`. Choose a prefill chunk size of at most 512
    tokens or a multiple of 512. Export and native serving qualification on
    96 GiB SM120 GPUs (TP2 resident with and without DCP=2, and TP1 and TP2
    offload) is tracked in [docs/TODO.txt](../TODO.txt).
  - `--resident-max-concurrency N`: decouple resident deployment max concurrency
    from offloaded deployment concurrency during unified multi-TP exports by
    preserving parent `--max-concurrency` and explicit speculative budgets on
    the offload deployment while overriding and scaling them on the resident
    deployment (for example `--max-concurrency 16 --resident-max-concurrency 32`
    on unified TrellisMX 3.00 bpw TP1/2/3 exports; cannot accompany
    `--offload-max-concurrency`).
  - `--steering-sidecar PATH`: removes a rank-1 direction or schema-v2 subspace
    (`basis`, optional oblique `read_basis`, and per-direction `strength`)
    scaled per request by `core_parameters.steering_scale` in `[0, 1]`. SM120
    and SM121 deployments steer attention and shared-expert outputs
    (`steer_shared_expert`); SM103 reference deployments steer attention and
    combined routed-and-shared FFN outputs (`steer_ffn`) and fuse eligible
    schema-v2 decode sites into the SM103 PDL shifted-mHC seam.
  - `--engram-presharded PATH`: JSON manifest (`{"layers": {"1": [...], "14": [...]}}`)
    mapping each Engram layer and canonical LCM bucket to pre-sharded
    `{"weights": {"path", "offset", "nbytes"}, "scales": {"path", "offset", "nbytes"}}`
    blob spans (for example, already-exported Engram blobs in Flare's blob
    cache), allowing re-export without retaining the 188.8 GiB unsharded base
    Engram shards. Rank 0 validates every bucket for core assembly; multi-host
    non-zero ranks validate only their own rank's local blobs. Unsupported on
    EXL3 checkpoints and reference SM103 preparation.
  - `--dcp` / `--dcp-degree N`: opt-in grouped-superpage decode context
    parallelism (`D in {2, 3, 4}`, `1` to disable; `page_tokens = 128 * D` with
    `GROUP_TOKENS = 16` chunk interleaving and `tokens_per_record = ratio * D`).
    Uses opt-in `--dcp` / `--dcp-degree` (default off) rather than shared
    default-on `--no-context-parallel` / `--dcp-size` to leave non-DCP
    DeepSeek V4.1 preparation unchanged. Under DCP (`D > 1`), paged latent and
    index `HistoryRegion` planes are marked `replicated=False` (per-rank
    sharded), while non-DCP (`D = 1`) preserves `replicated=True`. Admits
    single-host PCIe SM120 TP2/TP3/TP4 Target + DSpark only (`--dcp-degree` must
    divide TP world size, e.g. `2` or `4` on TP4; rejects DFly2, SM103, SM121,
    and cross-host RoCE). Context must be aligned to `128 * D` (e.g. `1,048,320` for
    `D=3`), and `staged_row_shard_max_tokens` is set to `0` under DCP.
    Exported-core qualification across supported single-host PCIe SM120
    topologies (TP2/TP3/TP4 DCP2/3/4, EXL3/TrellisMX DCP) is tracked in
    [docs/TODO.txt](../TODO.txt).
- **SM120 TP3 / TP4 and TrellisMX status (implemented, pending locked-environment qualification):**
  On single-host SM120 PCIe, `DeepSeek41TP3Policy` implements typed, frozen
  placement/schedule/fusion policies derived from hardware topology and explicit
  CLI flags:
  - *SM120 TP3 all-resident (implemented; locked-environment qualification open in [docs/TODO.txt](../TODO.txt)):*
    reclaims VRAM via zero-replication attention weight gather, host-mapped
    embeddings (`HostRowGather`), host-staged vision/Markov/Engram staging, and
    per-layer staged compilation so all 384 routed experts fit resident without
    offload.
  - *SM120 TP4 high-concurrency (text serving qualified at TP4; higher concurrency, compact oneshot collective sizing, and packed-prefill / vocabulary-parallel combinations tracked in [docs/TODO.txt](../TODO.txt)):*
    supports up to C=64 with packed prefill and vocabulary-parallel sampling,
    uses compact SM oneshot `AllReduce` peer buffers (`compact_oneshot=True`
    while keeping `rs_only_dma=False` for 4-rank ring reduce-scatter safety),
    per-half resident Engram projection (`engram.projection_half`), and
    in-place prefill Engram residual mixing.
  - *SM120 persistent post-attention decode (`DecodeFusionPolicy.persistent_decode`):*
    fuses WO projection, lagged mHC residual updates, router, shared expert,
    routed experts (single-launch W4A8 MXFP4 dense or inline CSF, single-launch
    BVT33 `hyb_n32k64` for standalone `quant_method == "bvt"` / `bvt_pair_e4m3_v1`
    checkpoints, or 3-stage PDL TrellisMX P8 including `bvt32_h128` fallback),
    PCIe Lamport tile AllReduce, and next-layer pre-attention
    normalization/MXFP8 handoff through `b12x.decode` (`persistent_decode_max_tokens=128`,
    `persistent_decode_wire_mode="bf16"`). Enabled by default on SM120 PCIe
    resident TP3/TP4 MXFP4 and SM120 resident TrellisMX / standalone BVT
    (`TP=1..4`) profiles, and disabled on SM103, SM121, RoCE, and tiered offload
    profiles. Standalone BVT checkpoints auto-detect from `config.json` +
    `bvt_manifest.json`, pin TP world size to `tp_degree`, and currently reject
    SM103, `--enable-offload`, and `--offload-extents-dir` fail-closed.
  - *Unified TrellisMX (implemented; locked-environment qualification open in [docs/TODO.txt](../TODO.txt)):*
    2.35 bpw (`--tp 1,2`) and 3.00 bpw (`--tp 1,2,3`) exports share canonical
    atoms across offloaded and resident deployments, apply the same host-staging
    placement (`embed_host`, `vision_host`, `vision_arena_host`,
    `markov_embed_host`, `engram_staging_host`, `admission_histogram_host`)
    across TP1/TP2/TP3 resident and offload profiles, thin redundant prefill and
    terminal-prefill graph capacities, omit unused `wo_a.values_tiled`
    copies (`tiled=False`) on TP2 resident CuTe-megakernel layers, use compact
    SM oneshot peer buffers (`compact_oneshot=True`) with reduce-scatter-only
    DMA (`rs_only_dma=True`, `non_ar_packed_prefill_max_tokens=1024`) on TP2
    and TP3 resident profiles, and apply per-half resident Engram projection
    (`engram.projection_half`) and in-place prefill Engram residual mixing.
- **SM103 GB300 reference preparation:** `SM103Config` (built programmatically
  by `plan_deepseek41_sm103_config` with per-layer `min_slots_by_layer` floors
  or loaded from JSON) supports lossless inline 1-bit CSF scale packing across
  `legacy_csf`, `csf_32x2_v1`, and native UE8M0 checkpoints (`inline_csf=True`),
  contiguous 8 KiB (`128x128`) TMA weight tiling (`tiled_weights=True`), and
  zero-trimmed host-backed dynamic HBM expert cache slabs
  (`zero_trim_hbm_cache=True`) that warm-fill from `host_tier` at boot while
  retaining persistent HBM `csf_scales`.
- **Integrated GPU preparation memory (`SM121` / unified memory):** On
  integrated CUDA GPUs, `deepseek41` releases clean file-backed OS page cache
  (`ignition.preparation.host_memory.release_page_cache`) for base and DFly2
  checkpoint shards after weight loading and for each layer's TrellisMX
  sidecar file(s) after reading them so cached shard pages do not count against
  unified free memory during tuning, compilation, and capture. Tight integrated
  preparation budgets (`0` bytes tuning-growth reserve and `256 MiB`
  compile-worker device budget) apply on integrated GPUs for EXL3 checkpoints,
  TP3 exports, and TP2 resident TrellisMX exports (non-offload); for resident
  TP2 TrellisMX on `> 64 GiB` integrated GPUs, `deepseek41` also caps
  Ignition's integrated host headroom at `2 GiB` during `session.tune()` and
  `capture_forwards()`.
- **DGX Spark TP3 note:** On GB10, TP3 with concurrency 32, 4 image slots, 7
  DSpark drafts, BF16 MLA, and CSF scales uses ~104.7 GiB/rank before cache
  backing; serve with `--memory-limit=-1G` (a 4 GiB reserve leaves insufficient
  memory for continuation rows).
- **Prepared-weight rebuild (`ignition rebuild`):** `deepseek41` implements
  `RECIPE.rebuild` via `PreparedWeightImporter` for resident MXFP4 / CSF cores
  (including DSpark speculation, steering sidecars, vision, and shared Engram
  tables, with `--reuse-weights` on single-deployment rebuilds). EXL3,
  TrellisMX / external-extent, tiered MoE offload (`--enable-offload`), DFly2,
  and SM103 rebuilds fail closed and remain tracked in
  [docs/TODO.txt](../TODO.txt).

## `deepseek4` (`deepseek-v4-flash`)

- **Checkpoint and topology:** `local-inference-lab/DeepSeek-V4-Flash-Vision-Exp-lossless-CSF`
  (149.4 GiB stored / 149.3 GiB device, TP2/TP4, 1,048,576-token context,
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1)`). Includes vision
  and checkpoint-integrated DSpark (5 drafts, packed 128-row cap, 64-graph
  budget); no offloaded Engram tables. Rejects numeric `reasoning_effort`.
- **Cache layout:** 256-token logical pages (64 C4 latent records + FP8
  retrieval index, or two C128 dense-history records; FP8/BF16 payloads with
  scale footer). Legacy 128-token V4 cores are incompatible and must be
  re-exported. Bidirectional image spans stay within one prefill chunk.
- **DGX Spark TP2:** Exceeds one Spark's DRAM; runs TP2 or TP4 across Sparks
  over RoCEnante. At TP2 concurrency 16 with 8,192-token chunks on GB10, fixed
  allocations take 85.3 GiB/rank with 14.4 GiB KV cache at the 4 GiB reserve
  (image requests and four-Spark TP4 are unqualified on GB10).
- **Speculation (`dspark`):** Replicates the `[129,280, 256]` Markov head on
  every rank (+31.6 MiB/rank at TP2 / +47.3 MiB/rank at TP4 against GB10
  fixed-VRAM budgets, eliminating the dedicated Markov vocabulary AllGather IPC
  channel and per-draft FP32 vocabulary AllGathers) and enables block proposal
  broadcast with fused full-softmax Markov proposals on supported BF16 batch
  sizes (`b in {1, 2, 4}` or `b % 8 == 0`) and block-broadcast proposals for
  `b = 6`, `b = 12`, and `--markov-head-quantization nvfp4`. Existing
  self-contained cores continue to serve their captured sharded path; a fresh
  export is required to adopt replicated Markov weights and block proposal
  broadcast. Live TP2/TP4 hardware qualification (target-token correctness,
  `top_p=0.95` acceptance rate, NVFP4 whole-head scaling, fixed VRAM, and
  decode latency) remains open in [docs/TODO.txt](../TODO.txt).
- **Flags:** `--draft-head-quantization`, `--markov-head-quantization`, and
  `--no-stream-overlap`.
