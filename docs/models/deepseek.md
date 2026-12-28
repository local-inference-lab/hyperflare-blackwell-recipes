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
- **Engram tables:** 188.8 GiB stored once in the core in checkpoint row order
  (each host holds the full table; local ranks share reader/cache; TP4 assigns
  2 bigram, 2 trigram, and 2 four-gram heads round-robin per rank; TP3 divides
  24 heads evenly). Disk delivery defaults on; `--embedding-table-resident-scales`
  defaults on discrete GPUs and off on unified memory (additive to row cache);
  `--embedding-table-storage ram` loads full tables into host RAM. Engram
  n-grams do not cross image boundaries.
- **Precision, scales, and MLA:** Target vocabulary head stays BF16 weights with
  FP32 logits. `--expert-scale-compression` defaults to `csf` (shared expansion
  scratch, ~3% conservative weight reduction estimate; pass `native` to keep
  uncompressed scales). `--mla-compute-mode` defaults to `bf16` (`auto` lets
  b12x select arithmetic while preserving packed KV).
- **Speculation (`dspark` / `dfly2` / `solodspark`):** Defaults to DSpark
  (7 drafts, 128-row packed target cap, 64-graph budget; `--speculative-method
  dfly2` selects DFLY2, max 5 drafts, required for `--draft-body-quantization`;
  `--speculative-method solodspark` selects SoloDSpark adaptive tree
  speculation combining checkpoint-merged `mtp_merged.safetensors` draft
  weights, a 1-layer read-only `GlobalKVTap` cross-attention bridge reading a
  single frozen target global KV layer (`kv_source_layer=20` by default, using
  sparse top-K indices from `index_source_layer=36` by default, and gated by
  the checkpoint-configured `global_kv_tap.max_batch` threshold, default `15`,
  above which high-concurrency draft graphs skip the residual bridge while
  preserving identical target verification) with zero extra
  KV VRAM, and a `LiteTree` tree-width selector coupled with a hybrid
  chain/tree graph catalog). Independent draft head overrides:
  `--draft-head-quantization bf16|nvfp4|mxfp8` (`bf16` shares the target
  model's resident BF16 `head.weight` with zero duplicate copy and zero extra
  VRAM, and is the default on `solodspark`; `nvfp4`/`mxfp8` retain the target
  BF16 head with an extra quantized draft head copy not in the initial weight
  estimate) and
  `--markov-head-quantization nvfp4|fp8` (row-scaled E4M3 with FP32 scales).
  Re-export fresh weights when first changing head quantization.
- **Recipe-specific options (`DeepSeek41Parameters`):**
  - `--solodspark-checkpoint PATH`: checkpoint directory containing merged
    SoloDSpark MTP draft (`mtp_merged.safetensors`), `GlobalKVTap`, and
    `LiteTree` weights (`manifest.json` SHA-256 verified). Required when
    `--speculative-method solodspark` is selected and accepted optionally on
    `--speculative-method dspark`; rejected on `dfly2`, when speculation is
    disabled, or when combined with `--dcp` / `--dcp-degree > 1`.
  - `--packed-prefill`: prepares up to four text-only `TerminalPrefill` shapes
    (`W_req <= 128`, `P <= 2,048`, executing all 40 layers without bounded
    decoder-suffix truncation; see
    [`packed-prefill-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/packed-prefill-design.md)).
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
  - `--enable-offload`: unified fixed-residency + 3-tier MoE offload export on
    SM120/SM121 (enables TP1 and TP2 on standard checkpoints, and rate-grouped
    TrellisMX P8 offload / canonical multi-TP LCM sharing when a snapshot-local
    TrellisMX sidecar is present).
  - `--resident-max-concurrency N`: decouple resident deployment max concurrency
    from offloaded deployment concurrency during unified multi-TP exports by
    preserving parent `--max-concurrency` and explicit speculative budgets on
    the offload deployment while overriding and scaling them on the resident
    deployment (for example `--max-concurrency 16 --resident-max-concurrency 32`
    on unified TrellisMX 3.00 bpw TP1/2/3 exports; cannot accompany
    `--offload-max-concurrency`).
  - `--steering-sidecar PATH`: removes a layer direction from attention and
    shared-expert outputs scaled by `core_parameters.steering_scale` in `[0, 1]`
    (unsupported on reference SM103 preparation).
  - `--dcp` / `--dcp-degree N`: opt-in grouped-superpage decode context
    parallelism (`D in {2, 3, 4}`, `1` to disable; `page_tokens = 128 * D` with
    `GROUP_TOKENS = 16` chunk interleaving and `tokens_per_record = ratio * D`).
    Uses opt-in `--dcp` / `--dcp-degree` (default off) rather than shared
    default-on `--no-context-parallel` / `--dcp-size` to leave non-DCP
    DeepSeek V4.1 preparation unchanged. Under DCP (`D > 1`), paged latent and
    index `HistoryRegion` planes are marked `replicated=False` (per-rank
    sharded), while non-DCP (`D = 1`) preserves `replicated=True`. Admits
    single-host PCIe SM120 TP2/TP3/TP4 Target + DSpark only (`--dcp-degree` must
    divide TP world size, e.g. `2` or `4` on TP4; rejects DFly2, SoloDSpark /
    `--solodspark-checkpoint`, SM103, SM121, and cross-host RoCE). Context must be aligned to `128 * D` (e.g. `1,048,320` for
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
    routed experts (single-launch W4A8 MXFP4 dense or inline CSF, or 3-stage
    PDL TrellisMX P8), PCIe Lamport tile AllReduce, and next-layer pre-attention
    normalization/MXFP8 handoff through `b12x.decode` (`persistent_decode_max_tokens=128`,
    `persistent_decode_wire_mode="bf16"`). Enabled by default on SM120 PCIe
    resident TP3/TP4 MXFP4 and SM120 resident TrellisMX (`TP=1..4`) profiles,
    and disabled on SM103, SM121, RoCE, and tiered offload profiles.
  - *SM120 TP4 SoloDSpark adaptive tree speculation (implemented; 0K-context
    concurrency-8 repetition loop-guard triage, default shared-BF16 `flare run`
    qualification, and broader topology coverage across SM103, SM121,
    TP1/TP2/TP3/TP6, multi-host RoCE, `--enable-offload`, and grouped-superpage
    DCP tracked in [docs/TODO.txt](../TODO.txt)):*
    pairs a 1-layer read-only `GlobalKVTap` cross-attention bridge
    (`kv_source_layer=20`, `index_source_layer=36`, and `max_batch=15` by
    default, where draft graphs above `global_kv_tap.max_batch` omit the
    residual branch without altering exact target verification; `post_mtp2`,
    `pre_mtp2_ffn`, and `pre_mtp1_ffn` placements with optional score-ranked
    right-widening via `index_widen_width` in `1..16`), `LiteTree`
    adaptive tree drafting, vocabulary-parallel 2-kernel tree verification, and
    fused tree hidden+Engram commit with a hybrid chain/tree graph catalog.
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
- **Integrated GPU preparation memory (`SM121` / unified memory):** On
  integrated CUDA GPUs, `deepseek41` releases clean file-backed OS page cache
  (`ignition.preparation.host_memory.release_page_cache`) for base and DFly2
  checkpoint shards after weight loading and for each layer's TrellisMX
  sidecar file(s) after reading them so cached shard pages do not count against
  unified free memory during tuning, compilation, and capture. Tight integrated
  preparation budgets (`0` bytes tuning-growth reserve and `256 MiB`
  compile-worker device budget) apply on integrated GPUs for EXL3 checkpoints,
  TP3 exports, and TP2 resident TrellisMX exports (non-offload).
- **DGX Spark TP3 note:** On GB10, TP3 with concurrency 32, 4 image slots, 7
  DSpark drafts, BF16 MLA, and CSF scales uses ~104.7 GiB/rank before cache
  backing; serve with `--memory-limit=-1G` (a 4 GiB reserve leaves insufficient
  memory for continuation rows).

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
- **Flags:** `--draft-head-quantization`, `--markov-head-quantization`, and
  `--no-stream-overlap`.
