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
- **Speculation (`dspark` / `dfly2`):** Defaults to DSpark (7 drafts, 128-row
  packed target cap, 64-graph budget; `--speculative-method dfly2` selects
  DFLY2, max 5 drafts, required for `--draft-body-quantization`). Independent
  draft head overrides: `--draft-head-quantization nvfp4|mxfp8` (retains target
  BF16 head; extra quantized copy not in initial weight estimate) and
  `--markov-head-quantization nvfp4|fp8` (row-scaled E4M3 with FP32 scales).
  Re-export fresh weights when first changing head quantization.
  On one GPU, `--offload-draft-rcut N` with expert offload restricts
  DSpark positions starting at N to the experts chosen by the first N
  positions of every active request. It defaults to zero (off).
- **Recipe-specific options (`DeepSeek41Parameters`):**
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
    and `--row-shard-attention` while resident entries retain them. Qualified for
    text serving at TP4 on single-host SM120 PCIe; SM103, SM121, TP2, TP3, TP6,
    RoCE, vision, and scored prefill remain open in [docs/TODO.txt](../TODO.txt).
  - With expert offload, `--offload-decayed-eviction` ranks eligible VRAM
    victims by recent demand and age. `--offload-decayed-admission` uses
    the same history to retain misses with at least 3 uses including the
    current visit. Counts halve every 1,024 layer sweeps. Select decayed
    eviction explicitly or use cross-layer slabs, which maintain this history.
  - For TrellisMX decode and verification:
    - `--dense-l2-prefetch-nonblocking` marks each layer entry and the
      first demand submission on the compute stream. A dedicated
      nonblocking stream at the lowest available priority reads persistent
      weights until the next marker. The last layer stops the reads.
      Compute joins the stream once after logits. This join can expose
      unfinished reads; check node timings on the serving GPU.
    - Add `--dense-l2-prefetch-fused` to `--dense-l2-prefetch-nonblocking`
      to publish the position from the reads themselves. Dense and expert
      phases use separate low-priority streams so that a later read can
      stop an earlier one. Compute resets the position at entry and
      joins both streams after logits. The schedule requires serialized
      forwards and persistent read-only weights.
      - On one rank with direct variable-rate TrellisMX and 1–16 rows,
        attention can defer the shared weights until index selection.
        Each demand records whether any of its first 64 slots needs a
        transfer. Only a completely resident sample throttles reads of
        the following layer on high load latency. These reads include
        mixing and index weights. The last demand reads a prefix of
        the paired or contiguous BF16 vocabulary projection, when
        available. The projection still evaluates every vocabulary row.
      - Other plans throttle reads during expert execution on high
        load latency and stop at the last demand.
    - `--pack-dense-mxfp8 qkv-down,q-up,output-down,output-up,shared-up`
      requests scaled FP8 packing on TP1 and on TP2 cross-layer slabs.
      TP2 replicates Q/KV down and packs each rank's local columns or rows
      for the other four projections. An unrepresentable matrix retains
      its original storage. TP2 preparation rejects different packing
      choices between ranks before graph capture.
    - `--offload-cross-layer-slabs` lets a demand replace an expert from
      another layer in the same size class. The directory accepts one to
      eight classes of 4 KiB aligned extents. Each expert supplies a class
      ID. Each slot keeps its byte offset and class across replacements.
      The store uses decayed eviction and reuses completed copies for one
      trip around the bypass ring. The default keeps separate
      pools per layer and allows targets to reclaim draft loans.
      Use `--enable-offload --offload-only` with single-extent K2/P25/K3/K4
      weights and enough host RAM for every expert. Automatic prediction
      resolves to `none`. For TP1 lookahead, select `--offload-predictor learned`
      and `--offload-prefetch-policy single-strict` with a calibrated
      one-layer DMA head. After demand pins its slots, the predictor can
      request one expert for the following layer. It combines probabilities
      of at least 0.99 across live rows and requires a union probability of
      at least 0.85. Among idle, unpinned slots, it evicts residents with
      probability below 0.30 first, then ranks by decayed use and age.
      Embedding and far heads issue no transfers. On TP1 and TP2,
      `--offload-predictor router` uses the following layer's gate without
      predictor weights. Keep `--offload-prefetch-policy single-strict` and
      the default router threshold of 1.1. Shared slots disable same-layer
      copies. Only live rows with probability at least 0.99 contribute
      to the union. At most one transfer can replace an idle, unpinned
      resident whose decayed use does not exceed the candidate's.
      On one host, add `--offload-early-router` and `--offload-defer-predict-join`
      to forecast before the routed experts finish. This experimental option
      applies to untiled decode and verification with at most 16 rows.
      At attention, the gate estimates which residents to protect without
      issuing copies. The feed-forward mix uses the following layer's mean
      attention coefficients and pre weights from its preceding nonempty
      step. History starts at zero. Both forecasts use sigmoid plus bias
      and combine calibrated probabilities of at least 0.12 across live
      rows. Only the following gate can request a transfer, at most one
      at a union probability of at least 0.85. Among eligible slots of
      the required size, the shared pool prefers to evict residents below
      0.30 probability, then ranks them by decayed use and age. The
      incoming expert needs no prior demand.
      With `--offload-decayed-admission` and `--offload-idle-refill`,
      `--offload-saved-victims` lets demand and refill reuse up to four
      eviction candidates per layer and size class on each device.
      The model's gate still selects the experts. The option defaults to off.
      Direct prediction and fixed residency are incompatible.
      With `--tp 2`, each rank stores all 384 expert IDs with 1,152
      intermediate channels per expert. The ranks check sizes, class IDs
      and placement before capture. Each GPU then loads its own weights
      and evicts locally. The router reads replicated residuals and mixing
      coefficients. Each rank retains the feed-forward reduction, including
      when it runs in the following layer's attention prologue.
      TP2 can use grouped demand, early requests, resident-first and
      single-pass execution. KV stays replicated unless you also select DCP.
      `scripts/fit_offload_placement.py` fits global knapsack shares and
      expert order for `--offload-placement-profile`. Add `--shares-only`
      to keep the supplied predictor's order, or expert ID order without one.
    - On TP1 and TP2 cross-layer slabs, `--offload-idle-refill` enables decayed eviction history and reuses
      completed temporary copies. After direct demand, it can refill a
      missed expert from RAM when it outranks an eligible resident of the
      same rate. `--offload-refill-window-us` limits the estimated queue
      time per rank at 54.1 GB/s, or 36.3 microseconds per MB with saved
      victims. The default window is 2,800 microseconds.
    - `--offload-grouped-demand` deduplicates routes in parallel.
      `--offload-request-before-shared` submits transfers before forking a
      concurrent shared expert.
    - `--offload-resident-first` computes ready routes separately. It adds
      two BF16 results, so the rounding can change. `--offload-concurrent-wait`
      runs the transfer wait on another stream during the first projection.
    - `--fuse-trellis-experts` decodes hybrid P8 weights during projection for
      1 to 16 direct rows. It requires coupled rotations and inline scales.
      With resident-first execution it retains individual FP32 route outputs
      for a single reduction in routing order. Add `--single-pass-trellis-experts`
      and `--offload-concurrent-wait` to poll each expert's transfer in the
      projection. This kernel accepts up to 64 rows. Direct execution needs
      six slots per row and must fit the predictor's row limit. Larger batches
      use the tiled path. Multi-atom layouts need canonical backing for every expert.
    - `--draft-quantization int2` packs the three resident DSpark expert
      layers on SM120 TP1 or TP2. Each row uses signed or ternary levels
      with four-bit scales for blocks of 32 weights. This changes proposal
      probabilities. The verifier consumes the distribution used to draw
      each token. Use positive draft depth and resident MXFP4 weights.
      On TP1 and TP2 cross-layer slabs, `--draft-resident-profile`
      selects a subset by checkpoint ID. Without a fixed count, supply
      lists of 100, 64 and 36 distinct IDs in JSON keys `"0"`, `"1"`
      and `"2"`. Each TP2 rank packs the same experts in sorted order
      with 1,152 intermediate channels. The 200 experts occupy 902.15 MiB
      per GPU including scales. `--offload-draft-rcut` can further restrict
      the routes for later positions within a proposal.
      With `--draft-int2-tensor-cores`, up to eight routes that pick the
      same expert share one read of its weights, multiplied in BF16 on
      the tensor cores. Sums can differ in the last bits from the scalar
      kernels, so proposals can differ. The option is off by default,
      requires `--enable-offload` and new graphs, keeps the stored
      weights and is unqualified on device.
    - `--pack-vocabulary-head` uses an existing NVFP4 DSpark draft head
      to reconstruct the BF16 target during projection. It requires
      `--offload-only --draft-head-quantization nvfp4`. Each target row
      stores 5,760 bytes including up to 160 exceptions. An overflow
      retains the BF16 target. A decoding mismatch aborts preparation.
      TP2 cross-layer slabs pair each rank's local target rows with its own
      draft and scale. Summing logits in a different order can change the
      last bits.
    - With learned prediction, `--offload-wide-decode` keeps 9 to 16 rows on
      the direct path. For shared slabs or per-layer pools, add
      `--offload-wide-prediction` and `--offload-prefetch-policy single-strict`
      to predict 9 to 16 rows too.
      With calibrated scores and complete RAM coverage, this policy requests
      at most one near expert above a 0.85 probability floor and no far expert.
      `--offload-defer-predict-join` joins the predictor at the next demand
      or at decoder exit.
    - `--offload-predictor router` uses the target gates for up to 16
      direct rows without a predictor checkpoint. With per-layer pools it
      protects residents at probability 0.3 or higher. The router threshold stays at
      1.1, which disables same-layer copies. For the following layer it
      requests at most one expert at probability 0.85 or higher. Use
      `--offload-defer-predict-join` to overlap that request with attention.
  - `--enable-offload`: unified fixed-residency + 3-tier MoE offload export on
    SM120/SM121 (enables TP1 and TP2 on standard checkpoints, and rate-grouped
    TrellisMX P8 offload / canonical multi-TP LCM sharing when a snapshot-local
    TrellisMX sidecar is present).
  - `--offload-miss-slots {64,72,96,128,192}`: reserve slots for expert misses on
    TP1 TrellisMX or TP2 cross-layer slabs with `--enable-offload --offload-only`
    (default 128 per rank). Each prompt wave uses half the slots. Smaller reservations leave more room for
    resident experts but can split a batch into more waves.
  - `--resident-max-concurrency N`: decouple resident deployment max concurrency
    from offloaded deployment concurrency during unified multi-TP exports by
    preserving parent `--max-concurrency` and explicit speculative budgets on
    the offload deployment while overriding and scaling them on the resident
    deployment (for example `--max-concurrency 16 --resident-max-concurrency 32`
    on unified TrellisMX 3.00 bpw TP1/2/3 exports; cannot accompany
    `--offload-max-concurrency`).
  - `--offload-placement-profile PATH`: override startup layer shares and expert
    priorities on TP1 TrellisMX or TP2 cross-layer slabs with
    `--enable-offload --offload-only`. Each rank checks the full expert
    byte sizes and rate indices in the profile against its local slices.
    For TP2, pass one rank's extent directory and pool budget to the fitter.
    Learned prediction uses the same model weights. The export binds both
    the profile SHA-256 and the packed rate map to weight reuse and graph caching.
    Fit a profile against an existing export's extents:

    ```sh
    python scripts/fit_offload_placement.py --extents "$EXTENTS" --pool-bytes "$MAPPED_BYTES" \
        --train train.jsonl --heldout validation.jsonl --predictor "$PREDICTOR" --output placement.json
    ```

    Each JSON line describes a run: `sidecar_manifest_sha256` from the routed
    checkpoint, `prompt_sha256` (a list of lowercase SHA-256 hashes of the
    original UTF-8 prompts before templating), emitted `tokens`, and
    `counts[layer][expert]` (one hit per distinct demand per step). Keep prompt
    families in one split. The script rejects shared hashes and fits only on
    training counts. It budgets 128 bypass slots by default. Compare static
    misses for the predictor, fitted shares alone, and both tables. These
    estimates exclude prediction, eviction, host-tier changes and queueing.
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
  - *TrellisMX on one GPU:* A TP1-only offload export keeps the DSpark Markov
    embedding on the GPU. The single-GPU sampler reads it directly without
    row staging. Budget 63.125 MiB of device memory for the BF16 table.
    Export fresh weights when changing placement.

    Two experimental SM120 TP1 offload options select target decode and
    verification kernels for 1–16 rows. Both default to off and require a
    graph export without persistent decode or DFly2.
    - `--offload-short-attention` changes the launch shapes for attention
      and shared gate/up projections selected by `--pack-dense-mxfp8`.
      At least one packed attention projection must be requested. Only
      matrices that actually pack and support direct execution use these
      kernels. Shared gate/up requires a BF16 activation plan.
    - `--offload-cluster-mhc` is off by default. It requires stream overlap
      and b12x split mHC support.
      Five blocks mix each incoming BF16 residual row with 5,120 columns.
      A separate stream computes coefficients with 20 Sinkhorn iterations.
      Compatible QKV projections consume MXFP8 activations encoded during
      normalization. Adjacent local layers can add the shared and routed
      outputs during mixing if the predictor does not need their sum.
      Pre-only calls retain b12x. The reduction can change rounding.
  - *SM120 persistent post-attention decode (`DecodeFusionPolicy.persistent_decode`):*
    fuses WO projection, lagged mHC residual updates, router, shared expert,
    routed experts (single-launch W4A8 MXFP4 dense or inline CSF, or 3-stage
    PDL TrellisMX P8), PCIe Lamport tile AllReduce, and next-layer pre-attention
    normalization/MXFP8 handoff through `b12x.decode` (`persistent_decode_max_tokens=128`,
    `persistent_decode_wire_mode="bf16"`). Enabled by default on SM120 PCIe
    resident TP3/TP4 MXFP4 and SM120 resident TrellisMX (`TP=1..4`) profiles,
    and disabled on SM103, SM121, and RoCE. Offload keeps the standard path by
    default.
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
