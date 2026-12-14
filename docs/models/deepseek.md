# DeepSeek V4 and V4.1 recipes

Both recipes use native programmatic Rust prompt encoders (`deepseek-recipe` in
Helios, tokenizer asset only, atomic `<｜deepseek_image｜>` token ID `129264`),
defaulting to thinking enabled with `high` effort (`low`, `high`, `xhigh`,
`max`; rejecting `drop_thinking`, assistant continuation, and
`add_generation_prompt=false`). DeepSeek V4.1 also accepts integer scores
`1..=100` in `reasoning_effort` (prompt hint, not a token budget).

## `deepseek41` (`deepseek-v4.1-flash`)

- **Checkpoint and topology:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` (475.2 GiB
  stored / 285.5 GiB device, 1,048,576-token context, 128-token logical pages,
  `SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1)`). Supports TP3, TP4,
  TP6 (plus TP1 and TP2 with `--enable-offload`, and explicit SM103 TP1). When a
  snapshot-local TrellisMX sidecar (`trellismx_tp{W}/` or canonical
  `trellismx_tp2/` resharded on the fly for `W` in `{1, 2, 3, 4, 6}`) is present,
  resident TP2 is also supported without `--enable-offload`, and unified multi-TP
  exports share canonical TrellisMX atoms across resident and offloaded topologies.
  TP3 splits 2,304-wide experts cleanly into 768-wide shards, pads 8 attention
  output groups to 9 (zero query/output weights on rank 2's extra group), and
  shards vocabulary into 43,136-row slices (excluding 128 padded logits before
  sampling).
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
- **Recipe-specific options (`DeepSeek41Parameters`):**
  - `--packed-prefill`: prepares up to four text-only `TerminalPrefill` shapes
    (`W_req <= 128`, `P <= 2,048`, executing all 40 layers without bounded
    decoder-suffix truncation; see
    [`packed-prefill-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/packed-prefill-design.md)).
  - `--vocabulary-parallel-sampling`: keeps proposal/verification probabilities
    on vocabulary-owning ranks (admits TP2, TP4, and TP6, plus TP3 on
    cross-host SM121 RoCE or when PCIe `DcpAllToAll` supports TP3; also admits
    TP1 with `--enable-offload` for non-DFly2 unified exports, where TP1
    executes single-GPU full-vocabulary sampling while retaining the
    vocabulary-parallel `markov_head` LCM partition layout). Requires positive
    draft depth, BF16 or FP8 Markov weights (rejects NVFP4 Markov), and
    disabled top-k/top-p/min-p. Changes Markov partition layout (needs fresh
    weight export). Qualified at TP4 concurrency 1; TP2 and higher concurrency
    remain open in [docs/TODO.txt](../TODO.txt).
  - `--row-shard-prefill` / `--row-shard-attention`: row-sharded prefill (and
    sequence-parallel attention when both are set; `--row-shard-attention`
    requires `--row-shard-prefill`). Admits TP2 and TP4 on SM120/SM121, plus TP3
    when cross-host SM121 RoCE or PCIe `DcpAllToAll` TP3 support is available.
    Rejected on standalone `--enable-offload` runs; permitted on unified
    `--enable-offload` exports where offloaded entries strip `--row-shard-prefill`
    and `--row-shard-attention` while resident entries retain them. Qualified for
    text serving at TP4 on single-host SM120 PCIe; SM103, SM121, TP2, TP3, TP6,
    RoCE, vision, and scored prefill remain open in [docs/TODO.txt](../TODO.txt).
  - `--enable-offload`: unified fixed-residency + 3-tier MoE offload export on
    SM120/SM121 (enables TP1 and TP2 on standard checkpoints, and rate-grouped
    TrellisMX P8 offload / canonical multi-TP LCM sharing when a snapshot-local
    TrellisMX sidecar is present).
  - `--steering-sidecar PATH`: removes a layer direction from attention and
    shared-expert outputs scaled by `core_parameters.steering_scale` in `[0, 1]`
    (unsupported on reference SM103 preparation).
  - `--dp-ep` (with `--max-concurrency-per-rank N`, `--ep-dispatch-codec
    mxfp8|bf16`, `--ep-combine-codec bf16|mxfp8`, `--ep-expert-layout
    interleaved|contiguous`, and `--ep-hetero-recv-tokens N`): switches
    DeepSeek V4.1 from tensor parallelism to Data-Parallel Attention plus
    Expert-Parallel MoE on 2, 4, or 8 single-host SM120 PCIe GPUs. Each rank
    replicates 64-head MLA attention, KV/DSA caches, 24-head Engram lookup
    (coalesced into one zero-copy segment per plane), shared MLP, and the full
    vocabulary head while sharding the 384 target and 128 DSpark draft routed
    experts over `b12x.comm.pcie.EpAllToAll`. Because each DP rank holds its own
    independent request slots and KV pool (total fleet slots = `N * world_size`),
    `--dp-ep` rejects bare `--max-concurrency` (and `[defaults]` / `[models.*]`
    `max_concurrency` unless overridden via `--max-concurrency-per-rank N`),
    defaults to `32` slots per rank when neither is configured, and emits
    `--max-concurrency-per-rank` in `reproduction_args` while keeping the single
    canonical per-rank `max_concurrency` deployment parameter in
    `PreparationManifest`. `--max-concurrency-per-rank`, `--ep-dispatch-codec`,
    `--ep-combine-codec`, `--ep-expert-layout`, and `--ep-hetero-recv-tokens`
    all require `--dp-ep`. By default, `PreparedEpAllToAll` dispatches on the
    auxiliary stream concurrently with the non-cooperative shared MLP; SM120
    auxiliary-stream SM co-residency profiling remains open (see
    [docs/TODO.txt](../TODO.txt)), so pass `--no-stream-overlap` to serialize
    dispatch onto the main stream if contention appears.
    `--ep-hetero-recv-tokens N` sets the minimum cross-rank total EP MoE receive
    token capacity per rank graph for heterogeneous waves (summed across all
    ranks, at most `world_size * 4,096`; `0` disables the floor). Defaults
    preserve checkpoint precision (`mxfp8` dispatch matching `W4A8_MX` MoE
    activations, lossless `bf16` combine, `interleaved` expert layout, and `0`
    heterogeneous receive floor) and record derived `ep_max_local_tokens`
    (capped at `4,096`) in signed `PreparationManifest` deployment parameters.
    Adding `--dp-ep-narrow-max-fleet-concurrency K` (`0` = off, recommended
    `32`, bounded by `min(64, per-rank concurrency)`, requires `--dp-ep` and
    positive learned draft depth) embeds compact `narrow-*` graphs executing
    tensor-parallel attention and rank-local EP MoE in lockstep across all
    ranks for up to `K` simultaneous fleet-wide requests; fleet demand above
    `K` runs on wide DP-EP graphs up to `world_size * per-rank concurrency`.
    Planning budgets derive narrow weight-repack bytes and PCIe collective IPC
    slab bytes from checkpoint geometry (`dp_ep_narrow_weights_bytes()` and
    `dp_ep_narrow_collective_bytes()` in
    `hyperflare_recipes/recipes/deepseek41/config.py`) rather than fixed
    literals: at world size `4` with 3-layer DSpark speculation, the budgeted
    repack upper bound (full checkpoint precision across target and draft
    `wo_a`/`wo_b`, shared MLP, and the two Engram projections) is `1,301.8 MiB`
    per rank with an unquantized draft head, `1,390.6 MiB` per rank with
    `--draft-head-quantization nvfp4`, and `1,469.5 MiB` per rank with
    `--draft-head-quantization mxfp8` (`2,575.1` / `2,752.6` / `2,910.5 MiB` at
    world size `2`; `823.7` / `868.2` / `907.8 MiB` at world size `8`, which
    includes a 64-aligned zero-padded BF16 target-head copy of `165,806,080`
    bytes and omits `narrow_markov_head` because narrow vocabulary-parallel
    sampling is disabled at world size `8`). With `K = 32`, `prefill_chunk =
    4096`, and speculative token capacity `128` (`256`), the budgeted narrow
    PCIe collective IPC slabs add `225.1 MiB` (`274.6 MiB`) per rank at world
    size `4` without `--packed-prefill`, or `263.8 MiB` (`310.7 MiB`) with
    `--packed-prefill`; `prepare_rank()` records the realized peer-storage
    delta in `memory_report["narrow_collective_slab_bytes"]` and graph count in
    `memory_report["narrow_graphs"]`. Wide and `narrow-*` graphs share
    `core_storage.graph_pool`, whose incremental CUDA graph-pool footprint is
    not separately budgeted before capture. Recorded verbatim as
    `dp_ep_narrow_max_fleet_concurrency` in signed `PreparationManifest`
    deployment parameters when positive and omitted when `0`. Cores carrying
    `narrow-*` graphs require companion Helios dual-catalog contract support
    because pinned Helios (`main`) indexes serving graphs in a single flat
    namespace and treats equal-shape wide and `narrow-*` graphs as duplicates;
    when the flag is `0`, no `narrow-*` graphs or manifest key are emitted.
    `--ep-hetero-recv-tokens` is bounded by `world_size * 4,096` during
    validation so the signed manifest matches the runtime receive capacity.
    Rejects `--enable-offload`, `--offload-extents-dir`, TrellisMX sidecar
    checkpoints, `--row-shard-prefill`, `--row-shard-attention`,
    `--vocabulary-parallel-sampling`, `--speculative-method dfly2`, SM103, and
    multi-host or RoCE placements (`--ranks > 1`, `--roce-ring`, `--roce-chain`).
    Requires `b12x.comm.pcie.EpAllToAll` in FlashInfer, Ignition view
    realization at `flare::storage_call` boundaries, and companion Helios DP-EP
    native serving support. The Layer 2 multi-GPU replay and parity driver lives
    at `qualify/deepseek41_dp_ep.py` (`python -m qualify.deepseek41_dp_ep --gpus
    0,1,2,3 --dp-ep --max-concurrency-per-rank 64 --max-hidden-rel-l2 <bound>
    --min-hidden-cosine <bound> --output /tmp/deepseek41-dp-ep.json`, supporting
    `--mode all|ep-ops|model` and `--record-only` for initial un-gated trace
    capture, which records `"passed": null`);
    locked-environment export, execution of that SM120 replay/parity run,
    auxiliary-stream SM co-residency profiling, and
    2-GPU/8-GPU/alternate-codec/layout qualification remain open in
    [docs/TODO.txt](../TODO.txt).
  - **Split speculation and packed grammar masks (`--speculative-schedule`,
    `--split-speculative-drafts`, `--packed-grammar-mask`):** `--speculative-schedule {fused,split,both}`
    (default `fused`, requires positive learned draft depth, rejected on
    single-GPU reference SM103) splits adaptive packed speculative rounds into
    paired `packed-proposal{B}x{W}-drafts{D}` (`packed_token_capacity = B`,
    `confidence_width = D`) and
    `packed-verify{B}x{W}-drafts{D}-tokens{P}` (`confidence_width = 0`) graphs
    (plus matching `narrow-` graphs when `--dp-ep-narrow-max-fleet-concurrency`
    is positive). `--split-speculative-drafts N` (default `0`) preserves the
    configured depth at zero; positive values require `split` or `both`, set
    split `W=N+1` and `D=N`, omit split verifiers with `P > B*W` (back-filling
    `(B, B*W)` when filtering would drop a batch bucket), and size split
    storage, grammar buffers, and (under `split`) target-side decode/verify
    buffers to the selected geometry. Because `PreparedDraft` executes the full
    `B * draft_tokens` 3-layer DSpark backbone and slices outputs via
    `logit_slice`, draft-side compute savings apply to head projection and
    Markov sampling (plus target verification), not the draft backbone. Fused
    graphs under `both` retain the configured full depth. Wide and narrow
    catalogs each
    allocate their own zero-initialized
    `SplitProposalStorage` (declared in `export_zero_ranges` so the exporter
    omits disposable bridge tensors from the serialized core image and zeroes
    them at load; dominant term `max_split_batch * D * vocab_shard * 4` bytes
    for FP32 proposal probabilities). With `--speculative-schedule both`, full
    split depth, and `--packed-grammar-mask` disabled, split verification graphs
    reuse each fused twin's prepared target forward (tight-`P` batched verifiers
    with `batch > 1` and effective width below logical width still take a
    small-batch `.contiguous()` bridge slice copy, whereas
    `--speculative-schedule split` and masked `both` are zero-copy across all
    shapes); shallow split graphs prepare their own targets. Enabling
    `--packed-grammar-mask` (default
    off, requires `--speculative-schedule` in `{split, both}`) allocates one
    shared host-mapped `packed_grammar_drafts` output buffer
    (`int32[max_split_batch, D]`, omitted from graph `inputs`) populated by split
    proposal graphs and one shared zero-initialized device `packed_grammar_mask`
    buffer (`int32[max_split_batch, W, ceil(vocab / 32)]`, declared in
    `export_zero_ranges`, emitted in `ExecutionManifest.graphs[].input_bindings`
    on split verification graphs only and intentionally omitted from
    `ModelContract.graphs[].inputs` like transport-level `frame_index`,
    `submission_sequence`, and `logprob_*` bindings so the Protobuf
    `InputSource` schema stays unchanged). Because `packed_grammar_mask` is
    zero-initialized on device, an unstaged mask scores every token `-inf` and
    invalidates every masked verification row (including rows with
    `grammar_enabled == 0`) until the runtime populates allowed token bits (or
    all-ones `-1` for unconstrained, padded, and zero-live rows) for every live
    submission row. When bound on a
    verification round, `packed_grammar_mask` applies unconditionally by
    submission row and verification position in both full-vocabulary and
    vocabulary-parallel target scoring, replacing the 2-D per-slot
    `sampling_grammar_mask` across all verification positions. Persistent
    `SplitProposalStorage` (including one-shot cohort replay stamps checked by
    `PreparedSplitVerifyRound` enforcing whole-batch cohort stability — no
    per-row churn between paired proposal and verify launches — so mispaired,
    stale, or duplicate verify replays fail closed) and `packed_grammar_mask` device bytes are accounted
    for in `DeepSeek41Parameters.adjust_weights_bytes()` and reported as
    `split_proposal_storage_bytes` and `packed_grammar_mask_bytes` in
    `memory_report`. Both non-default
    values are emitted in `PreparationManifest` `COMBINE` parameters and omitted
    at defaults. Serving cores exported with split speculative graphs or packed
    grammar masks requires companion Helios split-speculative runtime support,
    and the paired speculative graph / packed-grammar serving contract requires
    project-owner approval prior to upstream merge. Exported `--packed-prefill`
    graphs follow the text-only `terminal_prefill` contract with
    `token_capacity = max_query_tokens` (`128`) and no vision metadata bindings.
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
