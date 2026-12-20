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
  sparse top-K indices from `index_source_layer=36` by default) with zero extra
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
    `--speculative-method dspark`; rejected on `dfly2` or when speculation is
    disabled.
  - `--decode-triton-pdl` / `--no-decode-triton-pdl`: controls same-stream
    SM120 decode Triton programmatic dependent launch (`triton.enable_pdl`) on
    `decode` and `speculative` captures with `1 <= tokens <= 128`
    (`hyperflare_recipes/components/triton_pdl.py`). Defaults on (`True`) on
    SM120 when `static_triton._run_launch_attributes` is available; pass
    `--no-decode-triton-pdl` to disable.
  - `--tree-bridge-rungs` / `--no-tree-bridge-rungs`: includes `B=1` chain
    bridge widths `(4, 5)` between narrow chains `(2, 3)` and wide trees
    `(6, 8)` in the SoloDSpark hybrid chain/tree graph catalog. Defaults on
    (`True`); pass `--no-tree-bridge-rungs` to omit.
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
- **SM120 TP3 / TP4 and TrellisMX status (implemented, pending locked-environment qualification):**
  On single-host SM120 PCIe, `DeepSeek41TP3Policy` implements typed, frozen
  placement/schedule/fusion policies derived from hardware topology and explicit
  CLI flags:
  - *SM120 TP3 all-resident (implemented; locked-environment qualification open in [docs/TODO.txt](../TODO.txt)):*
    reclaims VRAM via zero-replication attention weight gather, host-mapped
    embeddings (`HostRowGather`), host-staged vision/Markov/Engram staging, and
    per-layer staged compilation so all 384 routed experts fit resident without
    offload.
  - *SM120 TP4 high-concurrency (text serving qualified at TP4; higher concurrency and packed-prefill / vocabulary-parallel combinations tracked in [docs/TODO.txt](../TODO.txt)):*
    supports up to C=64 with packed prefill and vocabulary-parallel sampling.
  - *SM120 TP4 SoloDSpark adaptive tree speculation (qualified for resident
    single-host SM120 TP4 PCIe serving; SM103, SM121, TP1/TP2/TP3/TP6,
    multi-host RoCE, and `--enable-offload` tracked in
    [docs/TODO.txt](../TODO.txt)):*
    pairs a 1-layer read-only `GlobalKVTap` cross-attention bridge
    (`kv_source_layer=20`, `index_source_layer=36` by default; `post_mtp2`,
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
    terminal-prefill graph capacities, and omit unused `wo_a.values_tiled`
    copies (`tiled=False`) on TP2 resident CuTe-megakernel layers.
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
