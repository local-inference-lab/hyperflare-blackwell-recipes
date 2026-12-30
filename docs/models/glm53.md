# GLM 5.3 Flash (`glm53`)

Supports TP1, TP2, and TP4 (including single-GPU TP1 on DGX Station),
1,048,576-token logical context, 256-token pages, 4,096-token default prefill
chunks, vision (replicated tower merging 4 patches per feature, 64–32,768 patch
capacities, 8,192-feature reusable window), and rectangular MTP speculation
(5 drafts default, max 7, 128-row cap). Sampling defaults follow the model card:
`temperature=1.0`, `top_p=0.95`, `top_k=-1`, with declared ranges
`temperature in [0.95, 1.0]` and `top_p in [0.95, 1.0]`. Default chat-template
reasoning effort is `max`.

## Checkpoints and precision differences

| Alias | Repository | Stored / Device | Target & draft arithmetic |
| --- | --- | ---: | --- |
| `glm-5.3-flash` | `nvidia/GLM-5.3-Flash-FP4-Local` | 165.2 / 165.2 GiB | MXFP8 KDA Q/K/V, dense MLPs, and vocab head (shared by draft); block-FP8 (FP32 scales) MLA and shared experts; BF16 recurrent gates/indexer/MLA absorption; CSF NVFP4 target experts run A16 decode + A4 prefill (`B12X_W4A16_A4_PREFILL=1`; SM103 uses A4 at all sizes), draft experts run A16. |
| `glm-5.3-flash-nvfp4` | `local-inference-lab/GLM-5.3-Flash-NVFP4` | 184.4 / 184.4 GiB | BF16 text/vision projections and target vocab head; plain calibrated NVFP4 target experts run A4 at every batch size; MXFP8 draft experts run A8 (rejected on SM103 unless `--no-mtp`); load-time NVFP4 copy of vocab head for draft proposals (+`~85 MiB`/rank at TP4). |
| `glm-5.3-flash-trellismx` | `brandonmusic/glm-5.3-flash-tr3-fp8` | 172.4 / 172.4 GiB | Uniform-rate K4 TrellisMX overlay (`trellismx.hf-overlay-release.v1`, TP4 only) over a `carrier/` directory quantized from `zai-org/GLM-5.3-Flash-BF16`; BF16 carrier projections and head; routed experts run on b12x's in-tree P8 runtime. Declared in the catalog; live GPU qualification remains open in [docs/TODO.txt](../TODO.txt). |
| `glm-5.3-flash-trellismx-2375-qec` | `brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC` | 103.7 / 103.7 GiB | Four-rate per-expert compressed scale-factor TrellisMX overlay (`trellismx-p8-per-expert-release.v2`, TP4 or lossless adjacent-pair TP2 `(0, 1)`/`(2, 3)`) with root carrier tensors; ships no MTP layer-45 sidecar (prepare with `--speculative-method dflash2` or `--no-mtp`). |

- **Canonical template for `glm-5.3-flash-nvfp4`:** Replaces the checkpoint's
  bundled copy (which renders literal `None` for tool-only null-content
  messages) with
  `zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c` fetched via
  the hub cache before ranks start. Offline hosts must pre-populate that
  revision in the hub cache (`hf download zai-org/GLM-5.3-Flash
  chat_template.jinja --revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c
  --cache-dir <hub_cache>`).
- **Qualification (`glm-5.3-flash-nvfp4`):** Qualified at TP4 on four SM120 GPUs
  only (text first-token logprobs within vLLM run-to-run spread; GIF/JPEG color
  answers are less reliable than vLLM). TP1, TP2, SM103, and SM121 remain open
  in [docs/TODO.txt](../TODO.txt).
- **SM120/SM121 small-batch KDA decode gate fusion:** On SM120 and SM121
  decode graphs with `heads in (16, 32, 64)` and `tokens <= 4` (covering
  default decode capacities `(4, 2, 1)` across TP4, TP2, and TP1),
  `PreparedGlmKDA` replaces the four separate `b12x.gemm.bf16_gemv` side
  projections and `ConcurrentProjectionChain` with `DecodeGates` (row-tiled
  Triton kernels `_gate_inputs` and `_gate_outputs`) running concurrently on
  the auxiliary stream beside `qkv_proj`. Component-level CUDA parity and
  `CUDAGraph` replay are verified on SM120 and SM121; exported-core
  `ignition export` and live `flare run` A/B qualification behind concurrent
  `qkv_proj` remain open on both architectures in [docs/TODO.txt](../TODO.txt).

## Recipe-specific flags (`Glm53Parameters`)

- `--enable-offload` (`--offload-only`, `--offload-predictor`,
  `--offload-max-concurrency`): unified
  fixed-residency + 3-tier MoE offload export on SM120/SM121.
- `--row-shard-prefill` / `--row-shard-attention`: row-sharded prefill and
  optional sequence-parallel KDA/MLA attention (`--row-shard-attention` requires
  `--row-shard-prefill`).
- `--online-mxfp8`: quantizes eligible BF16 dense MLP, shared-expert, MLA
  attention, and KDA QKV/output projections to MXFP8 during preparation while
  retaining BF16 KDA gate/beta projections, router weights, and target `lm_head`
  in the grouped row-shard layout. When paired with `--speculative-method
  dflash2` on a BF16 DFlash2 checkpoint (such as the pinned
  `incoai/GLM-5.3-Flash-DFlash2` drafter), it also quantizes BF16 DFlash2 linear
  projections (`fc`, `qkv`, `o_proj`, `mlp`, `context_kv`) during
  `DraftWeights.load` while keeping convolution kernels and candidate selector
  tensors in BF16.
- `--draft-head-quantization nvfp4|mxfp8`: independently quantizes the target
  vocabulary head for draft logit projection without altering the target
  `lm_head`.
- `--draft-projection-quantization nvfp4`: quantizes eligible BF16 MTP draft
  projections to NVFP4.
- `--vocabulary-parallel-sampling`: opt-in vocabulary-sharded MTP proposal,
  distributed inclusive top-k/top-p/min-p target filtering, and block rejection
  sampling on single-host SM120 TP2/TP4 with positive learned draft depth.
  Trims full-vocabulary collective and declaration logit storage to request
  concurrency; exported-core Layer-3 qualification and A/B timing remain open
  in [docs/TODO.txt](../TODO.txt).
- `--steering-sidecar PATH`: loads steering directions from a safetensors
  sidecar. Schema v2 supports rank 1..3 orthonormal write bases and scalar or
  per-direction vector `strength` (vector entries at most 2.0). Both read sites
  use `core_parameters.steering_scale` in `[0, 1]`, defaulting to zero.
  - `post_o_proj` (default) reads the reduced attention output using the write
    basis or an optional unnormalized `read_basis` of the same shape.
  - `pre_o_proj` requires `schema_version="2"` and a `read_basis` per steered
    layer. The checkpoint's `block_type` determines the width. KDA reads
    `linear_num_heads * linear_head_dim`
    (8,192) gated BF16 values and MLA reads `num_attention_heads * v_head_dim`
    (16,384) expanded BF16 values. When KDA prefill uses fused MXFP8 encoding,
    the gated norm writes both the encoded projection input and the BF16 values
    for steering. Each head partition subtracts its contribution before the
    existing output reduction. At TP2 and TP4 each
    rank stores its read columns once in a contiguous persistent tensor with
    storage offset zero so all ranks can bind one compiled forward. Row-sharded
    attention uses the full basis for its own rows. Both paths use replicated
    scale metadata. Disabled rows retain the projection output bits. BF16
    rounding before reduction can differ from a single full-width projection.

    `pre_o_proj` is implemented but not qualified for serving. CPU tests check
    rank bindings and projection results, offline tests compile SM120 cubins,
    and single-GPU SM120 CUDA tests (`FLARE_RUN_CUDA_TESTS=1`) cover compiled
    forward reuse, `CUDAGraph` rebinding, cross-rank `pre_o_proj` AOT
    rebinding, and functional dual-emit MXFP8 KDA steering. Multi-GPU TP2/TP4
    reduction checks (`FLARE_RUN_TP_CUDA_TESTS=1`) and Layer-3 qualification
    (`ignition export` and live `flare run` with a full GLM-5.3 checkpoint at
    TP1, TP2 and TP4) remain open in [docs/TODO.txt](../TODO.txt).

  Schema-v2 `post_o_proj` has CPU and component-level SM120 coverage.
  Independent qualification by `@k3wio` on `f80dadc9` passed SM120 TP1 and TP2
  `ignition export` and SM120 TP1 `--enable-offload` native `flare run`;
  `9e13ea1511` changes no steering implementation or test lines relative to
  that revision. Non-offload native serving, TP2 native serving, TP4, SM103,
  SM121, and rebuilding a preparation cache with a second sidecar remain open
  in [docs/TODO.txt](../TODO.txt).
- `--no-context-parallel`, `--no-stream-overlap`, `--native-dense-activations`.

## TrellisMX overlays and qualification

Preparation reads each TrellisMX sidecar once and builds tensors from those
bytes: uniform K4 releases (`trellismx.hf-overlay-release.v1`) check each
sidecar's size and whole-file SHA-256 against the release manifest, while
per-expert releases (`trellismx-p8-per-expert-release.v2`) check the 168-file
byte total and rate-assignment digest against the manifest and verify per-tensor
`sha256_<name>` digests when present in the sidecar safetensors header. Routed
experts run on b12x's in-tree P8 runtime, configured from b12x's declared
GLM-5.3 Flash serving settings without environment-variable switches; each
capacity's plan races compiled launch configurations before capture and declares
the arena every P8 call carves its buffers from.

Qualify a TrellisMX release with every GPU and release test executed and none
skipped:

```sh
CUDA_VISIBLE_DEVICES=<assigned GPU> .venv/bin/python qualify/glm53_trellismx.py --release <release root>
```

The qualification driver inspects `<release root>/trellismx-manifest.json` to
select the v1 (`trellismx.hf-overlay-release.v1`) or v2
(`trellismx-p8-per-expert-release.v2`) release suite alongside
`tests/recipes/test_glm53_bf16_carrier.py`, exporting `FLARE_TRELLISMX_RELEASE`,
`FLARE_RUN_CUDA_TESTS=1`, and (for v2 releases) `FLARE_GLM53_2375_SNAPSHOT`.
Pass `--dflash2-snapshot <dflash2 checkpoint root>` to export
`FLARE_GLM53_DFLASH2_SNAPSHOT` and append
`tests/recipes/test_glm53_dflash2_and_pipelining.py`.

## Prefill context transport race

Context-parallel prefill builds each layer's global latent slab via one of three
transports: **peer pull** (default, reads peer caches directly), **ring byte
gather** (packs 65,536-record windows per rank with fused window counts and
bounded persistent-stride Triton pack/scatter kernels around an 8-CTA b12x
neighbor ring kernel), or **hybrid** (direct peer pull at or below 256 global
positions and windowed ring gather above 256, switched on GPU inside the
captured graph with zero-count ring bypass on short contexts). On single-host
SM120 TP4 with compiled forwards and `--autotune-effort default|audit` (disabled
by `--autotune-effort off`, `--no-compile`, `--no-context-parallel`, other
architectures/TP sizes, or cross-host RoCE), preparation runs `"Tune prefill
context transport"` sharing one tuning race session: when the slab exceeds 256
positions, Stage 1 races peer pull against ring on long contexts (8,191 and
full-slab positions, or the full slab when smaller than 8,191), and if ring
wins, Stage 2 races ring against hybrid on short contexts (5, 64, and 256
positions, including the upper cutoff of the hybrid pull band). Slabs at or
below 256 positions run Stage 1 only over reachable lengths because hybrid has
no distinct ring branch there. Every stage requires exact latent/padding
equality and identical rank selection, and the bound winner is verified against
holdout lengths covering each reachable side of the 256-position cutoff (37 on
the short side and the first untimed long candidate above 256, starting with
`positions // 2 + 3`; logged under `context_compositions`).

- **Tradeoffs and cache:** Ring and hybrid each add a `132 MiB` record window
  per GPU at TP4 (`65,536 * 528 B * 4`). On short contexts (`<= 256`
  positions), hybrid pulls directly over CUDA IPC while emitting zero counts
  for every ring window so `VarlenRingGather` skips staging, PCIe barriers, and
  epoch advancement. Changing `glm-prefill-context` workload lengths and adding
  `glm-prefill-context-short` triggers a one-time re-tune on existing
  preparation caches. Tuning cache keys exclude PCIe wiring; after re-cabling a
  host, clear `<kernel_cache>/b12x/preparation`.
- **Qualification:** Peer pull vs. ring is qualified on single-host 4x RTX PRO
  6000 Blackwell (SM120, all-`NODE` PCIe topology) serving 258,000-token prompts
  on `glm-5.3-flash`. On the same 4x SM120 all-`NODE` topology with a
  `1,048,576`-position slab (`11` target MLA layers per chunk), component-level
  TP4 benchmarks confirm bounded+fused ring (`0.231 ms` vs. `0.663 ms` baseline
  ring, `2.87x` faster and `+0.138 ms` vs. peer pull at 5 positions; `0.301 ms`
  vs. `0.698 ms` baseline ring, `2.32x` faster and `+0.070 ms` vs. peer pull at
  64 positions; `0.965 ms` vs. `1.361 ms`, `1.41x` at 4,096 positions; `1.672 ms`
  vs. `2.066 ms`, `1.24x` at 8,191 positions) and hybrid (`+0.111 ms` at 5 and
  `+0.106 ms` at 64 positions vs. peer pull) both stay within the `0.2 ms`
  short-context budget while tracking full-slab ring latency at `1,048,576`
  positions (`184.4 ms` / `182.1 ms` vs. `178.0 ms` baseline ring and `351.4 ms`
  peer pull). Checkpoint-gated `PreparedGlmMLA` TP4 model-path replay and full
  exported-core prefill replay, along with TP2, PCIe switches, SM121, and
  pre-race core compatibility, remain open in [docs/TODO.txt](../TODO.txt).

## Fused TP AllReduce and non-lagged mHC deferral

In serial non-pipelined decode on single-host PCIe tensor-parallel hosts,
`PreparedGlmLayer` and `PreparedDecoder` fuse the single-channel PCIe Lamport
AllReduce with the downstream non-lagged manifold-constrained hyper-connection
(`PreparedFusedNonLaggedMhcAllReduce` in
`hyperflare_recipes/components/mhc_overlap.py`) and defer each layer's FFN
AllReduce (including MoE `(routed, shared)` addend pairs) into the following
layer's attention hyper-connection via `link_fused_nonlagged_mhc_layers`.
Deferred interior layers omit unused standalone `mlp_reduce` allocations and
align `PreparedGlmMoe` shared-expert schedule tuning with
`combine_output=False`, while the final layer retains standalone `mlp_reduce`.

- **Activation bounds (`NONLAGGED_AR_MHC_TOKEN_BOUNDS`):** Active on SM120
  single-host PCIe topologies for `TP2` (`1..64` tokens per graph) and `TP4`
  (`1..4` tokens per graph) when `b12x.norm.mhc` exposes the non-lagged fused
  AllReduce symbols (`hidden % 32 == 0`, positive `sinkhorn_iters`, BF16
  activations, non-RoCE runtime). Layers with `post_o_proj` attention steering
  remain on standalone `PreparedAllReduce`, `steer_attention`, and
  `PreparedMHC` so steering reads the reduced attention output (while
  `pre_o_proj` steering subtracts per-rank contributions inside attention
  before reduction and stays eligible for `mlp_fused_mhc`). Outside active
  bounds (including prefill, `TP4` graphs with more than 4 rows such as `1x6`
  5-draft verification, pipelined/row-sharded execution, `TP1`, cross-host
  RoCE, SM103, and SM121), execution remains on standalone `PreparedAllReduce`
  plus `PreparedMHC`.
- **Qualification:** Qualified on single-host SM120 RTX PRO 6000 Blackwell
  hosts serving `glm-5.3-flash` (`nvidia/GLM-5.3-Flash-FP4-Local`) across both
  TP4 (`--include-no-mtp --max-concurrency 8 --autotune-effort off`, served at
  decode concurrencies 1, 2, and 4 with `--mtp-draft-tokens 0` and with default
  5-draft MTP) and TP2 (`--no-mtp --max-concurrency 8 --autotune-effort off`,
  decode concurrencies 1, 2, 4, and 8) via `ignition export` and `flare run`
  alongside default-on `DecodeGates` KDA decode gate fusion and
  `ConcurrentSharedExpert` default overlap, passing multi-turn recall and
  tool-call checks with zero server errors. Live `--autotune-effort default`
  `ConcurrentSharedExpert` schedule-tuning races with deferred
  `combine_output=False`, `glm-5.3-flash-nvfp4`, TP2 with MTP speculation
  enabled, and combinations with `--steering-sidecar` remain open in
  [docs/TODO.txt](../TODO.txt). SM103 and SM121 stay on the standalone path
  (`unsupported` for fused non-lagged mHC).
