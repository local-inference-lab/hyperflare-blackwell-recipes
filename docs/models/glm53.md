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

## Recipe-specific flags (`Glm53Parameters`)

- `--enable-offload` (`--offload-only`, `--offload-predictor`,
  `--offload-max-concurrency`): unified
  fixed-residency + 3-tier MoE offload export on SM120/SM121.
- `--row-shard-prefill` / `--row-shard-attention`: row-sharded prefill and
  optional sequence-parallel KDA/MLA attention (`--row-shard-attention` requires
  `--row-shard-prefill`).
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
  - In a steering-only file, `pre_o_proj` requires `schema_version="2"`. Both
    v2 and v3 require a `read_basis` for each `pre_o_proj` steering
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

  Schema v3 Attention-LoRA (`format=flare-runtime-steering-v3`,
  `schema_version=3`) targets any subset of decoder KDA `q_proj`, `k_proj`,
  `v_proj`, `o_proj` and MLA `q_b_proj`, `kv_a_proj_with_mqa`, `o_proj`.
  KDA gates and the MTP draft are outside the adapter. MLA preserves the
  sparse indexer and its shared `q_a_proj` input; `kv_b_proj` is absorbed.
  Supply FP32, FP16 or BF16 factors of rank 1..32 as `layers.L.PROJ.lora_a`
  `[rank, input]` and `layers.L.PROJ.lora_b` `[output, rank]`. PEFT keys
  end in `layers.L.self_attn.PROJ.lora_A.weight` and `lora_B.weight`
  (optional `.default` before `.weight`). Each projection uses one naming
  style. LoRA-only files also accept either v3 field alone, `format=3`,
  `format=pt` or no schema header. Explicit formats and versions must agree.
  If `lora_alpha` is present, the loader multiplies B by `lora_alpha / rank`
  in FP32 before converting both factors to BF16. Set `scale_folded_into_b`
  or `alpha_folded` to `true` to skip that multiplication. Both flags accept
  `true` and `false` case-insensitively and must agree if both are present.

  A single file can also include `layers.L.basis`, `layers.L.strength` and
  `layers.L.read_basis` under the v2 rules. Mixed files require an explicit
  `schema_version=3` or `format=flare-runtime-steering-v3`. The `read_site`
  field applies only to steering. The file's SHA-256 identifies both sets of
  weights. Both use the same per-token `core_parameters.steering_scale`.
  Zero scale preserves projection bits. LoRA updates precede steering:
  `pre_o_proj` reads the unchanged input and corrects each adapted partial,
  while `post_o_proj` reads the reduced result.

  Row owners use full factors and local token scales. At TP2 and TP4, head
  owners use local B rows or `o_proj` A columns with full token scales.
  MLA replicates `kv_a_proj_with_mqa` and adapts `q_b_proj` before query
  absorption on the projection stream. KDA adapters for multiple Q/K/V
  projections share one down projection. Fused MXFP8 prefill also writes
  BF16 gated values when `o_proj` LoRA or `pre_o_proj` needs them.
  Schema v3 has CPU, Triton-interpreter, and single-GPU SM120 CUDA coverage
  (`FLARE_RUN_CUDA_TESTS=1`, including `QueryChain` auxiliary-stream graph
  replay, cross-rank AOT guard rebinding, strided `CUDAGraph` replay, and
  kernel parity/A-B), but is not qualified for serving. Layer-3 exported-core
  and multi-GPU TP qualification remain open in [qualification](../TODO.txt).
- `--no-context-parallel`, `--no-stream-overlap`, `--native-dense-activations`.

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
