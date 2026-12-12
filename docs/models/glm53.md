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

- `--enable-offload` (`--offload-only`, `--offload-predictor`): unified
  fixed-residency + 3-tier MoE offload export on SM120/SM121.
- `--row-shard-prefill` / `--row-shard-attention`: row-sharded prefill and
  optional sequence-parallel KDA/MLA attention (`--row-shard-attention` requires
  `--row-shard-prefill`).
- `--draft-projection-quantization nvfp4`: quantizes eligible BF16 MTP draft
  projections to NVFP4.
- `--no-context-parallel`, `--no-stream-overlap`, `--native-dense-activations`.

## Prefill context transport race

Context-parallel prefill builds each layer's global latent slab via either
**peer pull** (default, reads peer caches directly) or **ring byte gather**
(packs 65,536-record windows per rank via an 8-CTA b12x neighbor ring kernel).
On single-host SM120 TP4 with compiled forwards and `--autotune-effort
default|audit` (disabled by `--autotune-effort off`, `--no-compile`,
`--no-context-parallel`, other architectures/TP sizes, or cross-host RoCE),
preparation runs `"Tune prefill context transport"`, comparing mean latency over
5, 8,191, and full-slab positions (requiring exact latent/padding equality and
identical rank selection; logged under `context_compositions`).

- **Tradeoffs and cache:** The ring adds a `132 MiB` record window per GPU at
  TP4 (`65,536 * 528 B * 4`) and executes every slab window regardless of
  context length, making very short prompts slower than peer pull. Tuning cache
  keys exclude PCIe wiring; after re-cabling a host, clear
  `<kernel_cache>/b12x/preparation`.
- **Qualification:** Qualified on single-host 4× RTX PRO 6000 Blackwell (SM120,
  all-`NODE` PCIe topology) serving 258,000-token prompts on `glm-5.3-flash`.
  TP2, PCIe switches, SM121, and pre-race core compatibility remain open in
  [docs/TODO.txt](../TODO.txt).

## Fused TP AllReduce and non-lagged mHC deferral

In serial non-pipelined decode on single-host PCIe tensor-parallel hosts,
`PreparedGlmLayer` and `PreparedDecoder` fuse the single-channel PCIe Lamport
AllReduce with the downstream non-lagged manifold-constrained hyper-connection
(`PreparedFusedNonLaggedMhcAllReduce` in
`hyperflare_recipes/components/mhc_overlap.py`) and defer each layer's FFN
AllReduce (including MoE `(routed, shared)` addend pairs) into the following
layer's attention hyper-connection via `link_fused_nonlagged_mhc_layers`.
Deferred interior layers omit unused standalone `mlp_reduce` allocations while
the final layer retains standalone `mlp_reduce`.

- **Activation bounds (`NONLAGGED_AR_MHC_TOKEN_BOUNDS`):** Active on SM120
  single-host PCIe topologies for `TP2` (`1..64` tokens per graph) and `TP4`
  (`1..4` tokens per graph) when `b12x.norm.mhc` exposes the non-lagged fused
  AllReduce symbols (`hidden % 32 == 0`, positive `sinkhorn_iters`, BF16
  activations, non-RoCE runtime). Outside those bounds (including prefill,
  `TP4` graphs with more than 4 rows such as `1x6` 5-draft verification,
  pipelined/row-sharded execution, `TP1`, cross-host RoCE, SM103, and SM121),
  execution remains on standalone `PreparedAllReduce` plus `PreparedMHC`.
- **Qualification:** Qualified on single-host SM120 RTX PRO 6000 Blackwell
  hosts serving `glm-5.3-flash` (`nvidia/GLM-5.3-Flash-FP4-Local`) across both
  TP4 (`decode` concurrencies 1, 2, and 4 with `--mtp-draft-tokens 0`, plus
  default 5-draft MTP) and TP2 (`--no-mtp --max-concurrency 8`, concurrencies
  1, 2, 4, and 8) via `ignition export` and `flare run` with multi-turn and
  tool-call parity and zero server errors. SM103 and SM121 stay on the
  standalone path (`unsupported` for fused non-lagged mHC).
