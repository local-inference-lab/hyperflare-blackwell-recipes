# Qwen3.5, Qwen3.8, and Qwen4 recipes

Covers `qwen38` (`Qwen3.8-Flash-Next`), `qwen4_35b` (`Qwen4-35B-A3B`),
`qwen38_dense` (`Qwen3.8-27B`), `qwen35_dense` (`Qwen3.5-4B`, `Qwen3.5-2B`),
`qwen35_9b` (`Qwen3.5-9B`), and `qwen35_08b` (`Qwen3.5-0.8B`).
All six support vision (`--image-concurrency` defaults to `min(4, max_concurrency)`;
`--language-model-only` omits vision). `qwen38`, `qwen4_35b`, and `qwen38_dense`
share `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
presence_penalty=0.0)`; `qwen35_dense` and `qwen35_9b` declare the Qwen3.5
model-card defaults (`presence_penalty=1.5`, `temperature` in `[0.6, 1.0]`,
`top_p` in `[0.8, 1.0]`, `top_k` in `[20, 40]`, `presence_penalty` in `[0.0, 2.0]`).

## `qwen38` (`qwen3.8-flash`) and `qwen4_35b` (`qwen4-35b-a3b`, `qwen4-35b-a3b-mxfp8`, `qwen4-35b-a3b-hybrid`)

- **Checkpoints:**
  - `qwen3.8-flash` -> `nvidia/Qwen3.8-Flash-Next-FP4-Local` (95.3 GiB stored /
    68.5 GiB device, TP1/2/4, 262,144-token context, 64-token pages).
  - `qwen4-35b-a3b` -> `local-inference-lab/Qwen4-35B-A3B-NVFP4` (42.5 GiB
    stored / 23.4 GiB device, TP1/2/4, 1,048,576-token context, 64-token pages):
    calibrated NVFP4 routed experts, MXFP8 GDN/QSA projections, calibrated FP8
    KV scales, BF16 MTP/vision/shared experts, and `FP8_E4M3_GLOBAL` PLE table
    (19.1 GiB on disk).
  - `qwen4-35b-a3b-mxfp8` -> `eidonix/Qwen4-35B-A3B-MXFP8` (56.6 GiB stored /
    37.5 GiB device, SM120/SM121 only): all 40 routed MoE layers and layers 4–39
    dense projections in MXFP8, BF16 layers 0–3 dense projections and QSA
    indexers, calibrated FP8 KV scales, and `FP8_E4M3_GLOBAL` PLE table.
  - `qwen4-35b-a3b-hybrid` -> `eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid`
    (38.4 GiB stored / 27.7 GiB device, SM120/SM121 only): 12 routed MoE layers
    (`1,4,5,6,8,10–16`) in MXFP8, 28 routed MoE layers in calibrated NVFP4,
    layers 4–39 dense projections in MXFP8, BF16 layers 0–3 dense projections
    and QSA indexers, calibrated FP8 KV scales, and `NVFP4_E4M3_GLOBAL` PLE
    table.
  - Single-GPU DGX Spark (SM121) export examples (re-verification against
    current main dependencies is pending; TP2/TP4, SM120, and SM103 are not yet
    hardware-validated):
    `ignition export qwen4-35b-a3b-mxfp8 --gpus 0 --max-concurrency 4 --prefill-chunk-size 2048 --mtp-expert-quantization nvfp4`
    and
    `ignition export qwen4-35b-a3b-hybrid --gpus 0 --max-concurrency 4 --prefill-chunk-size 2048 --force-moe-decode-a16 --mtp-expert-quantization nvfp4`.
- **Precision and PLE tables:** FP8 E4M3 KV pages with BF16 QSA selector keys.
  Checkpoints may store `lm_head` in BF16 or checkpoint-native MXFP8
  (`quant_algo: "MXFP8"` with `group_size: 32` or `weight_block_size: [1, 32]`);
  native MXFP8 vocabulary heads are
  loaded directly and shared across target decoding, prompt logprobs, prefix
  resume, MTP (without synthesizing an NVFP4 draft head), and DFlash2 by
  default. With `--draft-head-quantization nvfp4`, preparation derives a
  separate NVFP4 proposal head from BF16 or native MXFP8 `lm_head` weights
  (keeping the target head for verification); `--draft-head-quantization mxfp8`
  requires a BF16 checkpoint `lm_head`.
  Qwen PLE n-gram tables (26.8 GiB for Flash Next) store once in the core and
  deliver indirectly into GPU row buffers before layer 1; Helios reads from disk
  by default (sharing reader and row cache across local GPUs) or from host RAM
  with `flare run --embedding-table-storage ram`. Each vision feature slot holds
  16,384 BF16 vectors of width 2,560 (`80 MiB` per rank; `320 MiB` for 4 slots).
- **Speculation:** Default MTP uses 5 drafts, a 128-token target capacity and a
  budget of 64 packed graphs excluding width-one graphs. Offload-only export
  defaults to 4 requests and 8 target tokens. Without an explicit graph budget,
  offload uses rectangular verification at concurrency 4 or below and the
  canonical packed catalog above 4. `--speculative-method dflash2` selects
  `incoai/Qwen3.8-Flash-Next-DFlash2@a22a1744` (8-token block, up to 7 drafts,
  taps averaged hyperconnection layers 5/15/25/35/45, five 2,048-token draft
  rings); rejects `--mixed-prefill` and YaRN contexts `> 262,144`.
  `--online-mxfp8` and `--draft-head-quantization nvfp4|mxfp8` require
  DFlash2 or Qwen4 Tether. `--mtp-expert-quantization nvfp4` requires
  `--speculative-method mtp`. `--online-mxfp8` defaults to
  `--online-mxfp8-scope draft` (converting eligible BF16 DFlash2 draft
  projections while leaving target and `lm_head` weights at checkpoint
  precision); pass `--online-mxfp8-scope all` to also convert eligible BF16
  target projections (`in_proj_b`/`in_proj_a` packed into `in_proj_qkvzba` with
  32-row alignment padding, `indexer.index_qk_proj`, `shared_expert`
  `gate_up`/`down_proj`, and `lm_head`; `lm_head` uses `activation_mode="auto"`
  so b12x may select A16 or quantized activations automatically unless
  `--native-dense-activations` forces quantized W8A8, and `shared_expert`
  `down_proj` can also use fused MXFP8 activation quantization from 29 rows on
  eligible shapes; replicated row-shard copies for `shared_expert` and
  `in_proj_ba` remain SM120-only). Independently of
  `--online-mxfp8`, BF16 MoE `gate.weight` and `shared_expert_gate.weight` pack
  with 15 zero pad rows into one `[E + 16, H]` `router_and_gate` projection per
  layer.
- **Recipe-specific options (`Qwen38Parameters`):**
  - `--mixed-prefill`: captures mixed prompt/decode graphs (disabled by default;
    incompatible with `--force-moe-decode-a16`, `--enable-offload`, and
    `dflash2`).
  - `--force-moe-decode-a16`: packs NVFP4 target routed experts as W4A16 for
    decode/verification while enabling calibrated A4 prefill (`a4_prefill`) by
    default; requires SM120/SM121, rank-local intermediate width divisible by
    64 (TP1/2), and at least one NVFP4 routed-expert layer (all-MXFP8
    checkpoints fail closed; hybrid checkpoints keep MXFP8 routed layers on
    A8). ModelOpt checkpoints declaring `W4A16_NVFP4` on target routed experts
    remain W4A16 (`a16`) on both decode and prefill by default even when
    calibrated `.input_scale` tensors are present, and MTP experts remain
    `a16`. Passing `--force-moe-decode-a16` (optionally with
    `--moe-prefill-activation a4` or `a4-2term`) on those calibrated
    `W4A16_NVFP4` checkpoints keeps W4A16 decode while opting target
    routed-expert prefill into calibrated A4.
  - `--moe-prefill-activation {a4,a4-2term,a16}`: selects the routed-expert
    prefill activation precision when `--force-moe-decode-a16` is enabled
    (`a4` = single-term NVFP4, `a4-2term` = two-term residual NVFP4,
    `a16` = BF16 W4A16 across both prefill and decode).
  - `--force-dense-a16`: keeps BF16 activations (W8A16) for dense MXFP8
    attention, GDN, shared-expert, and target vocabulary head projections across
    all row counts, disabling fused MXFP8 activation-encoding shortcuts;
    requires SM120/SM121 and rejects `--native-dense-activations`.
  - `--expert-scale-compression csf`: losslessly compresses NVFP4 routed-expert
    scales on SM120/SM121 with shared per-rank scratch. Works alongside
    `--enable-offload` (including with `--force-moe-decode-a16`) by keeping
    compressed CSF scales resident in VRAM and offloading 2-tensor FP4 expert
    slabs (using zero-copy direct-pool kernels on W4A4 paths when rank-local
    intermediate width is divisible by 128 and staged per-layer CSF scale
    expansion otherwise).
  - `--enable-offload` (`--offload-only`, `--offload-predictor`,
    `--offload-max-concurrency`): exports a unified fixed-residency + 3-tier
    MoE offload core on SM120/SM121; requires uniform routed-expert quantization
    across decoder layers (hybrid NVFP4/MXFP8 checkpoints fail closed before
    loading). Unified exports strip resident `--max-concurrency`,
    `--speculative-token-capacity`, and `--speculative-graph-budget` for offload
    (`-pool`) children, clamping them to the offload default (`4`) unless
    `--offload-max-concurrency N|TP:N,...` sets a scalar or per-TP concurrency.
  - `--shard-hyperconnections`: partitions the 320-wide hyperconnection
    bottleneck across TP2/TP4 (rounds partial gate logits to BF16 before
    reduction, changing rounding vs replicated default; incompatible with
    `--steering-sidecar`).
  - `--steering-sidecar PATH`: loads a safetensors file for attention-output
    steering. Set `core_parameters.steering_scale` per request in `[0, 1]`.
    Zero leaves the output unchanged. On standalone decode and speculative
    verification PDL hyperconnection paths, `CombineNormMlpPdl` (when prepared
    with `steer_rank in (1, 2, 3)`) fuses rank-1..3 orthogonal or oblique
    steering into the residual-combine and grouped-RMSNorm kernel without an
    extra steering kernel launch.
    Isolated `qwen4-35b-a3b` `--language-model-only` SM120 TP1 export and live
    `flare run` serving with a 15-layer rank-2 oblique schema-v2 sidecar are
    verified across `steering_scale` `0.0`, `0.5`, `1.0`, mixed concurrent
    batches, and `0.0 -> 1.0 -> 0.0` prefix-cache isolation; full multimodal
    export, `qwen3.8-flash`, TP2/TP4, SM121/SM103, rank-3 vector-strength, and
    `--reuse-weights` sidecar-replacement checks remain open in
    [docs/TODO.txt](../TODO.txt).
- **YaRN context scaling (`qwen3.8-flash`):** Copy or link the snapshot into a
  local directory and add `"rope_type": "yarn"`, `"factor"` (up to `4.0` for
  `1,048,576` tokens, 64-aligned), and `"original_max_position_embeddings":
  262144` under `text_config.rope_parameters` (`mrope_interleaved: true`,
  `mrope_section: [11, 11, 10]`, `rope_theta: 10000000`,
  `partial_rotary_factor: 0.25`). YaRN frequencies are static across all prompt
  lengths; planning rejects YaRN on SM103 and rejects DFlash2 above 262,144
  tokens.
- **RoCE overlap note:** Single-host PCIe paths overlap QSA index
  projection/selection with QKV/norm/RoPE/KV-write; multi-host RoCE TP2 and TP4
  run group-split sharded QSA serially on the single captured stream.
- **Opt-in target vocabulary head quantization:** `--target-head-quantization mxfp8`
  converts a BF16 `lm_head` to block-scaled MXFP8 while loading without enabling
  full `--online-mxfp8 --online-mxfp8-scope all`, saving 595,968,000 bytes
  divided by `world_size` on `qwen3.8-flash` and 476,774,400 bytes divided by
  `world_size` on `qwen4-35b-a3b` (E4M3 values plus row-major and MMA-swizzled
  UE8M0 scales). Checkpoints whose `lm_head` is already checkpoint-native MXFP8
  reject `--target-head-quantization`. Target projections and shared DFlash2
  heads without `--draft-head-quantization` use `activation_mode="auto"`, while
  classic MTP continues drafting through its NVFP4 proposal head at `"a16"` and
  uses the MXFP8 target head for verification; a separate
  `--draft-head-quantization` head retains A16 execution and is reused when both
  flags select `mxfp8`. Pre-`#211` end-to-end GPU qualification covered
  `qwen3.8-flash` with DFlash2 on SM121; post-`#211` SM121 end-to-end
  export/serving re-verification and remaining targets (`qwen4-35b-a3b`, classic
  MTP, `--prompt-logprobs`, SM120/SM103) are tracked in
  [docs/TODO.txt](../TODO.txt).
- **Qualification:** `qwen3.8-flash` is qualified end to end at TP1 and TP2
  (including SM121 GB10 `M=33..64` PDL decode hyperconnections —
  `DownDsmem16Pdl` and widened `GateNoSyncPdl` — at `M=48` and `M=64` on TP2
  DFlash2 exported cores; discrete SM120/SM103 non-regression remains open in
  [docs/TODO.txt](../TODO.txt));
  prior GB10 verification of `qwen4-35b-a3b` SM121 TP1 default-on fused PLE +
  packed `router_and_gate` and opt-in `--speculative-method dflash2
  --online-mxfp8 --online-mxfp8-scope all` exported-core serving +
  `--reuse-weights` reload covered the earlier local
  `/data/models/Qwen4-35B-A3B-NVFP4` snapshot (re-verification against the
  pinned `local-inference-lab/Qwen4-35B-A3B-NVFP4@42496ec4` Hub checkpoint is
  pending alongside `qwen4-35b-a3b-mxfp8` and `qwen4-35b-a3b-hybrid`); TP4,
  `qwen4-35b-a3b` RoCE sharded QSA, SM120 TP2 A4 prefill, and checkpoint-native
  MXFP8 `lm_head` GPU export and serving remain open in
  [docs/TODO.txt](../TODO.txt).

### Attention-output steering

Set `schema_version` to `"2"` in the safetensors metadata. For each selected
layer `i`, supply `layers.i.basis` as an FP32 or BF16 matrix of shape `[R, H]`.
`R` is 1, 2, or 3. `H` is 2,560 for Qwen3.8 Flash Next and 2,048 for
Qwen4-35B-A3B. Nonzero rows must be orthonormal. `layers.i.strength` is an
FP32 scalar or an FP32 vector of length `R`, with each value in `[0, 2]`.
At least one nonzero direction must have positive strength.

The decoder reads the reduced attention output (`read_site="post_o_proj"`).
By default it measures each component along the corresponding write direction.
For oblique steering, provide `layers.i.read_basis` of the same shape in FP32
or BF16. The decoder uses those rows without normalization, then subtracts
components along `basis` weighted by strength and request scale. Preparation
rejects `read_site="pre_o_proj"`.

Schema v1 retains rank 2, a nonnegative finite scalar without an upper bound,
and no separate read basis. Without a version or format tag, a file matching
that layout in every layer uses v1 rules. Replacing the sidecar at the same
path changes the target weight identity for `--reuse-weights`.

### Qwen4 Tether on one GPU

`--speculative-method tether` selects a parallel drafter for Qwen4-35B-A3B.
It reads target attention pages and gated delta network state at the layers
specified by the checkpoint. Each request retains the last accepted target
residual. Tether has no draft KV ring. The drafter weights, proposal scratch
and optional head still consume memory.

For a cached prefix of length `n`, training pairs the residual at `n - 1`
with the pending token at `n`. Draft query `s` rotates at `n - 1 + s`, plus the
request's rotary offset. Verification starts at `n`. The target tokenizer
assigns IDs 0 through 248,076, including its added tokens. The checkpoint
pads the embedding and head to 248,320 rows. Tether excludes the unassigned
rows 248,077 through 248,319 from proposals and successor scores.

Pass a local directory containing `config.json` and `model.safetensors` with
`--draft-checkpoint`. The default projection format is BF16. Select either
`--draft-projection-quantization nvfp4` or `--online-mxfp8` to convert eligible
draft projections. NVFP4 projections without an activation scale use BF16
activations even with `--native-dense-activations`. Quantizing the drafter
can change its proposals. The optional `--draft-head-quantization nvfp4` builds a
separate proposal head from BF16 or checkpoint-native MXFP8. The target
keeps its verification head. `--tether-ple` enables the trained n-gram
projection and a second embedding request channel over the target table.
Helios requires both channels to hold the largest graph. A Tether draft
publishes one lookup per request and marks the remaining tokens in the
graph inactive. Prefill and width-one decode mark the entire graph inactive
on that channel. Both channels signal completion on every graph that uses
the table.

For the [Tether v4 checkpoint](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether)
and a local Qwen4-35B-A3B NVFP4 target snapshot in `TARGET`, run

```bash
hf download Avifenesh/Qwen4-35B-A3B-Tether config.json model.safetensors \
  --revision c394ae253056d411d9d504c40720f21747ad2074 --local-dir ./tether
ignition export "$TARGET" --gpus 0 --max-concurrency 2 --prefill-chunk-size 256 \
  --speculative-method tether --draft-checkpoint ./tether --mtp-draft-tokens 7 \
  --tether-ple --draft-head-quantization nvfp4 \
  --autotune-effort off
```

Tether requires TP1 and separate prefill graphs. The checkpoint determines
the maximum block width. The example targets SM121 with seven proposals and
up to two active requests. Existing MTP and DFlash2 exports keep their defaults.

## `qwen38_dense` (`qwen3.8-27b`, `qwen3.8-27b-qad`)

- **Checkpoints (TP1, 262,144-token context, 128-token pages):**
  - `qwen3.8-27b`: `nvidia/Qwen3.8-27B-NVFP4` (20.4 GiB stored / 22.4 GiB
    device) — tensor-scaled FP8 attention, NVFP4 MLP and vocabulary head.
  - `qwen3.8-27b-qad`: `local-inference-lab/Qwen3.8-27B-NVFP4-QAD` (23.8 GiB
    stored / 25.9 GiB device) — NVFP4 MLPs, MXFP8 GDN projections, BF16
    attention/vocabulary head, FP32 norms. `--online-mxfp8` converts eligible
    BF16 target/DFlash2 projections; `--draft-head-quantization nvfp4|mxfp8`
    builds a separate proposal head while retaining the BF16 target head.
- **Target KV storage:** FP8 by default. `--kv-cache-dtype nvfp4` stores each
  block of 16 channels in eight data bytes and one scale byte. A 128-token
  page and its saved partial page each use 2,359,296 bytes instead of
  4,194,304. Recurrent state and DFlash2 draft rings retain their precision.
  Planning and preparation restrict NVFP4 to SM120 and SM121: qualification of
  the 256-channel writer, BF16 query path and separate output gate is specific
  to each GPU architecture. Preparation checks both b12x readers before
  loading weights. Synthetic 256-channel compiled attention transitions are
  verified on SM121; neither full checkpoint is GPU-qualified with NVFP4 target
  KV; see [docs/TODO.txt](../TODO.txt).
- **Speculation (`incoai/Qwen3.8-27B-DFlash2`):** BF16 draft tapping target
  layers 5/19/33/47/61 before final norm, sharing target embedding/head;
  defaults to 7 drafts (max 15 via `--mtp-draft-tokens`), 128 physical target
  rows, 64-graph budget, and five 2,048-token FP8 draft KV rings per
  continuation. Pass `--draft-checkpoint PATH` to supply a local DFlash2
  directory (`config.json` and `model.safetensors`, validated against the
  pinned 27B DFlash2 profile) instead of fetching the pinned Hub revision.
  Supports `ignition bench qwen3.8-27b` (and `--prefill`),
  opt-in `--packed-prefill` (with or without DFlash2), and opt-in width-1
  `--mixed-prefill` (text or vision; requires `--no-mtp` because DFlash2 needs
  separate prefill and verification graphs).
- **Vision & 32 GiB GPU budgeting:** Captures 256/1,024/4,096/16,384-patch
  graphs into `160 MiB`/slot BF16 feature buffers (image token `248056`, video
  token `248057`; 3-axis `[11, 11, 10]` interleaved mRoPE offsets stored in
  continuation rows).
  The default 4-slot DFlash2 image plan exceeds 31 GiB free on a 32 GiB RTX 5090;
  use `--image-concurrency 1 --max-concurrency 4 --prefill-chunk-size 2048` on
  32 GiB GPUs, or `--language-model-only` for text-only cores (no image
  frontend or 3-axis positions; rejected with `--image-concurrency` or on
  `ignition bench`).
- **Qualification:** `qwen3.8-27b` image + DFlash2 export and serving are
  qualified on GB10 (SM121) and RTX 5090 (SM120, 1 image slot / concurrency 4 /
  chunk 2048). `qwen3.8-27b-qad` image qualification and biased BF16 vision
  projections on SM103 are tracked in [docs/TODO.txt](../TODO.txt).

## `qwen35_dense` (`qwen3.5-4b`, `qwen3.5-2b`), `qwen35_9b` (`qwen3.5-9b`), and dense replacement checkpoints

`qwen35_dense` and `qwen35_9b` share the single-GPU preparation, decoder,
vision, and chat-template machinery of `qwen38_dense` while declaring the
Qwen3.5 model-card sampling defaults (`temperature=1.0` in `[0.6, 1.0]`,
`top_p=0.95` in `[0.8, 1.0]`, `top_k=20` in `[20, 40]`, `min_p=0.0`,
`presence_penalty=1.5` in `[0.0, 2.0]`, `repetition_penalty=1.0`,
`frequency_penalty=0.0`). `qwen35_dense` (`qwen3.5-4b`, `qwen3.5-2b`) declares
`speculation=None` (prefill-only `ignition bench`); `qwen35_9b` (`qwen3.5-9b`)
enables full-attention MMFlash speculative decoding (`--speculative-method
dflash`, default 15 drafts, decode and `--prefill` `ignition bench`).

- **Checkpoints (TP1, 262,144-token context, 128-token pages):**
  - `qwen3.5-2b` (`qwen35_dense`): `Qwen/Qwen3.5-2B` (4.24 GiB stored / 3.51 GiB
    language-model device bytes, 24 layers: 18 GDN layers with 16 key heads /
    16 value heads / 6,144 convolution channels + 6 full attention layers with
    8 query heads / 2 KV heads / `head_dim=256`, hidden width 2,048, MLP
    intermediate width 6,144). Declares `tie_word_embeddings=true` and omits
    `lm_head.weight`; the vocabulary head aliases `embed_tokens.weight` directly
    in BF16 with zero duplicate weight storage and a declared rebuild alias
    (`head` -> `embedding.weight`). Vision tower geometry is 1,024 width, 24
    blocks, 16 heads (`head_dim=64`), 4,096 MLP width (`632.1 MiB` weights,
    `64 MiB`/slot features).
  - `qwen3.5-4b` (`qwen35_dense`): `Qwen/Qwen3.5-4B` (8.7 GiB stored / 7.8 GiB
    language-model device bytes, 32 layers: 24 GDN layers with 16 key heads /
    32 value heads / 8,192 convolution channels + 8 full attention layers with
    16 query heads / 4 KV heads / `head_dim=256`, hidden width 2,560, MLP
    intermediate width 9,216). Declares `tie_word_embeddings=true` and omits
    `lm_head.weight`; the vocabulary head aliases `embed_tokens.weight` directly
    in BF16 with zero duplicate weight storage and a declared rebuild alias
    (`head` -> `embedding.weight`). Vision tower geometry is 1,024 width, 24
    blocks, 16 heads (`head_dim=64`), 4,096 MLP width (`636.1 MiB` weights,
    `80 MiB`/slot features). Speculative decoding remains disabled by default
    until `Qwen3.5-4B` MMFlash GPU qualification completes (tracked in
    [docs/TODO.txt](../TODO.txt)).
  - `qwen3.5-9b` (`qwen35_9b`): `Qwen/Qwen3.5-9B` (18.0 GiB stored / 16.7 GiB
    language-model device bytes + 2.03 GiB MMFlash draft, 32 layers: 24 GDN
    layers with 16 key heads / 32 value heads / 8,192 convolution channels + 8
    full attention layers with 16 query heads / 4 KV heads / `head_dim=256`,
    hidden width 4,096, MLP intermediate width 12,288). Declares top-level
    `tie_word_embeddings=false` (omitted inside `text_config`) with an untied
    BF16 `lm_head.weight`. Vision tower geometry is 1,152 width, 27 blocks, 16
    heads (`head_dim=72`), 4,304 MLP width (`869.8 MiB` weights, `128 MiB`/slot
    features).
- **MMFlash speculation (`qwen35_9b` and local 9B replacements):**
  `FSCCS/Qwen3.5-9B-MMFlash@d41c2801` (`DFlashDraftModel`, Apache-2.0) is a
  5-layer full-attention BF16 Qwen3-architecture draft tapping target layers
  1/8/15/22/29 before final norm, sharing the target embedding and vocabulary
  head (`--draft-head-quantization mxfp8|nvfp4` optionally prepares a separate
  quantized proposal head while keeping the BF16 target head; `--online-mxfp8`
  converts eligible BF16 target and draft linear projections). Defaults to 15
  draft tokens (`block_size=16`), 128 physical target rows, 64-graph budget,
  and 10 paged FP8 draft KV planes (`draft0..draft4` key/value,
  `1,310,720` B/page in addition to the 8 full-attention target layers). Pass
  `--draft-checkpoint PATH` to use a local directory containing `config.json`
  and `model.safetensors` validated against the pinned 9B MMFlash profile; omit
  `--draft-checkpoint` to fetch the pinned Hub revision automatically. Supports
  `--packed-prefill`, `--no-mtp`, `--include-no-mtp`, `--mixed-prefill` (with
  `--no-mtp`), and decode or `--prefill` `ignition bench`.
- **Precision, vision, and chat templates:** Plain BF16 checkpoints without a
  `quantization_config` load directly for both text and vision; `--online-mxfp8`
  converts eligible BF16 linear projections while retaining BF16 embeddings and
  vocabulary heads. Vision validation accepts `vision_config.model_type` of
  `qwen3_5_vision` or `qwen3_5` for the supported 12-block (`768/12/3072`),
  24-block (`1024/16/4096`), and 27-block (`1152/16/4304`) towers.
  Chat-template annotation dispatches by exact source SHA-256 against the
  Qwen3.8 patch (`qwen38/assets/chat_template.patch.json`), the Qwen3.5 4B/9B
  patch (`qwen38_dense/assets/chat_template.qwen35.patch.json`), and the
  Qwen3.5 0.8B/2B patch (`qwen38_dense/assets/chat_template.qwen35_08b.patch.json`),
  failing closed on any unmatched template digest.
- **Unregistered replacement routing:** Pinned aliases `qwen3.5-2b` and
  `qwen3.5-4b`, their bare repository IDs, and their pinned revisions resolve
  through `qwen35_dense`; `qwen3.5-9b`, `Qwen/Qwen3.5-9B`, and its pinned
  revision resolve through `qwen35_9b`. Unpinned `@<revision>` references,
  other unregistered `Qwen3_5ForConditionalGeneration` Hub repositories, and
  local directories resolve through `qwen38_dense` while routing canonical
  2B/4B/9B geometries to `QWEN35_DENSE_RECIPE.sampling_defaults` and canonical
  0.8B geometry to `QWEN35_08B_RECIPE.sampling_defaults`;
  `inspect_replacement` reads `config.json` to derive exact continuation-row and
  KV-page costs, conservative `stored_bytes - tower_bytes` language-model byte
  budgets (retaining unconsumed checkpoint tensors such as `mtp.*`), vision
  budgets, context limit, vision support, and draft eligibility. Canonical 27B
  replacements enable DFlash2 (`method="dflash2"`), canonical 9B replacements
  enable MMFlash DFlash (`method="dflash"`, `draft_tokens=15`), and other
  non-27B/non-9B replacements (including local 4B, 2B, and 0.8B directories)
  disable speculation when speculation flags are omitted and reject explicit
  speculation flags fail-closed.
- **Qualification:** On SM120 (RTX PRO 5000 72GB, TP1), `qwen3.5-4b`,
  `qwen3.5-9b` (non-speculative), and unregistered 4B replacement directories
  pass CUDA vision/decoder parity tests, `ignition export`, and native
  `flare run --verify-weights` text, thinking, and image serving across BF16
  and `--online-mxfp8` (both `--language-model-only` and vision-enabled,
  including default autotune effort on `qwen3.5-4b` BF16 and
  `qwen3.5-9b --online-mxfp8`). On SM120 (RTX PRO 6000 Blackwell, TP1):
  - `qwen3.5-2b` and local `Qwen/Qwen3.5-2B` replacement exports pass BF16
    `ignition export` (50/50 graphs, `--max-concurrency 32 --image-concurrency 8`)
    and native `flare run --verify-weights` text and image OCR serving.
  - `qwen3.5-9b` MMFlash (`FSCCS/Qwen3.5-9B-MMFlash@d41c2801`) passes Layer 2
    CUDA graph parity tests (`tests/recipes/test_qwen38_dense_mmflash_cuda.py`:
    `PreparedDFlashContext`, noncausal `DFlashAttention`/`PreparedDFlashDraft`
    across BF16, `--online-mxfp8`, quantized draft heads, and 9B/4B geometries,
    and `PreparedStateTransfer` for paged `draft0..draft4` planes), plus
    `ignition export` (54/54 graphs, non-default export config
    `--max-concurrency 2 --image-concurrency 1 --speculative-token-capacity 32
    --speculative-graph-budget 8 --include-no-mtp`) and native `flare-0.7.9`
    text and image+text serving (`523.5 tok/s` vs `107.1 tok/s` AR baseline,
    `4.89x`, `6.97` mean accepted tokens/round). Default-capacity SM120
    `qwen3.5-9b` MMFlash export, `qwen3.5-4b` MMFlash qualification, and
    SM121/SM103 qualification are tracked in [docs/TODO.txt](../TODO.txt).

## `qwen35_08b` (`qwen3.5-0.8b`)

- **Checkpoint (TP1, 262,144-token context, 128-token pages):**
  - `qwen3.5-0.8b`: `Qwen/Qwen3.5-0.8B` (unquantized BF16, 1.63 GiB stored /
    1.40 GiB language-model device, `tie_word_embeddings=true` aliasing
    `lm_head` onto `embed_tokens.weight`). Uses 24 layers (`18` linear
    attention with `16` key / `16` value GDN heads, `1:1` head ratio; `6` full
    attention with `8` Q / `2` KV `head_dim=256` heads) and `speculation=None`.
- **Vision:** Uses the shared `qwen38/vision.py` encoder parameterized by
  `vision_config` (`hidden_size=768`, `num_heads=12`, `intermediate_size=3072`,
  `depth=12`, `out_hidden_size=1024`, `201,185,792` B tower, `32 MiB`/slot).
- **Qualification:** Full text + vision core export and native `flare run`
  serving smoke checks passed on GB10 (SM121) using
  `local-inference-lab/flashinfer#570` (`b12x` 1:1 scalar-GDN). SM120/SM103
  exports, full numerical qualification, and upstream template-fixture wiring
  are tracked in [docs/TODO.txt](../TODO.txt).
