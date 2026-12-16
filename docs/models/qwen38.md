# Qwen3.8 and Qwen4 recipes

Covers `qwen38` (`Qwen3.8-Flash-Next`), `qwen4_35b` (`Qwen4-35B-A3B`), and
`qwen38_dense` (`Qwen3.8-27B`). All three share `SamplingDefaults(temperature=1.0,
top_p=0.95, top_k=20, min_p=0.0)` and vision support (`--image-concurrency`
defaults to `min(4, max_concurrency)`; `--language-model-only` omits vision).

## `qwen38` (`qwen3.8-flash`) and `qwen4_35b` (`qwen4-35b-a3b`)

- **Checkpoints:** `qwen3.8-flash` -> `nvidia/Qwen3.8-Flash-Next-FP4-Local`
  (95.3 GiB stored / 68.5 GiB device, TP1/2/4, 262,144-token context, 64-token
  pages); `qwen4-35b-a3b` -> local `/data/models/Qwen4-35B-A3B-NVFP4` (32.6 GiB
  stored / 21.9 GiB device, TP1/2/4, 1,048,576-token context, 64-token pages).
- **Precision and PLE tables:** FP8 E4M3 KV pages with BF16 QSA selector keys.
  Checkpoints may store `lm_head` in BF16 or checkpoint-native MXFP8
  (`quant_algo: "MXFP8"` with `group_size: 32` or `weight_block_size: [1, 32]`);
  native MXFP8 vocabulary heads are
  loaded directly and shared across target decoding, prompt logprobs, prefix
  resume, MTP (without synthesizing an NVFP4 draft head), and DFlash2
  (DFlash2 draft head conversion requires BF16 checkpoint `lm_head`).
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
  - `--packed-prefill` lets TP1 serve the final 1–128 tokens of several
    text prompts in one graph. It defaults to off. The chunk must fit the
    full batch at 128 tokens per request. Concurrency 2 or 3 uses a batch
    of 2. At concurrency 64 with a 4,096-token chunk, the catalog adds
    batches of 4, 8 and 16. Qwen omits the shared 16-request shape
    with 1,024 token slots because 16 full rows need 2,048 slots.
    The CLI rejects settings that fit no batch.
    - MTP can stay enabled. `--include-no-mtp` also prepares packed
      graphs without speculation.
    - Image and prompt-logprob requests use singleton graphs in the same
      catalog. Packed graphs take rotary positions when the image frontend
      is present and omit image feature slots and indices.
    - Every live row needs a distinct running slot, a matching generation,
      no pending sample and enough context for its segment. An invalid row
      rejects the batch before any prefix advances. All running requests
      in the batch whose generations match receive error 32, including
      otherwise valid rows. A stale generation leaves the replacement
      request untouched. If every generation is stale, no slot gets an error.
    - GB10 qualification on Qwen4-35B-A3B NVFP4 covers native serving
      with four concurrent requests, a 512-token chunk and one image slot.
      The same exported core served packed text alongside image prompts
      with one MTP draft token and with MTP disabled. Separate exports
      served both kinds of prompts with the default five MTP draft
      tokens, five DFlash2 draft tokens and seven Tether v4 draft
      tokens. The Tether export used Tether PLE and an NVFP4 draft head.
      An export with five MTP draft tokens and `--prompt-logprobs`
      served scored prompts of 19, 57 and 128 tokens alongside nine
      unscored requests.
    - Replay covered a one-token prompt and continuations after 63 and
      4,096 tokens. With ordered expert reductions, one and three live
      text rows in the same packed graph gave identical prefill logits.
      With MTP, the saved hidden vectors, residuals, draft keys and pending
      tokens also matched through three verification rounds with a fourth
      request carrying an image.
    - Without MTP, one and several live rows matched on all 13 requests
      with ordered reductions. The ordinary singleton graph differed by
      up to 3.33% relative L2 in prefill logits. Disabling its single-row
      final layer removed that difference. Both changes were diagnostic
      code edits, unavailable as CLI modes. Default reductions vary across
      repeated runs and generated tokens can differ.
    - Long singleton prompts with a 4,096-token chunk remain unqualified
      on GB10. With one MTP draft token and one image slot, sampling
      can return device error 1 with packing on or off.
    - `qualify/graph_execution.py` does not replay packed graphs.
      Qwen3.8-Flash-Next packed serving remains unverified.
  - Classic MTP uses the same predecessor rule for singleton, packed and
    mixed prompt/decode graphs, including when packing is off. A fresh
    prompt of length P contributes P−1 draft pairs. A continuation uses
    its own saved target residual and three rotary coordinates for the
    first pair and contributes all P. With packing off and ordered
    expert reductions, singleton and mixed replay on Qwen4 each matched
    the corresponding graph on main at `8b3f1bcc` in prefill logits,
    hidden and residual vectors, draft keys, positions and pending
    tokens through three verification rounds. Tether uses a target
    forward without the classic MTP key ring or saved rotary coordinates.
  - `--mixed-prefill`: captures mixed prompt/decode graphs (disabled by default;
    incompatible with `--force-moe-decode-a16`, `--enable-offload`,
    `dflash2` or `tether`). On Qwen4 with ordered expert reductions,
    mixed and separate launches produced different continuation logits
    after 63 and 4,096 prefix tokens. Later samples can differ.
  - `--force-moe-decode-a16`: packs NVFP4 target routed experts as W4A16 for
    decode/verification while keeping calibrated A4 prefill; requires SM120/SM121
    and rank-local intermediate width divisible by 64 (TP1/2).
  - `--expert-scale-compression csf`: losslessly compresses NVFP4 routed-expert
    scales on SM120/SM121 with shared per-rank scratch. Works alongside
    `--enable-offload` on W4A4 NVFP4 paths by keeping compressed CSF scales
    resident in VRAM and offloading 2-tensor FP4 expert slabs (using zero-copy
    direct-pool kernels when rank-local intermediate width is divisible by 128
    and staged per-layer CSF scale expansion otherwise); incompatible with
    `--force-moe-decode-a16` when offload is active.
  - `--enable-offload` (`--offload-only`, `--offload-predictor`): exports a
    unified fixed-residency + 3-tier MoE offload core on SM120/SM121.
  - `--shard-hyperconnections`: partitions the 320-wide hyperconnection
    bottleneck across TP2/TP4 (rounds partial gate logits to BF16 before
    reduction, changing rounding vs replicated default; incompatible with
    `--steering-sidecar`).
  - `--steering-sidecar PATH`: removes up to two orthonormal directions from
    attention outputs scaled per request by `core_parameters.steering_scale` in
    `[0, 1]`.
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
  `qwen4-35b-a3b` SM121 TP1 default-on fused PLE + packed `router_and_gate` and
  opt-in `--speculative-method dflash2 --online-mxfp8 --online-mxfp8-scope all`
  exported-core serving + `--reuse-weights` reload are verified on GB10; TP4,
  `qwen4-35b-a3b` RoCE sharded QSA, SM120 TP2 A4 prefill, and checkpoint-native
  MXFP8 `lm_head` GPU export and serving remain open in
  [docs/TODO.txt](../TODO.txt).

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

Tether requires TP1 and separate prefill and verification graphs. It can
pack terminal text with `--packed-prefill`. The checkpoint determines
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
- **Speculation (`incoai/Qwen3.8-27B-DFlash2`):** BF16 draft tapping target
  layers 5/19/33/47/61 before final norm, sharing target embedding/head;
  defaults to 7 drafts (max 15 via `--mtp-draft-tokens`), 128 physical target
  rows, 64-graph budget, and five 2,048-token FP8 draft KV rings per
  continuation. Supports `ignition bench qwen3.8-27b` (and `--prefill`),
  opt-in `--packed-prefill` (with or without DFlash2), and opt-in width-1
  `--mixed-prefill` (text or vision; requires `--no-mtp` because DFlash2 needs
  separate prefill and verification graphs).
- **Vision & 32 GiB GPU budgeting:** Captures 256/1,024/4,096/16,384-patch
  graphs into `160 MiB`/slot BF16 feature buffers (image token `248056`;
  3-axis `[11, 11, 10]` interleaved mRoPE offsets stored in continuation rows).
  The default 4-slot DFlash2 image plan exceeds 31 GiB free on a 32 GiB RTX 5090;
  use `--image-concurrency 1 --max-concurrency 4 --prefill-chunk-size 2048` on
  32 GiB GPUs, or `--language-model-only` for text-only cores (no image
  frontend or 3-axis positions; rejected with `--image-concurrency` or on
  `ignition bench`).
- **Qualification:** `qwen3.8-27b` image + DFlash2 export and serving are
  qualified on GB10 (SM121) and RTX 5090 (SM120, 1 image slot / concurrency 4 /
  chunk 2048). `qwen3.8-27b-qad` image qualification and biased BF16 vision
  projections on SM103 are tracked in [docs/TODO.txt](../TODO.txt).
