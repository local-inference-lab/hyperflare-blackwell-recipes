# Amazon Ergo (`ergo`, `ergo_parallax`)

- **Checkpoints and topology:**
  - `ergo` (`ergo`, `ergo-mxfp8`; EXL3 layouts `ergoq-2`, `ergoq-w7-1`): Pure
    tensor-parallel preparation at TP4, TP8, or TP16, 1,048,576-token context,
    128-token global pages, text-only (no vision), `--prompt-logprobs`, default
    concurrency 8 (max 64), 4,096-token prefill chunks, and
    `SamplingDefaults(temperature=1.0, top_p=0.99, top_k=-1)`:
    - `ergo`: `Amazon-FMR/Ergo@5700ec7d` (583.0 GiB stored / 589.0 GiB device
      including 6.03 GiB DSpark draft).
    - `ergo-mxfp8`: `Amazon-FMR/Ergo-mxfp8@badd2eca` (1,091.0 GiB stored /
      1,097.0 GiB device including DSpark draft).
    - `ergoq-2` / `ergoq-w7-1`: Native EXL3 `mul1` checkpoints
      (`quant_method == "exl3"`, `codebook == "mul1"`, `head_bits == 16`,
      `head_format == "bf16_exact"`) with `exact_exponents_v1` top-table and
      embedding encoding (`top_layout` and `embedding` metadata may be omitted).
      `ergoq-2` declares per-layer `widths.{dense,expert_up,expert_down}` and
      `widths.head == 16`; `ergoq-w7-1` declares `dense_bits_layer` and reads
      `u`/`d` width arrays from `widths_file` (default `recipe_widths.npz`).
      Unindexed snapshots use `top.safetensors` and `layer-NNN.safetensors`
      shards discovered through `Recipe.shard_names`. Every rank's local Q, KV,
      hidden, shared, dense, and routed-expert partitions must align to
      128-channel EXL3 Hadamard blocks at TP4, TP8, and TP16. Single-rank
      synthetic `ergoq-2` CPU tests and SM120 CUDA parity (including AOT-compiled
      `ergoq-2`, `TrellisLinearProjection` call-time `c_tmp`, and EXL3 DSpark
      with full/pruned/optional-head variants and `CoreStorage`) are verified;
      multi-rank TP4/TP8/TP16 export, RoCE ring reductions, and native
      `flare run` serving remain unqualified and are tracked in
      [docs/TODO.txt](../TODO.txt).
  - `ergo_parallax` (`ergo-parallax`): Single-GPU TP1 SM103 GB300 Parallax
    preparation for `Amazon-FMR/Ergo@5700ec7d` with HBM/Grace split-tier MoE
    placement, 1,048,576-token context, 128-token global pages, text-only,
    `--prompt-logprobs`, default concurrency 8 (max 64), 4,096-token prefill
    chunks, and the same `SamplingDefaults`.
- **Hybrid KV and speculation:** 48 sliding-window layers (512-token FP8 E4M3
  windows) plus 16 global layers (128-token FP8 E4M3 pages by default; `ergo`
  also supports SM120/SM121 block-16 `nvfp4_4o6k` four-plane pages under
  `--kv-cache-dtype nvfp4`, reducing global KV page bytes by 43.75%). DSpark
  (`Amazon-FMR/Ergo-dspark`, a local `dspark/` directory, or an explicit
  `--draft-checkpoint PATH`) adds 5 paged draft layers to physical KV pages and
  partial-page continuation slots. Draft checkpoints are BF16 or EXL3 `mul1`
  with per-class bitrates in `exl3` metadata for `qkv`, `o`, `gate`, `up`,
  `down`, and `fc`, plus optional `head`. BF16 norms and Markov heads are always
  present, and the confidence head is optional. Full-vocabulary EXL3 drafts may
  omit `head` and reuse the target checkpoint's output head; pruned drafts
  require EXL3 `head` metadata and map draft rows through a strictly increasing
  `d2t` int32 table. `ergo` defaults to 8 drafts (packed 128-row target cap,
  64-graph budget) and `ergo_parallax` defaults to 7 drafts (packed 64-row
  target cap, 64-graph budget).
- **Split-tier `down_proj` scale clamping (`ergo_parallax`):** Default
  preparation enables `--sm103-split-tier` with 4-bit base+delta UE8M0
  `down_proj` scale packing (`--sm103-split-scale-max-clamp-delta 1`,
  `--sm103-split-scale-max-clamped-scales 8`). This clamps up to 8 cumulative
  outlier scales by 1 UE8M0 exponent step across routed layers (measured 3
  scales on `Amazon-FMR/Ergo@5700ec7d`) and aborts preparation if a checkpoint
  exceeds either bound; passing `0` enforces strictly lossless packing.
- **Flags:**
  - `ergo`: `--kv-cache-dtype fp8|nvfp4`, `--draft-checkpoint PATH` (local BF16
    or EXL3 DSpark draft directory overriding the local `dspark/` directory or
    `Amazon-FMR/Ergo-dspark` download), `--no-stream-overlap`,
    `--native-dense-activations`, `--steering-sidecar PATH`.
  - `ergo_parallax`: `--sm103-split-tier`, `--sm103-config`,
    `--sm103-split-scale-max-clamp-delta`,
    `--sm103-split-scale-max-clamped-scales`, `--sm103-hbm-experts`,
    `--sm103-hbm-down-experts`, `--sm103-dynamic-cache-experts`,
    `--sm103-host-lane-clusters`, `--sm103-inline-csf`,
    `--sm103-host-embed-tokens`, `--sm103-online-mxfp8`, `--sm103-nvfp4-shared`,
    `--sm103-nvfp4-dspark-mlp`, `--sm103-stream-overlap`, `--draft-checkpoint`,
    `--native-dense-activations`.

## Per-request steering (`ergo`)

For either checkpoint, `--steering-sidecar PATH` loads a safetensors file
at export. Set `core_parameters.steering_scale` per request in `[0, 1]`.
The default of zero preserves the output bits of both branches. Without a
sidecar the core declares no steering parameter. Sidecar contents determine
weight reuse and the tuning and forward cache identities.

Schema v1 uses a scalar strength. Schema v2 also accepts per-direction
strengths and separate read directions. Use zero-based layer indices:

- Attention: `layers.L.basis`, `layers.L.strength`, optional `layers.L.read_basis`.
- Shared expert (MoE layers only): `layers.L.shared_basis`,
  `layers.L.shared_strength`, optional `layers.L.shared_read_basis`.

Each layer can specify either branch or both, with independent ranks from
1 to 3. Write bases are FP32 or BF16 `[rank, hidden]` whose nonzero rows
are unit-norm and mutually orthogonal.
Read bases have the same shape and allowed dtypes but need not be normalized.
They default to the write basis. Strengths are finite, nonnegative FP32
scalars or `[rank]` vectors, bounded by 2.0 for vectors and schema v2.
At least one positive strength must pair with a nonzero read direction.

Each projection reads the reduced branch output and subtracts the scaled
write directions before the residual join. It leaves routed experts alone.
Only `post_o_proj` reads are implemented. DSpark verification uses the
same target projections as ordinary decode. GPU replay and native serving
with steering remain unqualified.
