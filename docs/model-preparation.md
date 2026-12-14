# Model preparation and serving

This guide covers environment setup, core export workflows, shared recipe
flags, and the official recipe catalog for `hyperflare-recipes`. Shared engine
mechanics live in `NVIDIA/hyperflare-inference`:

- [Core preparation and resources](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-preparation.md):
  runtime core layout, `--autotune-effort`, `--lock-gpu-clocks`,
  `--compile-workers`, `--tuning-gpus`, CSF compressed scales, VRAM inventory,
  and DGX Spark unified-memory budgeting.
- [CLI design](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md):
  all `ignition` and `flare` subcommands, `config.toml`, signing,
  `--memory-limit`, `--kv-cache-limit`, and `ignition bench`.
- [Multi-host preparation and serving](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md)
  and [Orbit](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/orbit.md):
  `--ranks` / `ignition join`, RoCE hardware-hairpin vs `--roce-proxy`, and
  `flare orbit run`.
- [Direct execution](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/direct-execution.md):
  diagnostic `ignition debug-serve --direct [--eager]`.

## Environment setup

Synchronize the Python preparation and test environment from the repository root
(`pyproject.toml` installs `ignition[prepare]`, `flare-heliopause`,
`flashinfer-python`, `cuda-tile[tileiras]`, and exact-pinned PyTorch/CUDA wheels;
`pyproject.toml` defines `test` and `api-test` extras, not a separate `prepare`
extra):

```sh
uv sync --extra test
```

`pyproject.toml` tracks `main` of `local-inference-lab/flashinfer` and
`NVIDIA/hyperflare-inference` while exact-pinning the primary PyPI and CUDA
dependencies (`ignition[prepare]` pins PyTorch, Transformers, `cuda-python`,
`cuda-tile`, and `nvidia-cutlass-dsl`; `[tool.uv].override-dependencies` pins
Linux `nvidia-cublas`). `uv.lock` is gitignored rather than committed, so CI
resolves upstream `main` directly on every run. To refresh an existing local
`.venv` to the latest upstream `main`:

```sh
python3 scripts/dev_env.py upgrade
# Or selectively:
python3 scripts/dev_env.py upgrade --flashinfer
python3 scripts/dev_env.py upgrade --flare
```

`scripts/dev_env.py upgrade --flare` always upgrades `ignition` and
`flare-heliopause` together so `uv` advances their shared Git revision. For
local co-development against sibling checkouts or worktrees (without modifying
`pyproject.toml`):

```sh
python3 scripts/dev_env.py link --flashinfer ../flashinfer --flare ../flare
python3 scripts/dev_env.py status
```

Pass `--qualification` to `scripts/dev_env.py link` to build `flare-heliopause`
with `--features=qualification`. `python3 scripts/dev_env.py sync` (equivalent
to `uv sync --extra test`) restores the Git dependencies from `pyproject.toml`
(and any local gitignored `uv.lock`); use `scripts/dev_env.py upgrade` to
advance them to the latest upstream `main`.

For pull requests that require an unmerged `NVIDIA/hyperflare-inference` or
`local-inference-lab/flashinfer` pull request, list each dependency on its own
line in the PR body:

```text
Depends-On: NVIDIA/hyperflare-inference#123
Depends-On: local-inference-lab/flashinfer#456
```

`python-cpu.yml` resolves each `Depends-On:` reference via
`tools/depends_on.py`, overlays the upstream PR head on top of the synced
environment for test execution, and fails the `depends-on-gate` check until
every referenced PR is merged into upstream `main`.

Standalone Python scripts invoking Torch or Triton outside `ignition` must call
`ignition.runtime_patches.apply()` before compilation or CUDA initialization
(requires PyTorch `2.14.1+cu132` and Triton `3.8.0`). Preparation requires a
CUDA toolkit (`nvcc` and CUPTI; override discovery with `[paths] cuda`).

## Exporting, converting, and serving

Export publishes an immutable directory-form core under `paths.core_cache`
(default `~/.cache/flare/cores`) and prints its `CACHE_ENTRY` path. Inspect any
recipe's resolved CLI flags and defaults offline with
`.venv/bin/ignition export MODEL --help`:

```sh
.venv/bin/ignition export MODEL --gpus 0
# Optional standalone single-file packed archive (no GPU or signing key required):
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /path/to/core.safetensors
# Serve using the native `flare` binary built from NVIDIA/hyperflare-inference:
flare run CACHE_ENTRY --gpus 0
```

- **Unified multi-TP export and relocation:** `--tp N[,N...]` exports multiple
  tensor-parallel sizes into one signed core sharing canonical LCM weight shards
  (`--fail-on-divergence` rejects per-TP byte divergence).
  `ignition relocate-weights CORE --weight-repo [ORG/NAME]@COMMIT --output DIR`
  keylessly points weight companions at another Hub commit or repository
  ([core format](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/core-format-design.md)).
- **16-rank Linux exports:** Set `ulimit -Sn 65536` in the export shell so core
  assembly can hold file handles and cache leases across all 16 ranks.
- **Multi-host export:** Pass `--ranks N --rendezvous IP:PORT --gpus 0` on rank
  zero (which must already hold the checkpoint in its hub cache) and run
  `.venv/bin/ignition join IP:PORT --rank R --ranks N` on peers `1..N-1`.
- **Diagnostic serving:** `ignition debug-serve` (native, `--direct`, `--eager`)
  is for fault diagnosis only—never for production serving or comparative
  benchmarks. Native `debug-serve` requires Heliopause built with
  `--features=qualification`; `--direct` does not.

### Re-exporting with cached weights

When rebuilding graphs for the same checkpoint revision, TP size, architecture,
and compatible weight layouts, pass `--reuse-weights` to skip reading and
rehashing live weight bytes (including Engram/PLE tables):

```sh
.venv/bin/ignition export MODEL --gpus 0,1,2,3 --reuse-weights
flare run CACHE_ENTRY --gpus 0,1,2,3
```

`--reuse-weights` trusts the cached default version's payloads without comparing
live bytes; run a normal export after changing weight values or packing.
`--no-weights` hashes live weights and fails on any cache miss. Both flags are
mutually exclusive and rejected during unified multi-deployment (`--tp` or
`--enable-offload` resident+offload) exports.

## Shared recipe flags

Recipes compose shared flag groups from
[`hyperflare_recipes/parameters.py`](../hyperflare_recipes/parameters.py)
alongside universal `ignition` flags (`--max-concurrency`,
`--prefill-chunk-size`, `--autotune-effort`, `--compile-workers`,
`--lock-gpu-clocks`, `--no-compile`, `--roce-ring`, `--roce-chain`,
`--mtp-draft-tokens`, `--no-mtp`, `--include-no-mtp`,
`--no-mtp-adaptive-verification`, `--speculative-token-capacity`,
`--speculative-graph-budget`, `--speculative-method`, `--image-concurrency`,
`--language-model-only`, `--prompt-logprobs`, `--mixed-prefill`):

- **`--enable-offload` (`TieredMoeOffloadParameters`):** On SM120/SM121 packed
  FP4 MoE recipes (`qwen38`, `qwen4_35b`, `glm53`, `deepseek41`, `kimi3`,
  `kimi31`), exports one unified core containing both a fixed-residency
  deployment and a 3-tier (VRAM / Host RAM / NVMe) offload deployment sharing
  4 KiB-aligned routed-expert slabs. Add `--offload-only` to omit the resident
  deployment (clamping omitted defaults to concurrency `4`, `3` draft tokens,
  and `8` target rows). Configure lookahead with `--offload-predictor
  auto|learned|direct|none`, `--offload-predictor-weights PATH|hf://...`
  (defaulting to pinned `local-inference-lab/hyperflare-offload-predictors` when
  available; on `deepseek41` multi-GPU TrellisMX exports `auto` selects
  demand-only `none` while still loading published knapsack placement
  priorities, whereas standard MXFP4 multi-GPU exports keep `learned` and
  explicit `--offload-predictor none` performs no network fetch), and
  `--offload-extents-dir DIR`. Incompatible with
  `--mixed-prefill` and `--row-shard-prefill`. On `qwen38` and `qwen4_35b`
  W4A4 NVFP4 paths, `--expert-scale-compression csf` works alongside
  `--enable-offload` by keeping compressed CSF scales resident in VRAM while
  offloading 2-tensor FP4 expert slabs (incompatible with
  `--force-moe-decode-a16`); other offload recipes (`deepseek41`, `kimi3`,
  `kimi31`, `glm53`) bypass or unpack scale compression into 4-tensor slabs
  rather than keeping compressed MXFP4 scales resident (pre-encoded `mxfp4_csf`
  checkpoints cannot be packed into offload slabs).
- **`--expert-scale-compression native|csf`:** Losslessly compresses FP4
  routed-expert block scales on SM120/SM121, keeping compressed scales resident
  with shared per-rank expansion scratch (`deepseek41`, `kimi3`, `kimi31`
  default to `csf`; `qwen38`, `qwen4_35b`, `step5`, `minimax_m3`, `inkling2`,
  `inkling2_mini` opt in).
- **`--online-mxfp8` / `--online-mxfp8-scope`:** Converts eligible BF16
  projections to MXFP8 at load time (scope choices are recipe-specific).
- **`--draft-head-quantization` / `--draft-body-quantization` /
  `--markov-head-quantization`:** Prepare quantized learned-draft weights while
  retaining target checkpoint precision (`nvfp4`, `mxfp8`, or row-scaled `fp8`
  where supported).
- **`--packed-prefill` (`PackedPrefillParameters`):** Opt-in text-only packed
  multi-request `TERMINAL_PREFILL` shapes (`W_req = 128`, `P <= 2,048`) on
  `deepseek41`, `gemma4`, `qwen38_dense`, `inkling2`, and `inkling2_mini`.
- **`--row-shard-prefill` / `--row-shard-attention`:** Reduce eligible prefill
  outputs into contiguous per-rank row shards for row-local residual/routing
  work (and sequence-parallel attention with `--row-shard-attention`).
- **`--dp-ep` (`deepseek41`):** Replicate attention, KV/DSA caches, Engram
  lookup, shared MLP, and full vocabulary projection per rank while sharding
  routed experts across single-host SM120 PCIe GPUs via `b12x.comm.pcie.EpAllToAll`
  (`--max-concurrency-per-rank`, `--dp-ep-narrow-max-fleet-concurrency`,
  `--ep-dispatch-codec`, `--ep-combine-codec`, `--ep-expert-layout`,
  `--ep-hetero-recv-tokens`). Rejects ambiguous `--max-concurrency` (and
  config-file `max_concurrency` unless overridden by
  `--max-concurrency-per-rank`) because total fleet slots equal
  `N * world_size`. Adding `--dp-ep-narrow-max-fleet-concurrency K` (`0` = off,
  recommended `32`, cap `min(64, per-rank concurrency)`) embeds TP-Attention +
  EP-local-MoE (`narrow-*`) graphs for up to `K` concurrent fleet-wide requests
  alongside wide DP-EP graphs in the same package (geometry-derived
  weight-repack and narrow PCIe collective budgets vary by world size,
  `--draft-head-quantization`, speculative token capacity, and
  `--packed-prefill`; see [DeepSeek V4.1 notes](models/deepseek.md)). Cores
  with `K > 0` require companion Helios dual-catalog contract and dual-mode
  serving support.
- **`--speculative-schedule`, `--split-speculative-drafts`, `--packed-grammar-mask` (`DeepSeek41Parameters`):**
  Opt-in split adaptive speculative graph export on `deepseek41`.
  `--speculative-schedule {fused,split,both}` defaults to `fused`; `split`
  emits paired `packed-proposal*` (`packed_token_capacity = batch_capacity`,
  `confidence_width = draft_tokens`) and `packed-verify*`
  (`confidence_width = 0`) graphs bridged by persistent per-catalog
  `SplitProposalStorage`, and `both` emits fused and split graphs side by side
  (reusing fused verification target forwards only at full split depth when
  `--packed-grammar-mask` is off; shallow split graphs prepare their own targets).
  `--split-speculative-drafts N` defaults to `0` (the configured depth);
  positive values require `split` or `both`, select split `W=N+1` and `D=N`,
  omit split verifiers with `P > B*W`, and leave fused graphs at full depth.
  Split storage and grammar buffers use the selected geometry.
  `--packed-grammar-mask` (requires `--speculative-schedule` set to
  `split` or `both`) adds the shared host-mapped `packed_grammar_drafts` output
  buffer (`int32[max_split_batch, draft_tokens]`, excluded from graph upload
  inputs) and the shared zero-initialized device buffer `packed_grammar_mask`
  (`int32[max_split_batch, width, ceil(vocab / 32)]`, emitted in
  `ExecutionManifest.graphs[].input_bindings` on split verification graphs
  only, replacing the 2-D per-slot `sampling_grammar_mask` across all
  verification positions; intentionally omitted from
  `ModelContract.graphs[].inputs` like transport-level `frame_index`,
  `submission_sequence`, and `logprob_*` bindings so the Protobuf `InputSource`
  schema stays unchanged). An unstaged zero-initialized mask scores all tokens
  `-inf` and invalidates every masked verification row (including rows with
  `grammar_enabled == 0`) until the runtime populates allowed token bits (or
  all-ones `-1` for unconstrained/padded/zero-live rows). Persistent split
  bridge and mask bytes are budgeted in `DeepSeek41Parameters.adjust_weights_bytes()`.
  Requires explicit contract approval and companion Helios split-speculative
  serving support.
- **`--native-dense-activations`, `--no-stream-overlap`,
  `--no-context-parallel`, `--dcp-size`:** Override dense activation precision,
  auxiliary-stream overlap, or decode context parallelism.

## Official recipe catalog

All 18 recipes registered in
[`hyperflare_recipes/recipes/__init__.py`](../hyperflare_recipes/recipes/__init__.py)
(context limits, default capacities, and links to family notes with
architecture, quirks, and qualification status):

| Family doc | Recipe (`aliases`) | TP | Context (page) | Defaults (`conc / chunk / spec`) | Vision / LP / Bench | Key recipe-specific flags |
| --- | --- | --- | --- | --- | --- | --- |
| [Qwen3.8 / Qwen4](models/qwen38.md) | `qwen38` (`qwen3.8-flash`) | 1, 2, 4 | 262,144 (64; YaRN to 1M) | 32 / 4096 / 5 packed (128, `dflash2`) | Y / Y / N | `--mixed-prefill`, `--enable-offload`, `--force-moe-decode-a16`, `--shard-hyperconnections`, `--mtp-expert-quantization`, `--steering-sidecar`, `--expert-scale-compression`, `--online-mxfp8`, `--online-mxfp8-scope` |
| [Qwen3.8 / Qwen4](models/qwen38.md) | `qwen4_35b` (`qwen4-35b-a3b`) | 1, 2, 4 | 1,048,576 (64) | 32 / 4096 / 5 packed (128, `dflash2`) | Y / Y / N | Same `Qwen38Parameters` as `qwen38` |
| [Qwen3.8 / Qwen4](models/qwen38.md) | `qwen38_dense` (`qwen3.8-27b`, `qwen3.8-27b-qad`) | 1 | 262,144 (128) | 32 / 4096 / 7 packed (128, b=64) | Y / Y / Y | `--packed-prefill`, `--mixed-prefill` (with `--no-mtp`), `--online-mxfp8`, `--draft-head-quantization` |
| [DeepSeek](models/deepseek.md) | `deepseek41` (`deepseek-v4.1-flash`) | 2*, 3, 4, 6 (2, 4, 8†) | 1,048,576 (128) | 32 / 4096 / 7 packed (128, `dspark`/`dfly2`) | Y / Y / N | `--enable-offload`, `--dp-ep`, `--max-concurrency-per-rank`, `--ep-*`, `--speculative-schedule`, `--split-speculative-drafts`, `--packed-grammar-mask`, `--packed-prefill`, `--mla-compute-mode`, `--vocabulary-parallel-sampling`, `--row-shard-prefill`, `--row-shard-attention`, `--steering-sidecar`, `--expert-scale-compression`, `--draft-*-quantization` |
| [DeepSeek](models/deepseek.md) | `deepseek4` (`deepseek-v4-flash`) | 2, 4 | 1,048,576 (256) | 32 / 4096 / 5 packed (128, b=64) | Y / Y / N | `--draft-head-quantization`, `--markov-head-quantization`, `--no-stream-overlap` |
| [GLM 5.3](models/glm53.md) | `glm53` (`glm-5.3-flash`, `glm-5.3-flash-nvfp4`) | 1, 2, 4 | 1,048,576 (256) | 32 / 4096 / 5 rect (128) | Y / Y / N | `--enable-offload`, `--row-shard-prefill`, `--row-shard-attention`, `--steering-sidecar`, `--draft-projection-quantization`, `--no-context-parallel` |
| [Kimi](models/kimi.md) | `kimi3` (`kimi-k3-mxfp4-csf`, `kimi-k3`, `kimi-k3-dspark`) | 16 | 1,048,576 (128) | 32 / 4096 / 7 packed (128, b=64) | Y / Y / N | `--enable-offload`, `--row-shard-prefill`, `--online-mxfp8`, `--expert-scale-compression`, `--no-context-parallel` |
| [Kimi](models/kimi.md) | `kimi31` (`kimi-k3.1-pro`) | 8, 16 | 1,048,576 (128) | 32 / 4096 / 7 packed (128, `dspark`/`dflash2`) | Y / Y / Y | `--enable-offload`, `--dcp-size`, `--row-shard-prefill`, `--online-mxfp8`, `--online-mxfp8-scope`, `--draft-*-quantization` |
| [Inkling 2](models/inkling2.md) | `inkling2` (`inkling-2-small-nvfp4`) | 4 | 1,048,576 (128) | 8 / 4096 / 7 packed (128, b=64) | Y / N / N | `--packed-prefill`, `--row-shard-prefill`, `--expert-scale-compression`, `--online-mxfp8`, `--draft-*-quantization` |
| [Inkling 2](models/inkling2.md) | `inkling2_mini` (`inkling-2-mini`, `tml-d24-varloop-research`) | 1 | 1,048,576 (128) | 8 / 8192 / 7 packed (64, `dflash2`) | Y / N / N | `--packed-prefill`, `--expert-scale-compression`, `--online-mxfp8`, `--draft-*-quantization` |
| [Inkling 2](models/inkling2.md) | `inkling2_parallax` (`inkling-2-small-parallax`) | 1 | 1,048,576 (64) | 32 / 8192 / 7 packed (256, b=32) | Y / N / N | SM103 GB300 single-GPU Parallax (`--draft-head-quantization`, `--markov-head-quantization`) |
| [Nemotron](models/nemotron.md) | `nemotron_h` (`nemotron-bolt-24gb`, `nemotron-3.5-super-vl-nvfp4`) | 1 (Bolt), 1–2 (Super VL) | 262,144 (128) | 32 / 4096 / 7 packed (128, b=64) | Y / Y / Y | `--no-stream-overlap`, `--native-dense-activations` |
| [MiMo V2](models/mimo_v2.md) | `mimo_v2` (`mimo-v2.6-pro-mopd`, `mimo-v2.6-flash-mopd`, `mimo-v2.6-flash-rl`) | 2, 4, 8 (Pro); 2, 4 (Flash) | 1,048,576 (128) | 32 / 4096 / 7 packed (128, b=64) | Y / Y / N | `--native-dense-activations` |
| [Step-5](models/step5.md) | `step5` (`step5-preview-nvfp4`) | 4, 8, 16 | 1,048,576 (128) | 32 / 4096 / 3 rect (128) | Y / Y / N | `--expert-scale-compression`, `--no-stream-overlap` |
| [MiniMax M3](models/minimax_m3.md) | `minimax_m3` (`minimax-m3-1-flash`) | 4 | 1,048,576 (128) | 32 / 4096 / 5 packed (128, b=64) | Y / N / N | `--expert-scale-compression`, `--no-stream-overlap` |
| [Ergo](models/ergo.md) | `ergo` (`ergo`, `ergo-mxfp8`) | 4, 8, 16 | 1,048,576 (128) | 8 / 4096 / 8 packed (128, b=64) | N / Y / N | `--no-stream-overlap`, `--native-dense-activations` |
| [Gemma 4 & Muse Spark](models/gemma4-and-muse.md) | `gemma4` (`gemma-4-{e2b,e4b,12b,26b-a4b,31b}[-nvfp4]`) | 1, 2, 4 | 262,144 (128) | 4 / 4096 / 5 rect (derived) | N / Y / N | `--packed-prefill`, `--mixed-prefill`, `--native-dense-activations` |
| [Gemma 4 & Muse Spark](models/gemma4-and-muse.md) | `muse_spark` (`muse-spark-open-nvfp4`) | 8 | 262,144 (128) | 4 / 4096 / 7 packed (32, b=64) | N / Y / N | `--native-dense-activations` |

`*` `deepseek41` TP2 requires `--enable-offload` or a TrellisMX sidecar (and explicit SM103 TP1 exists for SM103 preparation). `†` `deepseek41` supports 2, 4, and 8 single-host SM120 PCIe GPUs under `--dp-ep` (DP-Attention + EP-MoE; see [docs/models/deepseek.md](models/deepseek.md) and [docs/TODO.txt](TODO.txt) for dependency and qualification status). `LP` = `--prompt-logprobs`; `Bench` = `ignition bench` support.
