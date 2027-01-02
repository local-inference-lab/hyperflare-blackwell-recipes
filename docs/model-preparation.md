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

- **[MiniMax M3](models/minimax_m3.md) TP4 cache precision:** Export with
  `--kv-cache-dtype nvfp4` to pack target keys and values while retaining
  FP8 sparse index and draft caches. The default is `fp8`.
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

For recipes implementing `RECIPE.rebuild` (such as `deepseek41`),
`ignition rebuild CORE ...` reconstructs prepared weights directly from a
signed runtime core's `PreparedWeightCatalog` without re-reading or
re-quantizing the source checkpoint (and accepts `--reuse-weights` on
single-deployment rebuilds; unified multi-deployment `--tp` rebuilds still
reject `--reuse-weights`).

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
  4 KiB-aligned routed-expert slabs. Unified exports strip resident
  `--max-concurrency`, `--speculative-token-capacity`, and
  `--speculative-graph-budget` for the offload (`-pool`) deployment, clamping it
  to concurrency `4` unless `--offload-max-concurrency N|TP:N,...` sets a scalar
  or per-TP concurrency (and clamping any larger explicit `--image-concurrency`
  to the offload deployment's concurrency; on `deepseek41`,
  `--resident-max-concurrency` instead keeps parent concurrency and explicit
  speculative budgets on the offload deployment while scaling the resident
  deployment and rejects `--offload-max-concurrency`). Add `--offload-only` to
  omit the resident deployment (clamping omitted defaults to concurrency `4`,
  `5` draft tokens, and `8` target rows). Configure lookahead with
  `--offload-predictor auto|learned|direct|none`, `--offload-predictor-weights
  PATH|hf://...` (defaulting to pinned
  `local-inference-lab/hyperflare-offload-predictors` when available; on
  `deepseek41` multi-GPU TrellisMX exports `auto` selects demand-only `none`
  while still loading published knapsack placement priorities, whereas standard
  MXFP4 multi-GPU exports keep `learned` and explicit `--offload-predictor none`
  performs no network fetch), `--offload-max-concurrency N|TP:N,...`, and
  `--offload-extents-dir DIR`. Incompatible with `--mixed-prefill` and
  `--row-shard-prefill`. On `qwen38` and `qwen4_35b` NVFP4 paths,
  `--expert-scale-compression csf` works alongside `--enable-offload` (including
  with `--force-moe-decode-a16`) by keeping compressed CSF scales resident in
  VRAM while offloading 2-tensor FP4 expert slabs (using zero-copy direct-pool
  kernels on W4A4 paths when rank-local intermediate width is divisible by 128
  and staged per-layer CSF scale expansion otherwise); other offload recipes
  (`deepseek41`, `kimi3`, `kimi31`, `glm53`) bypass or unpack scale compression
  into 4-tensor slabs for offloaded deployments (pre-encoded `mxfp4_csf`
  checkpoints cannot be packed into offload slabs). For multi-TP resident
  `deepseek41` MXFP4 exports on SM120/SM121 (`lcm_shards > 1`), canonical weight
  sharing automatically packs 2-tensor logical FP4 expert atoms while keeping
  per-TP CSF scales resident. `mistral5` explicitly rejects combining
  `--expert-scale-compression csf` with `--enable-offload` or
  `--offload-extents-dir`. Multi-TP `mistral5` exports (`--tp N1,N2,...`)
  annotate text, MTP, Pixtral vision, and resident W4A8 QMMA routed-expert
  tensors with LCM weight-partition descriptors (leaving packed routed-expert
  buffers `Opaque` when resident slab sharing is active through
  `--enable-offload` or `--offload-extents-dir`, or when
  `--expert-scale-compression csf` is enabled). Multi-TP `muse_glimmer` exports
  (`--tp 1,2`) annotate text decoder projections, embeddings, norms, KV scales,
  DFlash-2 draft weights, vision, and steering tensors with LCM weight-partition
  descriptors (falling back to `Opaque` for tail-padded vocabulary partitions,
  online rank-local `draft_head`, and online rank-local BF16-to-NVFP4 draft
  projections).
- **`--expert-scale-compression native|csf`:** Losslessly compresses FP4
  routed-expert block scales on SM120/SM121, keeping compressed scales resident
  with shared per-rank expansion scratch (`deepseek41`, `kimi3`, `kimi31`
  default to `csf`; `qwen38`, `qwen4_35b`, `step5`, `minimax_m3`, `inkling2`,
  `inkling2_mini`, `mistral5` opt in).
- **`--online-mxfp8` / `--online-mxfp8-scope`:** Converts eligible BF16
  projections to MXFP8 at load time (scope choices are recipe-specific).
- **`--draft-head-quantization` / `--draft-body-quantization` /
  `--markov-head-quantization`:** Prepare quantized learned-draft weights while
  retaining target checkpoint precision (`nvfp4`, `mxfp8`, or row-scaled `fp8`
  where supported).
- **`--packed-prefill` (`PackedPrefillParameters`):** Opt-in text-only packed
  multi-request `TERMINAL_PREFILL` shapes (`W_req = 128`, `P <= 2,048` on
  `deepseek41`, `gemma4`, `qwen38_dense`, `qwen35_dense`, `qwen35_9b`,
  `inkling2`, and `inkling2_mini`; `W_req` up to `512`, `P <= 4,096` on
  `mistral5`).
- **`--row-shard-prefill` / `--row-shard-attention`:** Reduce eligible prefill
  outputs into contiguous per-rank row shards for row-local residual/routing
  work (and sequence-parallel attention with `--row-shard-attention`).
- **`--native-dense-activations`, `--no-stream-overlap`,
  `--no-context-parallel`, `--dcp-size`:** Override dense activation precision,
  auxiliary-stream overlap, or decode context parallelism.

### Offload placement from recorded routes

An offload deployment starts with the experts that its placement table ranks
first. Without a table, every layer gets an equal share of the pool and lower
expert IDs load first. To rank experts by a representative workload instead,
record routed expert IDs from a Transformers model whose routers return them
last, and write a table offline:

```python
import torch
from hyperflare_recipes.components.expert_placement import count_expert_steps, write_offload_placement


def decode_steps(model, prompts, max_new_tokens=256):
    """Yield the routed expert IDs of each decode step, with one sequence per step."""
    gates = [layer.mlp.gate for layer in model.model.layers if hasattr(layer.mlp, "gate")]
    routes = []
    hooks = [gate.register_forward_hook(lambda _m, _args, out: routes.append(out[-1].cpu())) for gate in gates]
    try:
        for input_ids in prompts:
            routes.clear()
            model.generate(input_ids, max_new_tokens=max_new_tokens)
            for i in range(0, len(routes), len(gates)):
                ids = torch.stack(routes[i : i + len(gates)])  # [layers, rows, top_k]
                if ids.shape[1] == 1:  # A prompt pass has a row for each token.
                    yield ids, 1
    finally:
        for hook in hooks:
            hook.remove()


counts = count_expert_steps(decode_steps(model, prompts), num_experts=num_experts)
write_offload_placement("placement.safetensors", counts)
```

```sh
.venv/bin/ignition export MODEL --gpus 0 --enable-offload \
  --offload-predictor none --offload-predictor-weights placement.safetensors
```

`prompts` holds tokenized prompts of batch size one and more than one token.
Recordings from another source work too: list layers in the model's packed order,
exclude shared experts, and give each step's IDs with its number of valid rows.
A step counts an expert once however many rows use it. A long prompt pass
requests nearly every expert, so it adds little to the ranking.

Each layer's share of the pool is proportional to its total count, and its
experts load from the highest count down. Every layer needs at least one
request. The same table works for any mix of expert sizes and on every rank. It
sets only the initial contents, and later replacement follows demand.

A table without predictor tensors works with `--offload-predictor none` or
`direct`. To keep a learned predictor, pass its checkpoint as `predictor=...`;
the output then holds that checkpoint with its placement replaced. Exports
record the table by path, so `write_offload_placement` refuses to overwrite a
file.

## Official recipe catalog

All 30 recipes registered in
[`hyperflare_recipes/recipes/__init__.py`](../hyperflare_recipes/recipes/__init__.py)
(context limits, default capacities, and links to family notes with
architecture, quirks, and qualification status):

| Family doc | Recipe (`aliases`) | TP | Context (page) | Defaults (`conc / chunk / spec`) | Vision / LP / Bench | Key recipe-specific flags |
| --- | --- | --- | --- | --- | --- | --- |
| [Qwen3.5 / Qwen3.8 / Qwen4](models/qwen38.md) | `qwen38` (`qwen3.8-flash`) | 1, 2, 4 | 262,144 (64; YaRN to 1M) | 32 / 4096 / 5 packed (128, `dflash2`) | Y / Y / N | `--mixed-prefill`, `--enable-offload`, `--force-moe-decode-a16`, `--shard-hyperconnections`, `--mtp-expert-quantization`, `--steering-sidecar`, `--expert-scale-compression`, `--online-mxfp8`, `--online-mxfp8-scope` |
| [Qwen3.5 / Qwen3.8 / Qwen4](models/qwen38.md) | `qwen4_35b` (`qwen4-35b-a3b`) | 1, 2, 4 | 1,048,576 (64) | 32 / 4096 / 5 packed (128, `dflash2`) | Y / Y / N | Same `Qwen38Parameters` as `qwen38` |
| [Qwen3.5 / Qwen3.8 / Qwen4](models/qwen38.md) | `qwen38_dense` (`qwen3.8-27b`, `qwen3.8-27b-qad`) | 1 | 262,144 (128) | 32 / 4096 / 7 packed (128, b=64) | Y / Y / Y | `--packed-prefill`, `--mixed-prefill` (with `--no-mtp`), `--online-mxfp8`, `--draft-head-quantization`, `--draft-checkpoint` |
| [Qwen3.5 / Qwen3.8 / Qwen4](models/qwen38.md) | `qwen35_dense` (`qwen3.5-4b`, `qwen3.5-2b`) | 1 | 262,144 (128) | 32 / 4096 / none | Y / Y / Y (prefill) | `--packed-prefill`, `--mixed-prefill`, `--online-mxfp8` |
| [Qwen3.5 / Qwen3.8 / Qwen4](models/qwen38.md) | `qwen35_9b` (`qwen3.5-9b`) | 1 | 262,144 (128) | 32 / 4096 / 15 packed (128, b=64, `dflash`) | Y / Y / Y | `--packed-prefill`, `--mixed-prefill` (with `--no-mtp`), `--online-mxfp8`, `--draft-head-quantization`, `--draft-checkpoint` |
| [Qwen3.5 / Qwen3.8 / Qwen4](models/qwen38.md) | `qwen35_08b` (`qwen3.5-0.8b`) | 1 | 262,144 (128) | 32 / 4096 / none | Y / Y / N | `--packed-prefill`, `--mixed-prefill`, `--online-mxfp8` |
| [DeepSeek](models/deepseek.md) | `deepseek41` (`deepseek-v4.1-flash`, `deepseek-v4.1-flash-1214`) | 1*, 2*, 3, 4*, 6 | 1,048,576 (128) | 32 / 4096 / 7 packed (128, `dspark`/`dfly2`) | Y / Y / N | `--enable-offload`, `--trellismx-duo-layout`, `--packed-prefill`, `--mla-compute-mode`, `--vocabulary-parallel-sampling`, `--row-shard-prefill`, `--row-shard-attention`, `--dcp`, `--dcp-degree`, `--steering-sidecar`, `--expert-scale-compression`, `--engram-quantization`, `--draft-*-quantization` |
| [DeepSeek](models/deepseek.md) | `deepseek4` (`deepseek-v4-flash`) | 2, 4 | 1,048,576 (256) | 32 / 4096 / 5 packed (128, b=64) | Y / Y / N | `--draft-head-quantization`, `--markov-head-quantization`, `--no-stream-overlap` |
| [GLM 5.3](models/glm53.md) | `glm53` (`glm-5.3-flash`, `glm-5.3-flash-nvfp4`, `glm-5.3-flash-trellismx`, `glm-5.3-flash-trellismx-2375-qec`) | 1, 2, 4 (FP4/NVFP4); 4 (TrellisMX v1); 2, 4 (2375-QEC) | 1,048,576 (256) | 32 / 4096 / 5 rect (128, `mtp`/`dflash2`) | Y / Y / N | `--enable-offload`, `--row-shard-prefill`, `--row-shard-attention`, `--steering-sidecar`, `--online-mxfp8`, `--draft-*-quantization`, `--no-context-parallel` |
| [GLM 5.4](models/glm54.md) | `glm54` (`glm-5.4-nvfp4`) | 4, 8 | 1,048,576 (64) | 32 / 4096 / 5 rect (128) | Y / Y / N | `--enable-offload`, `--language-model-only`, `--paged-swa`, `--compress-expert-scales`, `--host-embedding`, `--draft-*-quantization`, `--native-dense-activations` |
| [Kimi](models/kimi.md) | `kimi3` (`kimi-k3-mxfp4-csf`, `kimi-k3`, `kimi-k3-dspark`) | 16 | 1,048,576 (128) | 32 / 4096 / 7 packed (128, b=64) | Y / Y / N | `--enable-offload`, `--row-shard-prefill`, `--online-mxfp8`, `--expert-scale-compression`, `--no-context-parallel` |
| [Kimi](models/kimi.md) | `kimi31` (`kimi-k3.1-pro`) | 8, 16 | 1,048,576 (128) | 32 / 4096 / 7 packed (128, `dspark`/`dflash2`) | Y / Y / Y | `--enable-offload`, `--dcp-size`, `--row-shard-prefill`, `--online-mxfp8`, `--online-mxfp8-scope`, `--draft-*-quantization` |
| [Ling 3.3](models/ling33.md) | `ling33` (`ling-3.3-flash`) | 4, 8, 16 | 1,048,576 (256; 512–4096 with DCP) | 32 / 4096 / none | N / Y / N | `--dcp-size`, `--no-context-parallel`, `--native-dense-activations` |
| [Inkling 2](models/inkling2.md) | `inkling2` (`inkling-2-small-nvfp4`) | 4 | 1,048,576 (128) | 8 / 4096 / 7 packed (128, b=64) | Y / N / N | `--packed-prefill`, `--row-shard-prefill`, `--expert-scale-compression`, `--online-mxfp8`, `--draft-*-quantization` |
| [Inkling 2](models/inkling2.md) | `inkling2_mini` (`inkling-2-mini`, `tml-d24-varloop-research`) | 1 | 1,048,576 (128) | 8 / 8192 / 7 packed (64, `dflash2`) | Y / N / N | `--packed-prefill`, `--expert-scale-compression`, `--online-mxfp8`, `--draft-*-quantization` |
| [Inkling 2](models/inkling2.md) | `inkling2_parallax` (`inkling-2-small-parallax`) | 1 | 1,048,576 (64) | 32 / 8192 / 7 packed (256, b=32) | Y / N / N | SM103 GB300 single-GPU Parallax (`--draft-head-quantization`, `--markov-head-quantization`) |
| [Nemotron](models/nemotron.md) | `nemotron_h` (`nemotron-bolt-24gb`, `nemotron-3.5-super-vl-nvfp4`) | 1 (Bolt), 1–2 (Super VL) | 262,144 (128) | 32 / 4096 / 7 packed (128, b=64) | Y / Y / Y | `--no-stream-overlap`, `--native-dense-activations` |
| [Nemotron](models/nemotron.md) | `nemotron_parse` (`nemotron-3.5-parse`, `nemotron-parse`) | 1 | 16,384 (128) | 64 / 4096 / 1 rect (128) | Y / N / N | `--online-mxfp8`, `--online-mxfp8-scope`, `--native-dense-activations` |
| [MiMo V2](models/mimo_v2.md) | `mimo_v2` (`mimo-v2.6-pro-mopd`, `mimo-v2.6-flash-mopd`, `mimo-v2.6-flash-rl`) | 2, 4, 8 (Pro); 2, 4 (Flash) | 1,048,576 (128) | 32 / 4096 / 7 packed (128, b=64) | Y / Y / N | `--native-dense-activations` |
| [Step-5](models/step5.md) | `step5` (`step5-preview-nvfp4`) | 4, 8, 16 | 1,048,576 (128) | 32 / 4096 / 3 rect (128) | Y / Y / N | `--expert-scale-compression`, `--no-stream-overlap` |
| [MiniMax M3](models/minimax_m3.md) | `minimax_m3` (`minimax-m3-1-flash`) | 4 | 1,048,576 (128) | 32 / 4096 / 5 packed (128, b=64) | Y / N / N | `--expert-scale-compression`, `--no-stream-overlap` |
| [Ergo](models/ergo.md) | `ergo` (`ergo`, `ergo-mxfp8`) | 4, 8, 16 | 1,048,576 (128) | 8 / 4096 / 8 packed (128, b=64) | N / Y / N | `--no-stream-overlap`, `--native-dense-activations`, `--steering-sidecar` |
| [Ergo](models/ergo.md) | `ergo_parallax` (`ergo-parallax`) | 1 | 1,048,576 (128) | 8 / 4096 / 7 packed (64, b=64) | N / Y / N | SM103 GB300 single-GPU Parallax (`--sm103-split-tier`, `--sm103-config`, `--sm103-split-scale-max-clamp-delta`, `--sm103-split-scale-max-clamped-scales`, `--native-dense-activations`) |
| [Gemma 4 & Muse](models/gemma4-and-muse.md) | `gemma4` (`gemma-4-{e2b,e4b,12b,26b-a4b,31b}[-nvfp4]`) | 1, 2, 4 | 262,144 (128) | 4 / 4096 / 5 rect (derived) | Y (E2B/E4B/26B/31B) / Y / N | `--packed-prefill`, `--mixed-prefill`, `--language-model-only`, `--native-dense-activations` |
| [Gemma 4 & Muse](models/gemma4-and-muse.md) | `muse_glimmer` (`muse-glimmer-1.5-30b-nvfp4`) | 1, 2 | 1,048,576 (128) | 4 / 2048 / 7 packed (64, b=16, `dflash2`) | Y / Y / N | `--draft-body-quantization`, `--draft-head-quantization`, `--kv-cache-dtype`, `--language-model-only`, `--native-dense-activations`, `--online-mxfp8`, `--steering-sidecar` |
| [Gemma 4 & Muse](models/gemma4-and-muse.md) | `muse_spark` (`muse-spark-open-nvfp4`) | 8 | 262,144 (128) | 4 / 4096 / 7 packed (32, b=64) | N / Y / N | `--native-dense-activations` |
| [Mistral 5](models/mistral.md) | `mistral5` (`nemochonk-nano`, `mistral5`, `nemochonk-flash`, `mistral5-flash`, `nemochonk-flash-pruned-mxfp4`, `mistral5-flash-pruned-mxfp4`) | 1, 2, 4 (Nano); 1*, 2*, 4, 8 (Flash); 4 (Pruned Flash; 1, 2, 4 SM103) | 1,048,576 (64; 128/256 with DCP) | 8 / 4096 / 3 rect (64) | Y / N / N | `--packed-prefill`, `--mixed-prefill`, `--enable-offload`, `--expert-scale-compression`, `--moe-w2-compact`, `--dcp-size`, `--gdp-quantization`, `--dense-quantization`, `--lm-head-quantization`, `--draft-head-quantization`, `--mtp-overlay`, `--mtp-local-window`, `--native-dense-activations`, `--no-stream-overlap`, `--no-context-parallel`, `--steering-sidecar` |
| [Dots.OCR](models/dots_ocr.md) | `dots_ocr` (`dots-ocr`) | 1 | 16,384 (128) | 32 / 4096 / none | Y / N / N | `--online-mxfp8`, `--online-mxfp8-scope`, `--language-model-only`, `--image-concurrency`, `--native-dense-activations` |
| [OvisOCR3](models/ovis_ocr3.md) | `ovis_ocr3` (`ovis-ocr3`) | 1 | 32,768 (128) | 64 / 4096 / none | Y / N / N | `--online-mxfp8`, `--online-mxfp8-scope`, `--native-dense-activations` |
| [Voxtral](models/voxtral.md) | `voxtral` (`voxtral-mini-3b-2507`, `voxtral-small-24b-2507`) | 1, 2, 4 | 32,768 (128) | 8 / 4096 / none | N (audio) / N / N | `--max-audio-chunks`, `--online-mxfp8`, `--kv-cache-dtype`, `--native-dense-activations` |

`*` `deepseek41` native TP1/TP2 require `--enable-offload` (except resident TP2 with TrellisMX sidecars or explicit SM103 TP1), and `mistral5` (`nemochonk-flash`) TP1/TP2 require `--enable-offload`; EXL3 `mul1` checkpoints support resident TP1, TP2, TP3, and TP6 on SM120/SM121 (TP4 excluded by 128-channel Hadamard alignment; presently qualified on SM121 TP2). `LP` = `--prompt-logprobs`; `Bench` = `ignition bench` support.
