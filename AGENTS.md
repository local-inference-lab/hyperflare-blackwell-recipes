# Working on Hyperflare Recipes

Hyperflare Recipes (`local-inference-lab/hyperflare-recipes`) holds the official
model recipes, reusable PyTorch and b12x/Triton model components, operator-tuning
fixtures, numerical references, qualification drivers, and model test suites for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).
Repository layout:

- `hyperflare_recipes/recipes/`: 34 official model recipes across 26 packages
  (`deepseek4`, `deepseek41`, `dots_ocr`, `ergo`, `ergo_parallax`, `gemma4`,
  `glm53`, `glm54`, `inkling2` including `inkling2_mini`, `inkling2_parallax`,
  `kimi3`, `kimi31`, `ling33`, `mimo_v2`, `minimax_m3`, `mistral5`,
  `muse_glimmer`, `muse_spark`, `nemotron_h`, `nemotron_parse`,
  `nemotron_retrieval` (`nemotron_3_5_embed_1b`, `nemotron_3_5_rerank_1b`,
  `nemotron_3_5_embed_8b`, `nemotron_3_5_rerank_8b`), `ovis_ocr3`, `qwen38`
  including `qwen4_35b`, `qwen38_dense` including `qwen35_dense`, `qwen35_9b`,
  and `qwen35_08b`, `step5`, `voxtral`).
- `hyperflare_recipes/components/`: reusable b12x, Triton, and CUDA model blocks
  and collective wrappers (independent of any rigid model framework).
- `hyperflare_recipes/parameters.py`, `hyperflare_recipes/cli.py`: shared
  recipe-domain `ParameterGroup` definitions and the `ignition` CLI wrapper
  calling `ignition.cli.main(...)` from `NVIDIA/hyperflare-inference`.
- `hyperflare_recipes/fixtures/`, `hyperflare_recipes/reference/`: operator-tuning
  fixtures and numerical reference implementations.
- `qualify/`, `tests/`, `scripts/`, `tools/`: GPU qualification drivers,
  component benchmarks, and model/recipe test suites.
- `NVIDIA/hyperflare-inference` owns the Helios Rust runtime (`helios/`), `flare`
  and `flare-cli` binaries, `flare_heliopause` (`heliopause/`), and recipe-free
  core `ignition/` (including the 15 Helios-ABI modules in `ignition/components/`,
  such as `roce` and `async_transfer`).

## Required setup, commit review, and prose rules

On entering a clone or worktree, and after pulling changes, read this file,
[docs/design-review.md](docs/design-review.md), and
[.agents/skills/repo-prose/SKILL.md](.agents/skills/repo-prose/SKILL.md). Enable
`.githooks/commit-msg` per
[hook installation](docs/design-review.md#hook-installation) while preserving
any active hooks, and complete the staged-diff review before every commit.

Apply [.agents/skills/repo-prose/SKILL.md](.agents/skills/repo-prose/SKILL.md)
to all documentation, comments, docstrings, names, errors, commits, PRs,
issue/review comments, plans, and agent reports. Every repository document has
one or both purposes: specifying architecture or instructing agents how to work
in the repository. Mark unimplemented specs `designed, not implemented`, state
support as present qualification, track unresolved recipe/component work in
[docs/TODO.txt](docs/TODO.txt), and never add defect reports, investigation logs,
run journals, or development audit/receipt/provenance bundles.

Every delegated task must include the resolved absolute path of
`.agents/skills/repo-prose/SKILL.md`, require the delegate to read and follow
it, and pass that requirement to further delegates. Review returned prose before
incorporating or publishing it.

## Required PR descriptions and contact

Every PR description (and commit body per
[design-review.md](docs/design-review.md)) must stand on its own without the
diff or conversation and answer four questions **in this exact order**:

1. **Why is this change proposed?** State the affected workflow, concrete
   defect/cost/missing capability, why it matters, and the
   dataflow/ownership/execution constraint making this approach valid.
2. **What exactly changed?** Name affected components and give an explicit
   before/after description of behavior, numerical, compatibility, and lifetime
   changes.
3. **What benefit or result is claimed?** Distinguish expectations from
   measurements; state headline comparisons, metric direction, scope, and
   limitations without attributing combined-stack gains to one PR.
4. **What evidence supports those claims?** Connect each material claim to
   tested behavior, baseline/reference, configuration, results, skipped checks,
   and concrete reproduction commands. Never invent evidence.

Keep a clear hierarchy (central design and principal risks before details; avoid
exhaustive file/buffer/test inventories), resolve internal shorthand and
stacked-PR dependencies, and omit empty process assurances ("reviewed", "ready
to ship"). Scale length to the change; fixed headings are not required.

End every PR and issue description after the technical explanation with a
contact line giving the opener's Discord username without a leading `@` (for
example `Discord: example_user`) or `Discord: no username provided`. Never omit
the line; an agent uses the person it acts for (asking when unknown, never
guessing or using its own identity).

## Scope, architecture, and boundaries

Hyperflare Recipes prepares checkpoints on NVIDIA SM103/SM120/SM121 GPUs through
FlashInfer/b12x and captured CUDA graphs for serving by Helios. Both single-host
and cross-node TP preparation (`ignition export --ranks` / `ignition join`) are
in scope. Every contribution must address an explicit maintainer request,
demonstrated defect, measured performance/memory issue, or inaccurate
documentation.

- **Non-negotiable boundaries:** Follow all seven architectural principles in
  [`NVIDIA/hyperflare-inference/docs/core-principles.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/core-principles.md):
  minimal domain-agnostic Helios primitives, Python prepares / Rust serves
  captured graphs (no Python callbacks, eager fallback, runtime compilation,
  recapture, or steady-state GPU allocation), declarative `PreparedContract`
  with shared runtime policy and no `supports_*`/`can_*` or hidden model
  allowlists, explicit state/lifetimes/unified DRAM budgets, direct
  SM103/SM120/SM121 + FlashInfer/b12x coupling, permanent backward model core
  compatibility, and explicit configuration. Reject unapproved scope expansion
  (CPU/non-NVIDIA backends, interchangeable backends, training/fine-tuning,
  multi-model hosting/routing, unrelated APIs, general cluster orchestration),
  weakened guarantees, unsupported abstractions/churn, and mock/source-text-only
  tests. Neither feature requests, passing tests, flags, temporary paths, nor
  design acknowledgments waive architectural invariants; recommend rejection
  rather than rescuing violations.
- **Repository boundaries:**
  - New captured-graph operation families or changed operation contracts require
    prior explicit approval from project owner Luke Alonso (`lalonso@gmail.com`).
  - Keep model-specific composition, checkpoint mapping, state layouts, and
    graph preparation in `hyperflare_recipes/recipes/` and reusable b12x/Triton
    building blocks in `hyperflare_recipes/components/`. Core `ignition` in
    `NVIDIA/hyperflare-inference` stays recipe-free (`ignition/components/`
    holds only the 15 Helios-ABI modules).
  - Never read environment variables as feature toggles, tuning overrides, or
    debug switches; configuration lives in `RecipeParameters`, `config.toml`, or
    CLI flags ([CLI design](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md)).
    Test variables (such as `FLARE_RUN_CUDA_TESTS`) must not alter code under
    test.
  - Cooperative kernels must tolerate Helios runtime grid clamping
    (`COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS`), deriving worker or
    producer-consumer splits from `gridDim`/`tl.num_programs` and recording only
    their true minimum SM floor in `min_compute_sms` so cores exported on larger
    SKUs load on smaller-SM SKUs and CUDA Green Context partitions. Reserve
    `COOPERATIVE_GRID_POLICY_FIXED` strictly for algorithms that cannot tolerate
    grid reduction; see
    [cooperative kernels and SM-count portability](docs/model-development.md#reusable-model-components)
    for the `ignition.runtime_patches.static_triton` registration helpers and
    clamped-grid verification requirements.

## CUDA kernel and model optimization authorship

Claude Opus, Fable, Sonnet, and Haiku models are not reliable for low-level
kernel changes in this project. Do not use them to design or implement low-level
CUDA kernels (CUDA C++, PTX, CuTe DSL, Triton) or changes to existing model
fusion and GPU execution optimizations (projection packing, fused arithmetic,
stream overlap, scratch aliasing in optimized model paths), and do not
incorporate their generated changes to those mechanisms through another
contributor or agent. General PyTorch modeling, recipe integration, checkpoint
loading, frontend processing, preparation orchestration, CLI/runtime work,
tests, and documentation are permitted outside those restricted mechanisms.

## Choose guidance by task

Read the guidance for every affected task before implementing or running work
(for model-specific work, read only that family's note under `docs/models/`):

| Task | Required guidance |
|---|---|
| Set up `.venv`, export, or serve an official model | [Model preparation and catalog](docs/model-preparation.md), the affected family note in `docs/models/`, and [`flare` CLI design](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md); [`direct-execution.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/direct-execution.md) for `--direct` fault reproduction |
| Add or change a recipe, `RecipeParameters`, or shared component | [Recipe development](docs/model-development.md), [`flare` model development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md), and [`flare` preparation development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/preparation-development.md) |
| Diagnose or optimize GPU performance or fixed VRAM | [Recipe development](docs/model-development.md#qualification-and-performance-harnesses) and [`flare` GPU performance work](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/performance-work.md) |
| Change speculation, logprobs, prompt scoring, or packed prefill in recipes | [`mtp-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/mtp-design.md), [`logprobs-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/logprobs-design.md), [`packed-prefill-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/packed-prefill-design.md), and [recipe development](docs/model-development.md) |
| Change Helios runtime, core format, Protobuf metadata, or core `ignition` | Work in [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) following its `AGENTS.md`, [`model-contract.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/helios/model-contract.md), and [`manifest.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/helios/manifest.md) |

Sampling, chat-template, or prompt-renderer changes must satisfy
[recipe frontend assets](docs/model-development.md#sampling-and-frontend-assets)
and [`flare` prompt renderers and checkpoint boundaries](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md#prompt-renderers-and-checkpoint-boundaries).

## Build, export, and test

Synchronize the environment from the repository root (`pyproject.toml` installs
`ignition[prepare]`, `flare-heliopause`, FlashInfer `main`, and exact-pinned
PyTorch/CUDA wheels; see
[docs/model-preparation.md](docs/model-preparation.md#environment-setup) for
local co-development against sibling checkouts of `hyperflare-inference` or
`flashinfer`):

```sh
uv sync --extra test
.venv/bin/ignition export MODEL --gpus 0
.venv/bin/python -m pytest tests/cli -q
```

Serve exported cores with the native `flare` binary built from
`NVIDIA/hyperflare-inference` (`flare run CORE`). `ignition debug-serve`
(native, `--direct`, or `--eager`) is strictly diagnostic—never use it for
production serving or comparative runtime benchmarks. Native `debug-serve`
requires Heliopause built with `--features=qualification`; `--direct` does not.

GPU tests skip unless `FLARE_RUN_CUDA_TESTS=1`; TP tests also require
`FLARE_RUN_TP_CUDA_TESTS=1` and assigned `CUDA_VISIBLE_DEVICES`. Checkpoint,
core, and service tests read suite-specific variables (such as
`FLARE_INKLING2_MINI_SNAPSHOT`, `FLARE_API_TEST_URL`) and skip when unset—always
report skipped tests as unrun checks. Template patch tests
(`tests/preparation/test_template_patches.py`) require `FLARE_TEST_TEMPLATE_DIR`
populated by `tests/frontend/prepare_templates.py` in `NVIDIA/hyperflare-inference`.

When a correctness, fixed-VRAM, or performance deficiency appears in one model,
inspect shared components and equivalent paths across every affected recipe
before scoping the fix, following
[cross-model scratch planning](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/performance-work.md#cross-model-scratch-planning).
Track recipe/component follow-ups in [docs/TODO.txt](docs/TODO.txt); core
runtime, Helios, Heliopause, Selene, Orbit, CLI, and packaging items belong in
`NVIDIA/hyperflare-inference`'s `docs/TODO.txt`.
