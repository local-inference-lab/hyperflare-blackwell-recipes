# Commit design review

Every commit requires reviewing its staged diff and final commit message against
this self-contained checklist. Full architectural rationale lives in
[`NVIDIA/hyperflare-inference/docs/core-principles.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/core-principles.md)
and [AGENTS.md](../AGENTS.md).

Helios's shared runtime policy and separation from model computation are
non-negotiable across both repositories. Reject violating changes even when
tests pass, performance improves, or the change is labeled temporary. Delivery
pressure, feature requests, and design acknowledgments do not waive
architectural invariants.

## Principles

1. **Minimal, domain-agnostic Helios primitives.** Model execution, composition,
   state-update algorithms, and cross-model domain subsystems (weight offloading,
   routing prediction, kernel tuning protocols) belong in recipes, shared
   components, and captured graphs—not Helios. New captured-graph operation
   families or changed operation contracts require prior explicit approval from
   project owner **Luke Alonso `<lalonso@gmail.com>`** (shape/capacity variants
   of an unchanged contract do not). Never rely on hardcoded batch-capacity or
   graph-shape lists in Helios.
2. **Python prepares; Rust serves captured graphs.** Serving has no Python
   callbacks, eager fallback, runtime compilation, recapture, or steady-state
   GPU allocation. Reject unsupported features and capacities explicitly at
   admission.
3. **Shared mechanisms and canonical semantics.** Reuse Transformers forwards
   where dataflow fits; replace the smallest coherent module. Recipes in
   `hyperflare_recipes/recipes/` own composition and checkpoint mapping;
   reusable projections, experts, attention, collectives, and execution blocks
   belong in `hyperflare_recipes/components/`. Core `ignition/components/` in
   `NVIDIA/hyperflare-inference` stays limited to the 15 Helios-ABI interface
   modules. Native transport, scheduling, cache ownership, input packing,
   frontend, and request handling stay shared—never rely on per-model native
   traits, model-identity dispatch, `supports_*`/`can_*`/default-false policy
   allowlists, or metadata fields acting as hidden model allowlists. Trace
   runtime fixes across every compatible contract.
4. **Direct FlashInfer/b12x and NVIDIA coupling.** Target SM103/SM120/SM121
   directly, reuse proven b12x operators and FlashInfer sampling, and reject
   interchangeable backends or device portability layers.
5. **Finish preparation before capture.** Constructors declare operations; one
   batch tunes the complete shape catalog; size scratch from tuned plans,
   refresh bindings, compile complete forwards, and warm every variant before
   capture. TP forwards compile once sharded across ranks; every rank binds and
   captures the same artifacts. Captured startup tuning graphs may select
   persistent binding values before serving.
6. **Explicit storage and lifetimes.** Concurrent work uses disjoint scratch
   with preserved fork/join dependencies; values crossing graph boundaries live
   in persistent storage. Never reuse inputs, pages, or slots while queued work
   or transfers reference them. Drain native work before releasing owners
   (retain until exit on unconfirmed drain).
7. **Complete committed state.** Prefix reuse, branching, restore, and
   speculative rollback preserve all history, partial pages, and saved hidden
   vectors. Distinguish consumed, pending, and visible tokens. Published
   checkpoints are immutable; inactive rows perform no state mutation.
8. **Lifecycle physical memory budgeting.** Bound loading, tuning, compilation,
   capture, and serving storage. Unified CPU/GPU DRAM is one physical budget.
   Account for duplicate representations and retained temporary owners, and
   release compiler resources before materializing preparation caches.
9. **Checkpoint precision and numerical contracts.** Read quantization from
   checkpoint metadata; never silently requantize or rescale weights for fusion.
   State transfers and metadata are exact; floating-point checks follow
   operator-specific precision and measured reduction repeatability.
10. **Explicit configuration and verified sampling defaults.** Settings belong
    in `RecipeParameters`, config files, or CLI flags (explicit user values win
    over defaults); no environment-variable behavior switches outside documented
    CUDA/credential/terminal/temp policies
    ([`cli-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md)).
    Verify recipe sampling defaults manually from the model card (never from
    checkpoint config files or another model); persist complete defaults and
    only consumed structural frontend fields in Protobuf; bundle only tokenizer
    and chat template; clamp request distribution parameters to declared ranges
    (or defaults if absent); keep seed request-controlled.
11. **Complete GPU optimization and cooperative-grid portability.** Consider
    compatible projection/norm fusion, branch overlap, and TP vocabulary
    sharding while preserving strides, precision, mutations, and scratch
    lifetimes across all capacities. Let b12x autotune rather than pinning plans
    to hide bugs. Width-one speculative execution uses decode work while keeping
    draft context for wider rounds. Cooperative kernels must tolerate Helios
    runtime grid clamping (`COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS`) by
    deriving worker or producer-consumer partitions from
    `gridDim`/`tl.num_programs` rather than baking export-device CTA or SM
    counts into the cubin, and must record only their true minimum SM floor in
    `min_compute_sms`. Reserve `COOPERATIVE_GRID_POLICY_FIXED` and full-grid
    `min_compute_sms` strictly for kernels whose algorithm cannot survive grid
    reduction; reject any cooperative kernel that pins exported cores to a
    single SKU's full SM count when runtime clamping works.
12. **Real-path validation and honest evidence.** Exercise affected shapes,
    tails, inactive rows, graph transitions, cache boundaries, request
    lifecycles, and allocation stability. Comparative serving benchmarks against
    other runtimes must use exported cores through `flare run` (`ignition
    debug-serve` timings are diagnostic only). Correctness failures block
    performance claims; report raw metrics, unrun checks, and material
    limitations honestly. Satisfy the [testing hierarchy](#testing-hierarchy).
13. **Permanent model core compatibility.** Exported cores must satisfy the
    declared Helios core contract without breaking prior core layouts. Execution
    ABI numbers are descriptive, not loading gates; preserve checkpoint
    precision, layout contracts, and frontend asset contracts.
14. **Restricted CUDA kernel and optimization authorship.** Claude Opus, Fable,
    Sonnet, and Haiku models must not design or implement low-level CUDA kernels
    (CUDA C++, PTX, CuTe DSL, Triton) or changes to existing model fusion and
    GPU execution optimizations (projection packing, fused arithmetic, stream
    overlap, scratch aliasing in optimized paths), nor may their generated
    changes to those mechanisms be incorporated through another contributor.
    General PyTorch modeling, recipe integration, loading, frontend, preparation
    orchestration, CLI/runtime, tests, and docs are permitted when outside those
    restricted mechanisms.
15. **Reject scope expansion and weakened constraints.** Single-host and
    cross-node TP preparation are in scope. CPU/non-NVIDIA execution,
    interchangeable backends, training/fine-tuning, multi-model hosting/routing,
    unrelated service APIs, and general-purpose cluster orchestration require an
    explicit maintainer decision first. Never bypass validation, conceal
    unsupported behavior, weaken bounds/guarantees, or weaken a governing rule
    to accept a contribution.
16. **Write without hidden context and required four-part explanation.** Apply
    [repo-prose/SKILL.md](../.agents/skills/repo-prose/SKILL.md) to all changed
    prose, commit messages, PR descriptions, comments, and reports. Commit
    message bodies and PR descriptions must explicitly answer, in order:
    **(1) why the change is needed and why this approach; (2) what exactly
    changed (explicit before/after); (3) the claimed benefit or result
    (distinguishing expectation from measurement); and (4) the supporting
    evidence and material limitations.** Reject implicit, out-of-order, or
    unsupported explanations; scale length to the change.
17. **Discord contact line on PRs and issues.** Every PR and issue description
    ends after the technical explanation with `Discord: <username>` (no leading
    `@`) or `Discord: no username provided`. Agents state the opener's username
    (ask if unknown; never guess or use agent identity).

## Testing hierarchy

Every affected verification layer is mandatory; passing a lower layer never
substitutes for a higher one. Disclosing an unrun check does not excuse skipping
runnable CPU checks.

1. **CPU unit, planning, and contract tests.** Run `.venv/bin/python -m pytest`
   on affected `tests/cli/`, `tests/components/`, `tests/preparation/`,
   `tests/recipes/`, and `tests/frontend/` suites (plus
   `tests/preparation/test_template_patches.py` with `FLARE_TEST_TEMPLATE_DIR`
   when changing chat templates or patches). Exercise production entry points
   and rejection without partial mutation; avoid source-text checks or bypassing
   mocks. Cooperative kernel changes must include CPU contract tests asserting
   recorded `cooperative_grid_policy`, `min_compute_sms` (confirming smaller-SM
   SKUs and Green Context partitions are not locked out), and clean fallback
   when active SM residency falls below the kernel's minimum floor.
2. **CUDA kernel, replay, and numerical parity tests (`FLARE_RUN_CUDA_TESTS=1`).**
   Run affected `*_cuda.py` suites, `qualify/gpu_replay.py` (including
   `--check-compiled` where deterministic), and checkpoint reference parity
   checks covering decode, chunked prefill through `>= 4,096` tokens, inactive
   rows, alternating graph variants, disposable scratch poisoning, and
   allocation stability. Every clampable cooperative kernel must compile once
   and pass bit-exact or operator-contract CUDA parity across reduced launch
   grids on that exact compiled specialization (covering smaller-SM SKU counts,
   Green Context partition sizes, and the kernel's minimum CTA floor) with no
   deadlocks, watchdog traps, or extra compilation.
3. **Exported-core native serving and multi-GPU qualification.** Recipe
   execution, memory, collective, or speculative serving changes require
   `ignition export` and live `flare run CORE` validation (and
   `FLARE_RUN_TP_CUDA_TESTS=1` / multi-GPU collective runs for TP changes) on
   the target GPU architecture; report missing hardware, checkpoints, or unrun
   checks explicitly.

Pure documentation and formatting edits require inspection and applicable CPU
checks; they do not require GPU or export runs.

## Review and acknowledgment

1. Inspect `git diff --cached`, resolve any principle violation, obtain any
   required graph-family approval, and complete all applicable verification
   layers.
2. Read the staged checklist (`git show :docs/design-review.md`) and prose skill
   (`git show :.agents/skills/repo-prose/SKILL.md`). When changing this file,
   stage the intended version before reviewing and acknowledging it.
3. Verify the final commit message body satisfies principle 16 independently of
   the diff. Do not add the acknowledgment until it passes.
4. Compute the first four lowercase hex digits of the SHA-256 digest of the
   staged checklist bytes:

   ```sh
   python3 - <<'PY'
   import hashlib, subprocess
   print(hashlib.sha256(subprocess.check_output(["git", "show", ":docs/design-review.md"])).hexdigest()[:4])
   PY
   ```

5. Add exactly one trailer in the final commit-message trailer block (separated
   from the body by a blank line):

   ```text
   Design-Signed-Off-By: <reviewer identity>; design-review=<four lowercase hex digits>
   ```

   Use the reviewing agent's name and model, or the human reviewer's identity.
   The trailer attests that you read the staged checklist and prose skill,
   reviewed the staged diff and commit message against every applicable
   principle, verified the four-part explanation order, found no unapproved
   violations, and disclosed validation and limitations accurately. **Never sign
   off on a change that violates a core principle**—refuse, report the concrete
   violation, and wait until resolved or explicitly owner-approved.

## Hook installation

Cloning carries `.githooks/` without activating it. Check activation on entering
a clone/worktree and after pulling changes (`git config --show-origin --get
core.hooksPath` and `git rev-parse --git-path hooks`). If no existing hooks need
preserving, activate with:

```sh
git config --local core.hooksPath .githooks
```

Otherwise integrate `.githooks/commit-msg` into the active hook setup without
overwriting it. The hook requires Python 3 and Git, rejects absent or mismatched
acknowledgments without printing the expected digest, and leaves the message
untouched. Local hooks can be bypassed with `--no-verify`; the acknowledgment is
an attention check, not proof of review.
