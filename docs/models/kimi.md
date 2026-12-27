# Kimi K3 and K3.1 Pro recipes

Both are 93-layer decoders combining KDA, latent attention, AttnRes, latent SiTU
MXFP4 experts (compressed CSF scales during loading), and the MoonViT vision
encoder (65,536 patches per active feature window, multi-window chunked
prefill). Both bundle project-code segmented XTML templates
(`hyperflare_recipes/recipes/{kimi3,kimi31}/assets/chat_template.jinja`) with
reasoning always enabled and effort defaulting to `max` (`low`, `high`, `max`).
On Linux 16-rank exports, set `ulimit -Sn 65536` in the export shell.

## `kimi3` (`kimi-k3-mxfp4-csf`, `kimi-k3`, `kimi-k3-dspark`)

- **Checkpoints (TP16, 1,048,576-token context, 128-token pages,
  `SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1)`):**
  - `kimi-k3-mxfp4-csf`: local `/data/models/Kimi-K3-MXFP4-CSF` (1,388.6 GiB
    stored / 1,396.0 GiB device).
  - `kimi-k3`: `moonshotai/Kimi-K3@2496450e` (1,453.7 GiB stored / 1,396.0 GiB
    device; compresses native MXFP4 block scales at load).
  - `kimi-k3-dspark`: local `/data/kimi-k3-dspark` (embedded `dspark/` draft).
- **Speculation:** `RedHatAI/Kimi-K3-speculator.dspark@38a88101` (or embedded
  `dspark/`), 5 causal Qwen3 layers with 2,048-token BF16 KV windows tapping
  AttnRes mixtures before layers 24/48/72/88/92, defaulting to 7 drafts (128-row
  packed cap, 64-graph budget, adaptive verification without the draft's
  confidence head).
- **Flags (`Kimi3Parameters`):** `--online-mxfp8` converts KDA inputs/gates/out,
  MLA latent/gate/Q/O, shared experts, MoE latent up/down, and DSpark
  context/attention/MLP projections (keeping BF16 activations and retaining
  checkpoint precision for batched K/V, routers, dense layer 0, embeddings,
  vocab head, and MoonViT). Also accepts `--enable-offload`,
  `--row-shard-prefill`, `--expert-scale-compression`, `--no-context-parallel`,
  `--no-stream-overlap`, `--native-dense-activations`, `--bpe-shadow-guard`
  (opt-in multilingual byte-level BPE split-prefix shadow logit suppression,
  with `--bpe-shadow-penalty`, `--bpe-shadow-gap-min`, and
  `--bpe-shadow-max-tail-r`; activates on unconstrained requests with
  `temperature=1.0` and `0 < top_p < 1`, so on `kimi3` it applies when a
  request sets `top_p < 1.0` and no-ops at the `top_p=1.0` default), and
  `--think-close-guard` (with optional `--think-close-min-tokens N` and
  `--think-close-penalty DELTA`).

## `kimi31` (`kimi-k3.1-pro`)

- **Checkpoint and topology:** `moonshotai/Kimi-K3.1-Pro@d9e99b07` (1,454.0 GiB
  stored / 1,401.9 GiB device, TP8 or TP16 on one host, 1,048,576-token context,
  128-token local pages = 2,048 global tokens at DCP16,
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1)`). Combines 69 KDA
  and 24 sparse latent-attention layers (unrotated index Q/K with `rms_norm_eps=1e-5`,
  power-of-two query scales, `max(absmax, 1e-4)/448` FP32 key scales). Supports
  `ignition bench kimi-k3.1-pro`.
- **Context parallelism and sparse candidate exchange:** Supports hybrid
  decode context parallelism (`--dcp-size 4|8|16`). With compiled forwards,
  speculation, and `--autotune-effort default|audit`, single-request
  decode/verification benchmarks replicated vs owner-selected candidate
  exchanges (logged under `candidate_compositions`), and 4-row verification on
  DCP16 also benchmarks direct rank-local KV selection over PCIe when FlashInfer
  exposes an eligible channel. At `--prefill-chunk-size 4096`, prefill stages
  owner-encoded latent/index history locally (`576 MiB` latent + `132 MiB` index
  invocation-local tensors at 1M context), distributes index queries, and
  benchmarks peer-visible candidate folding (`2 MiB`/rank per 128-query slice)
  vs all-rank gather; `--prefill-chunk-size 2048` processes 128-query slices
  using a `144 MiB` selected-record workspace (`tests/recipes/test_kimi_prefill_histories.py`).
- **Online MXFP8 scopes:** `--online-mxfp8` converts only fused target KDA
  inputs by default (keeping sparse indexer BF16 even when enabled). Pass
  `--online-mxfp8-scope all` (with DFlash2 or GQA DSpark) to convert all
  eligible target and draft projections (attention, shared experts, MoE latents,
  draft QKV/context).
- **Speculative methods (all require 16 ranks):**
  - **Default (`Inferact/Kimi-K3.1-Pro-DSpark-preview@6a2ef20a`):** 5-layer
    causal full-context MLA tapping residual block sums after layers
    75/79/83/87/91 (interleaved YaRN factor 32, theta 1,000,000, explicit
    `attn_factor` canceling rotary gain to `1.0`), 1,152-byte BF16
    accepted-history latent records by default (`--draft-kv-dtype fp8` selects
    576-byte unit-scale E4M3 records; private proposals stay BF16), rank-512
    Markov head. E4M3 draft history requires numerical parity and acceptance
    qualification before it can become the default. Rejects
    `--draft-body-quantization` and `--draft-head-quantization`. Kimi K3's Red
    Hat draft is incompatible.
  - **`--speculative-method dspark` (`Inferact/Kimi-K3.1-Pro-DSpark@e4e6e626`):**
    5-layer GQA draft with 2,048-token sliding windows; supports
    `--draft-head-quantization nvfp4|mxfp8` and `--markov-head-quantization fp8`
    (replicates row-scaled transition matrix on each rank to avoid per-step
    vocab exchanges at concurrency 1).
  - **`--speculative-method dflash2` (`RadixArk/Kimi-K3.1-Dflash2-Preview@ea257b38`):**
    AttnRes feature taps, grouped block convolutions, block-causal MLA over an
    FP8 accepted-context ring; supports `--draft-body-quantization mxfp8`
    (independent of `--online-mxfp8`) and `--draft-head-quantization nvfp4|mxfp8`.
    Qualified at component/draft-body level (`tools/kimi31_draft_probe.py`);
    complete speculative rounds and serving remain open in
    [docs/TODO.txt](../TODO.txt).
- **Other flags:** `--enable-offload`, `--row-shard-prefill`,
  `--expert-scale-compression`, `--no-stream-overlap`,
  `--native-dense-activations`, `--bpe-shadow-guard` (with
  `--bpe-shadow-penalty`, `--bpe-shadow-gap-min`, and
  `--bpe-shadow-max-tail-r`; active at `kimi31`'s default `temperature=1.0`,
  `top_p=0.95` and any unconstrained request with `0 < top_p < 1`), and
  `--think-close-guard` (`--think-close-min-tokens N`, default `192`;
  `--think-close-penalty DELTA`, default `-10.0`). When `--think-close-guard`
  is enabled, each continuation row adds one 256-byte-aligned
  `think_close_state` integer (`+256` bytes per state row) and a persistent
  `uint8[163840]` syntactic boundary and UTF-8 LUT to penalize premature
  mid-sentence `<|close|>` (`163588`) emissions inside `<|open|>think<|sep|>`
  without modifying other tokens, response/tool channels, or Helios contracts.
  When omitted, export layout, weights, graphs, and serving behavior are
  unchanged.
