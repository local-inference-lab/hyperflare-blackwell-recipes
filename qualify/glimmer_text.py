# SPDX-License-Identifier: Apache-2.0
"""Compare Muse Glimmer TP1 target logits with the checkpoint decoder.

Use separate reference files for the five-token decode probe and the
4,096-token prefill probe. The latter checks the last token of the prompt
after both a single prefill and two chunks spanning the sliding window.
"""

from pathlib import Path
import argparse
from dataclasses import replace
import os

from ignition.cli.config import Configuration
from ignition.cli import environment


def reference(snapshot, tokens, device, *, last_only=False):
    import json
    import torch
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerRMSNorm, MuseGlimmerTextDecoderLayer, MuseGlimmerTextRotaryEmbedding,
    )
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.reference.muse_spark import CheckpointReader
    from hyperflare_recipes.reference.qwen38_quant import (
        decode_nvfp4, nvfp4_linear_reference, read_nvfp4_projection, Nvfp4Projection,
    )

    reader = CheckpointReader(inspect_indexed_checkpoint(snapshot), device)
    cfg = MuseGlimmerConfig.from_dict(json.loads((snapshot / "config.json").read_text())).text_config
    cfg._attn_implementation = "eager"
    prefix = "model.language_model"
    rows = {}
    for token in dict.fromkeys(tokens):
        base = prefix + ".embed_tokens"
        sl = slice(token, token + 1)
        rows[token] = decode_nvfp4(
            reader.read(base + ".weight", sl), reader.read(base + ".weight_scale", sl),
            reader.read(base + ".weight_scale_2"),
        ).bfloat16()
    embeddings = torch.cat([rows[token] for token in tokens])[None]
    x = MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)(embeddings)
    pos = torch.arange(len(tokens), device=device)[None]
    rotary = MuseGlimmerTextRotaryEmbedding(cfg).to(device)(x, pos)
    kwargs = dict(config=cfg, inputs_embeds=x, attention_mask=None, past_key_values=None, position_ids=pos)
    masks = {"full_attention": create_causal_mask(**kwargs),
             "sliding_attention": create_sliding_window_causal_mask(**kwargs)}

    class Projection(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.data = read_nvfp4_projection(reader, name)

        def forward(self, values):
            return nvfp4_linear_reference(values, self.data).bfloat16()

    for i in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            layer = MuseGlimmerTextDecoderLayer(cfg, i)
        root = f"{prefix}.layers.{i}"
        for path, module in list(layer.named_modules()):
            if isinstance(module, torch.nn.Linear):
                owner, _, key = path.rpartition(".")
                setattr(layer.get_submodule(owner), key, Projection(f"{root}.{path}"))
        reader.install(layer, root)
        x = layer.eval()(x, attention_mask=masks[cfg.layer_types[i]], position_ids=pos,
                         position_embeddings=rotary if cfg.layer_rope_theta[i] else None)
        del layer
        if i % 8 == 7:
            print("Reference layers", i + 1, flush=True)
    norm = MuseGlimmerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight = torch.nn.Parameter(reader.read(prefix + ".norm.weight"), requires_grad=False)
    x = norm(x[0, -1:] if last_only else x[0])
    logits = []
    gain = reader.read("lm_head.weight_scale_2")
    for start in range(0, cfg.vocab_size, 4096):
        sl = slice(start, min(start + 4096, cfg.vocab_size))
        p = Nvfp4Projection(reader.read("lm_head.weight", sl), reader.read("lm_head.weight_scale", sl), gain, None)
        logits.append(nvfp4_linear_reference(x, p).bfloat16())
    values = torch.cat(logits, dim=-1) * cfg.output_multiplier
    return (torch.tanh(values / cfg.final_logit_softcapping) * cfg.final_logit_softcapping).float().cpu()


def check(model, tokens, expected, *, long_prefill=False):
    import torch
    from ignition.components.sampling import RequestAdmission, RUNNING

    forwards = next(v for v in model.resources if isinstance(v, dict) and "decode1" in v)
    buffers = model.buffers
    pool = forwards["decode1"].decoder.pool
    requests = forwards["decode1"].batch.requests

    def reset(ids):
        pool.clear_for_preparation()
        requests.generation.zero_()
        requests.status.zero_()
        requests.error_code.zero_()
        requests.pending_token.fill_(-1)
        requests.admit(0, RequestAdmission(generation=1, seed=17, max_new_tokens=8192), ids)
        for key in ("row_generations", "request_state_rows", "query_lengths", "token_ids", "frame_index",
                    "logprob_requested", "logprob_token_id_counts"):
            buffers[key].zero_()
        buffers["row_slot_ids"].fill_(-1)
        buffers["row_slot_ids"][0] = 0
        buffers["row_generations"][0] = 1
        buffers["request_state_rows"][0, 0] = 1
        buffers["live_rows"].fill_(1)
        buffers["sample_enabled"].fill_(1)
        buffers["page_tables"].fill_(-1)
        n = (len(ids) + 127) // 128
        buffers["page_tables"][0, :n].copy_(torch.arange(n, device="cuda", dtype=torch.int32))

    def run(name, ids, count):
        buffers["query_lengths"][0] = len(ids)
        buffers["submission_sequence"].fill_(count)
        if name.startswith("prefill"):
            buffers["token_ids"][:len(ids)].copy_(torch.tensor(ids, device="cuda"))
        else:
            requests.pending_token[0] = ids[0]
        got = forwards[name].observe()
        torch.cuda.synchronize()
        assert got["target.token_ids"][:len(ids)].tolist() == ids
        assert int(requests.status[0]) == RUNNING and int(requests.consumed_tokens[0]) == count
        return got["target.logits"][0].float().cpu()

    reset(tokens)
    prefill = "prefill4096" if long_prefill else "prefill128"
    whole = run(prefill, tokens, len(tokens))
    reset(tokens)
    if long_prefill:
        buffers["sample_enabled"].zero_()
        run("prefill2048", tokens[:2048], 2048)
        buffers["sample_enabled"].fill_(1)
        steps = run("prefill2048", tokens[2048:], len(tokens))[None]
        mode = "chunked"
    else:
        logits = [run(prefill, tokens[:1], 1)]
        for i, token in enumerate(tokens[1:], start=2):
            logits.append(run("decode2" if i % 2 == 0 else "decode1", [token], i))
        steps = torch.stack(logits)
        mode = "decode"
    for name, a, b in [("prefill/reference", whole[None], expected[-1:]),
                       (mode + "/reference", steps, expected), ("prefill/" + mode, whole[None], steps[-1:])]:
        cosine = torch.nn.functional.cosine_similarity(a, b)
        print(name, "min cosine", cosine.min().item(), "mean absolute error", (a-b).abs().mean().item(),
              "top1", a.argmax(-1).tolist(), b.argmax(-1).tolist(), flush=True)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert whole.argmax() == steps[-1].argmax() == expected[-1].argmax()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--long-prefill", action="store_true")
    parser.add_argument("--gpu", default=None)
    args = parser.parse_args()
    cfg = Configuration.load(args.config)
    from ignition.planning import discover_gpus
    gpus = discover_gpus()
    if args.gpu is not None:
        selected = next((g for g in gpus if g.uuid == args.gpu or str(g.index) == args.gpu), None)
        if selected is None:
            parser.error(f"unknown GPU {args.gpu!r}")
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        selected = next(
            (g for g in gpus if visible and (g.uuid == visible or str(g.index) == visible)),
            gpus[0],
        )
    environment.apply(cfg, (selected,))
    import torch
    from tokenizers import Tokenizer
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import prepare, PreparationConfig, RECIPE

    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    ids = tokenizer.encode("The capital of France is", add_special_tokens=False).ids
    if args.long_prefill:
        prefix = tokenizer.encode("A train travels from London to Paris. ", add_special_tokens=False).ids
        count = 4096 - len(ids)
        ids = (prefix * (count // len(prefix) + 1))[:count] + ids
    print("Prompt tokens", len(ids), flush=True)
    with torch.no_grad():
        if not args.reference.exists():
            expected = reference(args.snapshot, ids, torch.device("cuda"), last_only=args.long_prefill)
            torch.save({"ids": ids, "logits": expected}, args.reference)
            torch.cuda.empty_cache()
        data = torch.load(args.reference, weights_only=True)
        assert data["ids"] == ids
        params = replace(RECIPE.parameters, speculation=None, max_concurrency=2,
                         vision=replace(RECIPE.parameters.vision, language_model_only=True),
                         prefill_chunk=4096 if args.long_prefill else 128,
                         autotune_effort="off", compiled_forwards=False, compile_workers=2)
        opts = PreparationConfig(parameters=params, context=65536, snapshot_budget_bytes=256 << 20,
                                 kernel_cache=cfg.directory("kernel_cache"), headroom_bytes=10 << 30)
        with prepare(args.snapshot, opts) as model:
            check(model, ids, data["logits"], long_prefill=args.long_prefill)


if __name__ == "__main__":
    main()
