# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA numerical parity, graph capture, and CoreStorage 44-bit VA export tests for MiniCPM-o 5.5."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit FLARE_RUN_CUDA_TESTS=1 GPU assignment required",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FLARE_CACHE_HUB = Path.home() / ".cache/huggingface/hub"


def _tiny_minicpmo_raw_config(*, num_experts: int = 16, top_k: int = 4) -> dict:
    return {
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "attention_bias": False,
        "attn_output_gate": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "moe_intermediate_size": 128,
        "num_attention_heads": 16,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "shared_expert_intermediate_size": 128,
        "tie_word_embeddings": False,
        "vocab_size": 512,
    }


def _write_tiny_checkpoint(directory: Path, raw_cfg: dict, *, seed: int = 1234):
    from safetensors.torch import save_file
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel
    from hyperflare_recipes.recipes import resolve
    from hyperflare_recipes.recipes.minicpmo.config import extract_text_config

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    (directory / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 1, "eos_token_id": [2, 0], "pad_token_id": 0}),
        encoding="utf-8",
    )

    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    snap = resolve("minicpm-o-5.5").snapshot(hub)
    if (snap / "tokenizer.json").is_file():
        for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            (directory / fname).symlink_to(snap / fname)

    torch.manual_seed(seed)
    text_cfg = Qwen3_5MoeTextConfig.from_dict(extract_text_config(raw_cfg))
    text_cfg._attn_implementation = "eager"
    reference = Qwen3_5MoeTextModel(text_cfg)
    with torch.no_grad():
        for name, param in reference.named_parameters():
            param.data = param.data.to(dtype=torch.bfloat16)
            if name.endswith("A_log"):
                param.data.uniform_(0.5, 2.0)
            elif name.endswith("linear_attn.norm.weight"):
                param.data.fill_(1.0)
            elif "norm" in name:
                param.data.normal_(0.0, 0.05)
            else:
                param.data.normal_(0.0, 0.02)
        # Keep token-dependent router margins well above 1 BF16 ULP across multi-layer cascades.
        reference.embed_tokens.weight.data[:, :4] += torch.tensor(
            [1.5, -1.5, 1.2, -1.2], dtype=torch.bfloat16
        )
        for layer in reference.layers:
            g = layer.mlp.gate.weight.data * 0.05
            for e in range(raw_cfg["num_experts"]):
                g[e, e % 4] += 0.8 - 0.12 * (e // 4)
            layer.mlp.gate.weight.data.copy_(g)
    lm_head = (torch.randn((raw_cfg["vocab_size"], raw_cfg["hidden_size"]), dtype=torch.bfloat16) * 0.02).contiguous()

    tensors = {f"llm.model.{name}": param.detach().contiguous() for name, param in reference.named_parameters()}
    tensors["llm.lm_head.weight"] = lm_head
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(directory / shard_name))
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    (directory / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total_size},
                "weight_map": dict.fromkeys(tensors, shard_name),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return reference.eval(), lm_head


class _MoeCaptureForward:
    """Module-level picklable callable for CompilePool AOT compilation in MoE tests."""

    def __init__(self, moe, x_buf: torch.Tensor, valid_buf: torch.Tensor, out_buf: torch.Tensor):
        self.moe = moe
        self.x_buf = x_buf
        self.valid_buf = valid_buf
        self.out_buf = out_buf

    def __call__(self) -> None:
        self.out_buf.copy_(self.moe(self.x_buf, num_valid_tokens=self.valid_buf))


@pytest.mark.parametrize("tokens,valid_count", [(1, 1), (1, 0), (37, 37), (37, 19)])
@pytest.mark.parametrize("online_mxfp8", [False, True])
@torch.no_grad()
def test_prepared_minicpm_moe_matches_qwen35_moe_reference_and_cuda_graph_replay(
    tokens: int,
    valid_count: int,
    online_mxfp8: bool,
):
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
    from hyperflare_recipes.components.weights import MLPWeights, quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.minicpmo.config import ModelConfig, extract_text_config
    from hyperflare_recipes.recipes.minicpmo.moe import (
        BF16ExpertWeights,
        MiniCPMMoeScratch,
        MiniCPMMoeWeights,
        PreparedMiniCPMMoe,
    )
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(20261230 + tokens * 10 + int(online_mxfp8))

    raw = _tiny_minicpmo_raw_config(num_experts=32, top_k=8)
    config = ModelConfig.from_dict(raw)
    hf_cfg = Qwen3_5MoeTextConfig.from_dict(extract_text_config(raw))
    ref_block = Qwen3_5MoeSparseMoeBlock(hf_cfg).to(device=device, dtype=torch.bfloat16).eval()
    for param in ref_block.parameters():
        param.data.normal_(0.0, 0.04)
    # Break exact BF16 top-k ties (torch.topk breaks ties ascending, b12x PreparedRouter descending).
    ref_block.gate.weight.data[:, 0] += torch.linspace(
        -0.25, 0.25, config.num_experts, device=device, dtype=torch.bfloat16
    )

    router_w = ref_block.gate.weight.detach().clone().contiguous()
    shared_gate_w = ref_block.shared_expert_gate.weight.detach().clone().contiguous()
    shared_gu_bf16 = torch.cat(
        (
            ref_block.shared_expert.gate_proj.weight.detach(),
            ref_block.shared_expert.up_proj.weight.detach(),
        ),
        dim=0,
    ).contiguous()
    shared_down_bf16 = ref_block.shared_expert.down_proj.weight.detach().clone().contiguous()
    if online_mxfp8:
        shared_gu = quantize_bf16_linear_as_mxfp8(shared_gu_bf16)
        shared_down = quantize_bf16_linear_as_mxfp8(shared_down_bf16)
    else:
        shared_gu = shared_gu_bf16
        shared_down = shared_down_bf16
    experts_gu = ref_block.experts.gate_up_proj.detach().clone().contiguous()
    experts_down = ref_block.experts.down_proj.detach().clone().contiguous()
    moe_weights = MiniCPMMoeWeights(
        router=router_w,
        shared_gate=shared_gate_w,
        shared=MLPWeights(gate_up=shared_gu, down=shared_down),
        experts=BF16ExpertWeights(gate_up=experts_gu, down=experts_down),
    )

    x_buf = (torch.randn((tokens, config.hidden), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    valid_buf = torch.tensor([valid_count], device=device, dtype=torch.int32)
    out_buf = torch.zeros((tokens, config.hidden), device=device, dtype=torch.bfloat16)

    session = RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        device=device,
        checkpoint=f"test-minicpmo-moe-{tokens}-{valid_count}-{online_mxfp8}",
        workload_schema="minicpmo-test",
        numerical_policy="default",
        headroom_bytes=128 << 20,
    )
    with session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        scratch = MiniCPMMoeScratch.allocate(tokens, config, device)
        moe = PreparedMiniCPMMoe(
            x_buf,
            moe_weights,
            config,
            scratch,
            session=session,
            name="moe",
            workspace=arena,
            num_valid_tokens=valid_buf,
        ).functional(session=session)
        del scratch
        session.tune(show_progress=False)
        arena.release_preparation()

        forward_fn = _MoeCaptureForward(moe, x_buf, valid_buf, out_buf)
        graph_name = "decode1" if tokens == 1 else f"prefill{tokens}"
        forwards = {graph_name: forward_fn}
        kind = "decode" if tokens == 1 else "prefill"
        signatures = {
            graph_name: GraphSignature(
                kind,
                1,
                tokens,
                ("x", "valid"),
                speculation_enabled=False,
            )
        }
        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle()
        graphs, _compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=None,
            coordinator=None,
            compile_decoder=True,
            progress=None,
            cache_root=None,
            retain_graphs=True,
            compile_kinds=("prefill", "decode"),
        )
        session.freeze()

        fresh_x = torch.randn((tokens, config.hidden), device=device, dtype=torch.bfloat16) * 0.5
        x_buf.copy_(fresh_x)
        valid_buf.fill_(valid_count)
        out_buf.fill_(float("nan"))
        arena.tensor.zero_()
        graphs[graph_name].replay()
        torch.cuda.synchronize(device)

        atol = 6e-2 if online_mxfp8 else 1.5e-2
        rtol = 6e-2 if online_mxfp8 else 1.5e-2
        if valid_count > 0:
            ref_out = ref_block(fresh_x[:valid_count].unsqueeze(0)).squeeze(0)
            torch.testing.assert_close(out_buf[:valid_count], ref_out, atol=atol, rtol=rtol)
        if valid_count < tokens:
            shared_only = (
                torch.sigmoid(ref_block.shared_expert_gate(fresh_x[valid_count:]))
                * ref_block.shared_expert(fresh_x[valid_count:])
            )
            torch.testing.assert_close(out_buf[valid_count:], shared_only, atol=atol, rtol=rtol)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "bf16"])
@torch.no_grad()
def test_multilayer_hybrid_decoder_prefill_chunked_prefill_and_decode_parity(tmp_path, kv_cache_dtype: str):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.minicpmo.config import ModelConfig
    from hyperflare_recipes.recipes.minicpmo.decoder import PreparedDecoder, Scratch
    from hyperflare_recipes.recipes.minicpmo.pool import ContinuationPool
    from hyperflare_recipes.recipes.minicpmo.weights import ModelWeights
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    raw = _tiny_minicpmo_raw_config(num_experts=16, top_k=4)
    ckpt_dir = tmp_path / f"ckpt_{kv_cache_dtype}"
    ref_model, ref_lm_head = _write_tiny_checkpoint(ckpt_dir, raw, seed=4242)
    ref_model = ref_model.to(device=device)
    ref_lm_head = ref_lm_head.to(device=device)

    manifest = inspect_indexed_checkpoint(ckpt_dir)
    model_cfg = ModelConfig.load(ckpt_dir, kv_cache_dtype=kv_cache_dtype)
    weights = ModelWeights.load(manifest, device, online_mxfp8=False, config=model_cfg)
    pool = ContinuationPool.for_model(weights.config, 4, 8, device)

    session = RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        device=device,
        checkpoint=f"test-minicpmo-decoder-{kv_cache_dtype}",
        workload_schema="minicpmo-test",
        numerical_policy="default",
        headroom_bytes=128 << 20,
    )
    with session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        prefill_scratch = Scratch.allocate(256, 1, weights.config, device)
        decode_scratch = Scratch.allocate(1, 1, weights.config, device)

        m_chunk = Metadata.allocate(128, 1, 8, device)
        m_term = Metadata.allocate(128, 1, 8, device)
        m_dec = Metadata.allocate(1, 1, 8, device)

        dec_non_terminal = PreparedDecoder(
            weights,
            prefill_scratch.rows(128, 1),
            m_chunk,
            pool,
            mode="prefill",
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="prefill_chunk",
            workspace=arena,
            sample=False,
        )
        dec_terminal = PreparedDecoder(
            weights,
            prefill_scratch.rows(128, 1),
            m_term,
            pool,
            mode="prefill",
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="terminal_prefill",
            workspace=arena,
            sample=True,
        )
        dec_step = PreparedDecoder(
            weights,
            decode_scratch.rows(1, 1),
            m_dec,
            pool,
            mode="decode",
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="decode1",
            workspace=arena,
            sample=True,
        )
        dec_non_terminal.release_outputs()
        dec_terminal.release_outputs()
        dec_step.release_outputs()
        del prefill_scratch, decode_scratch

        session.tune(show_progress=False)
        arena.release_preparation()
        session.freeze()

        # Prompt of 145 tokens split across chunk 1 (128 tokens, non-terminal cache_only_last)
        # and chunk 2 (17 tokens, terminal) followed by 3 sequential decode steps.
        torch.manual_seed(9001)
        seq_tokens = torch.randint(0, raw["vocab_size"], (148,), device=device, dtype=torch.int64)
        ref_hidden = ref_model(input_ids=seq_tokens.unsqueeze(0), use_cache=False).last_hidden_state.squeeze(0)
        ref_logits = torch.nn.functional.linear(ref_hidden, ref_lm_head)

        pool.clear_for_preparation()
        pages = torch.arange(8, device=device, dtype=torch.int32).unsqueeze(0)

        m1 = Metadata.allocate(128, 1, 8, device)
        m1.token_ids.copy_(seq_tokens[:128].to(m1.token_ids.dtype))
        m1.positions.copy_(torch.arange(128, device=device, dtype=torch.int64))
        m1.starts.fill_(0)
        m1.lengths.fill_(128)
        m1.state_rows.fill_(1)
        m1.query_start_loc.copy_(torch.tensor([0, 128], device=device, dtype=torch.int32))
        m1.live_counts.copy_(torch.tensor([128, 1], device=device, dtype=torch.int32))
        m1.page_table.copy_(pages)
        sampled_h1, logits1, _, _ = dec_non_terminal(m1)
        assert sampled_h1 is None and logits1 is None

        m2 = Metadata.allocate(128, 1, 8, device)
        m2.token_ids.zero_()
        m2.token_ids[:17].copy_(seq_tokens[128:145].to(m2.token_ids.dtype))
        m2.positions.fill_(-1)
        m2.positions[:17].copy_(torch.arange(128, 145, device=device, dtype=torch.int64))
        m2.starts.fill_(128)
        m2.lengths.fill_(17)
        m2.state_rows.fill_(1)
        m2.sample_indices.fill_(16)
        m2.query_start_loc.copy_(torch.tensor([0, 17], device=device, dtype=torch.int32))
        m2.live_counts.copy_(torch.tensor([17, 1], device=device, dtype=torch.int32))
        m2.page_table.copy_(pages)
        _, prefill_logits, _, _ = dec_terminal(m2)

        atol = 8e-2 if kv_cache_dtype == "fp8" else 4e-2
        rtol = 8e-2 if kv_cache_dtype == "fp8" else 4e-2
        torch.testing.assert_close(prefill_logits[0], ref_logits[144], atol=atol, rtol=rtol)
        assert int(prefill_logits[0].argmax().item()) == int(ref_logits[144].argmax().item())

        for pos in (145, 146, 147):
            md = Metadata.allocate(1, 1, 8, device)
            md.token_ids.copy_(seq_tokens[pos : pos + 1].to(md.token_ids.dtype))
            md.positions.fill_(pos)
            md.starts.fill_(pos)
            md.lengths.fill_(1)
            md.state_rows.fill_(1)
            md.sample_indices.fill_(0)
            md.query_start_loc.copy_(torch.tensor([0, 1], device=device, dtype=torch.int32))
            md.live_counts.copy_(torch.tensor([1, 1], device=device, dtype=torch.int32))
            md.page_table.copy_(pages)
            _, dec_logits, _, _ = dec_step(md)
            torch.testing.assert_close(dec_logits[0], ref_logits[pos], atol=atol, rtol=rtol)
            assert int(dec_logits[0].argmax().item()) == int(ref_logits[pos].argmax().item())


def test_tiny_minicpmo_bootstrap_prepare_and_44bit_core_export(tmp_path):
    import ignition
    from hyperflare_recipes.recipes import resolve

    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    snap = resolve("minicpm-o-5.5").snapshot(hub)
    if not (snap / "tokenizer.json").is_file():
        pytest.skip("requires cached MiniCPM-o 5.5 tokenizer and chat_template assets")

    ignition_root = Path(ignition.__file__).resolve().parents[1]
    flare_override = os.environ.get("FLARE_CLI_BIN")
    flare_bin = Path(flare_override) if flare_override else ignition_root / "flare-cli" / "target" / "release" / "flare"
    if not flare_bin.is_file():
        pytest.skip(f"requires release flare binary at {flare_bin}")

    raw = _tiny_minicpmo_raw_config(num_experts=16, top_k=4)
    ckpt_dir = tmp_path / "mini_ckpt"
    _write_tiny_checkpoint(ckpt_dir, raw, seed=777)
    core_dir = tmp_path / "exported_core"

    # Run CoreStorage export in a clean child process so zero prior CUDA allocations precede the 44-bit window.
    script = f"""
from dataclasses import replace
import json
from pathlib import Path
import struct
import subprocess
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from hyperflare_recipes.recipes.minicpmo.bootstrap import PreparationConfig, prepare as prepare_model
from hyperflare_recipes.recipes.minicpmo.recipe import RECIPE
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
from ignition.preparation.rebuild_manifest import rebuild_weights_metadata

ckpt_dir = Path({str(ckpt_dir)!r})
core_dir = Path({str(core_dir)!r})
cache_dir = Path({str(tmp_path / "export_cache")!r})
staging_dir = Path({str(tmp_path / "staging")!r})
staging_dir.mkdir(parents=True, exist_ok=True)
prep_cfg = PreparationConfig(
    parameters=replace(
        RECIPE.parameters,
        max_concurrency=2,
        prefill_chunk=256,
        autotune_effort="off",
        compile_workers=4,
        audio=replace(RECIPE.parameters.audio, enabled=False),
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
    ),
    device=0,
    context=1024,
    snapshot_budget_bytes=64 << 20,
    headroom_bytes=256 << 20,
    retain_graphs=True,
    kernel_cache=Path({str(tmp_path / "kernels")!r}),
)
pub = Publisher(
    Ed25519PrivateKey.from_private_bytes(bytes([19]) * 32),
    "local-development",
    "local-development",
    development=True,
)
options = dict(
    model_id="mini-minicpmo",
    served_names=["MiniCPM-o-5_5"],
    reserve_bytes=0,
    queue_capacity=8,
    frontend_workers=2,
    max_body_bytes=32 << 20,
    context_hint="miniature test core",
    capacity_hint="--max-concurrency sets the request limit",
)
recorder = ModuleImages()
with export_options(cache_dir), recorder:
    torch.cuda.set_device(0)
    storage = CoreStorage(world=1)
    with storage:
        prepared = prepare_model(ckpt_dir, prep_cfg, progress=None, core_storage=storage)
        catalog = rebuild_weights_metadata(prepared.rebuild_weights)
        assert catalog["unavailable"] == [], catalog["unavailable"]
        export_core(
            prepared,
            recorder,
            storage,
            core_dir,
            options=options,
            publisher=pub,
            staging=staging_dir,
        )

primary = core_dir / "model.safetensors"
assert primary.is_file()
with primary.open("rb") as fh:
    hlen, = struct.unpack("<Q", fh.read(8))
    primary_header = json.loads(fh.read(hlen))
tensor_keys = [k for k in primary_header if k != "__metadata__"]
assert "flare.manifest" in tensor_keys, tensor_keys
assert all(k.startswith(("flare.", "frontend.", "align.")) for k in tensor_keys), tensor_keys

pub_keys_path = Path({str(tmp_path / "publisher-keys.json")!r})
pub_keys_path.write_text(json.dumps([dict(
    public_key=list(pub.public_key),
    name="Local development signer",
    namespace="local-development",
    development=True,
)]))
trust_path = Path({str(tmp_path / "trust.toml")!r})
trust_path.write_text(
    f'[[trusted]]\\nfingerprint = "{{pub.fingerprint.hex()}}"\\n'
    f'namespace = "local-development"\\npublic_key = "{{pub.public_key.hex()}}"\\n'
    f'name = "Local development signer"\\nidentity = "profile"\\n'
)
inspected = json.loads(subprocess.check_output([
    {str(flare_bin)!r}, "inspect", str(core_dir),
    "--json", "--graphs", "--memory-map",
    "--publisher-keys", str(pub_keys_path),
    "--trust-store", str(trust_path),
], text=True))
assert inspected["core"]["signatures_verified"] is True
rank0 = inspected["ranks"][0]
assert rank0["external_extents"] == [], rank0["external_extents"]
allocations = rank0["memory_map"]["allocations"]
assert all(not a["name"].startswith("external-") for a in allocations), [a["name"] for a in allocations]
assert all(a["address"] + a["nbytes"] <= (1 << 44) for a in allocations if a["memory"] == "DEVICE")
graph_names = {{g["name"] for g in rank0["execution_graphs"]}}
assert {{"prefill256", "decode1", "decode2"}}.issubset(graph_names), graph_names
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    weights_files = sorted((core_dir / "weights").glob("*.safetensors"))
    assert [p.name for p in weights_files] == [
        "layer-000.safetensors",
        "layer-001.safetensors",
        "layer-002.safetensors",
        "layer-003.safetensors",
        "misc.safetensors",
    ]


@pytest.mark.parametrize("expert_quantization,min_cos", [(None, 0.99), ("nvfp4", 0.95)])
@torch.no_grad()
def test_multilayer_online_mxfp8_and_nvfp4_experts_parity(
    tmp_path,
    expert_quantization: str | None,
    min_cos: float,
):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.minicpmo.config import ModelConfig
    from hyperflare_recipes.recipes.minicpmo.decoder import PreparedDecoder, Scratch
    from hyperflare_recipes.recipes.minicpmo.pool import ContinuationPool
    from hyperflare_recipes.recipes.minicpmo.weights import ModelWeights
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    raw = _tiny_minicpmo_raw_config(num_experts=16, top_k=4)
    ckpt_dir = tmp_path / f"ckpt_{expert_quantization or 'bf16'}"
    ref_model, ref_lm_head = _write_tiny_checkpoint(ckpt_dir, raw, seed=5150)
    ref_model = ref_model.to(device=device)
    ref_lm_head = ref_lm_head.to(device=device)

    manifest = inspect_indexed_checkpoint(ckpt_dir)
    model_cfg = ModelConfig.load(ckpt_dir, kv_cache_dtype="fp8")
    weights = ModelWeights.load(
        manifest,
        device,
        online_mxfp8=True,
        expert_quantization=expert_quantization,
        config=model_cfg,
    )
    pool = ContinuationPool.for_model(weights.config, 4, 8, device)

    session = RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        device=device,
        checkpoint=f"test-minicpmo-decoder-mxfp8-{expert_quantization}",
        workload_schema="minicpmo-test",
        numerical_policy="default",
        headroom_bytes=128 << 20,
    )
    with session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        prefill_scratch = Scratch.allocate(128, 1, weights.config, device)
        decode_scratch = Scratch.allocate(1, 1, weights.config, device)
        m_term = Metadata.allocate(128, 1, 8, device)
        m_dec = Metadata.allocate(1, 1, 8, device)

        dec_terminal = PreparedDecoder(
            weights,
            prefill_scratch.rows(128, 1),
            m_term,
            pool,
            mode="prefill",
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="terminal_prefill_quant",
            workspace=arena,
            sample=True,
        )
        dec_step = PreparedDecoder(
            weights,
            decode_scratch.rows(1, 1),
            m_dec,
            pool,
            mode="decode",
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="decode1_quant",
            workspace=arena,
            sample=True,
        )
        dec_terminal.release_outputs()
        dec_step.release_outputs()
        del prefill_scratch, decode_scratch
        session.tune(show_progress=False)
        arena.release_preparation()
        session.freeze()

        torch.manual_seed(9191)
        seq_tokens = torch.randint(0, raw["vocab_size"], (34,), device=device, dtype=torch.int64)
        ref_hidden = ref_model(input_ids=seq_tokens.unsqueeze(0), use_cache=False).last_hidden_state.squeeze(0)
        ref_logits = torch.nn.functional.linear(ref_hidden, ref_lm_head)

        pool.clear_for_preparation()
        pages = torch.arange(8, device=device, dtype=torch.int32).unsqueeze(0)
        mp = Metadata.allocate(128, 1, 8, device)
        mp.token_ids.zero_()
        mp.token_ids[:32].copy_(seq_tokens[:32].to(mp.token_ids.dtype))
        mp.positions.fill_(-1)
        mp.positions[:32].copy_(torch.arange(32, device=device, dtype=torch.int64))
        mp.starts.fill_(0)
        mp.lengths.fill_(32)
        mp.state_rows.fill_(1)
        mp.sample_indices.fill_(31)
        mp.query_start_loc.copy_(torch.tensor([0, 32], device=device, dtype=torch.int32))
        mp.live_counts.copy_(torch.tensor([32, 1], device=device, dtype=torch.int32))
        mp.page_table.copy_(pages)
        _, prefill_logits, _, _ = dec_terminal(mp)
        cos_prefill = torch.nn.functional.cosine_similarity(
            prefill_logits[0].float(), ref_logits[31].float(), dim=0
        ).item()
        assert cos_prefill > min_cos, cos_prefill

        md = Metadata.allocate(1, 1, 8, device)
        md.token_ids.copy_(seq_tokens[32:33].to(md.token_ids.dtype))
        md.positions.fill_(32)
        md.starts.fill_(32)
        md.lengths.fill_(1)
        md.state_rows.fill_(1)
        md.sample_indices.fill_(0)
        md.query_start_loc.copy_(torch.tensor([0, 1], device=device, dtype=torch.int32))
        md.live_counts.copy_(torch.tensor([1, 1], device=device, dtype=torch.int32))
        md.page_table.copy_(pages)
        _, dec_logits, _, _ = dec_step(md)
        cos_dec = torch.nn.functional.cosine_similarity(
            dec_logits[0].float(), ref_logits[32].float(), dim=0
        ).item()
        assert cos_dec > min_cos, cos_dec
