# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1's expert scale encoding survives reading a core's preparation manifest."""

import argparse
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest

from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE as DEEPSEEK41, DeepSeek41Checkpoint
from hyperflare_recipes.recipes.kimi3.recipe import RECIPE as KIMI3
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE as KIMI31
from ignition.cli.config import Configuration
from ignition.cli.rebuild import resolve_rebuild_parameters
from ignition.parameters import ParameterContext
from ignition.registry import ResolvedModel

DEFAULTS = DEEPSEEK41.parameters
STOCK = next(c for c in DEEPSEEK41.checkpoints if c.scale_compressed_device_bytes)
CHECKPOINTS = {
    "stock": STOCK,
    "trellismx": DeepSeek41Checkpoint(**{
        **{f.name: getattr(STOCK, f.name) for f in fields(STOCK)}, "trellismx_sidecar_bytes": 1}),
    "exl3": replace(STOCK, scale_compressed_device_bytes={}),
}
NATIVE = ["--expert-scale-compression", "native"]


def export(checkpoint, arguments):
    """Resolve export flags and return the parameters with the manifest they write."""
    context = ParameterContext(
        recipe=DEEPSEEK41, command="export", checkpoint=checkpoint,
        world_size=1, root=DEFAULTS, defaults=DEFAULTS,
    )
    parser = argparse.ArgumentParser()
    DEFAULTS.add_arguments(parser, context)
    exported = DEFAULTS.resolve(parser.parse_args(arguments), None, "", context)
    context = replace(context, root=exported)
    return context, {key: value for key, _, value in exported.manifest_parameters(context)}


@pytest.mark.parametrize("checkpoint, arguments, encoding", [
    ("stock", [], "csf"),
    ("stock", NATIVE, None),
    ("trellismx", [], "csf"),
    ("trellismx", NATIVE, None),
    ("trellismx", ["--enable-offload"], "csf"),
    ("exl3", [], None),
])
def test_scale_encoding_round_trips_through_the_manifest(checkpoint, arguments, encoding):
    context, manifest = export(CHECKPOINTS[checkpoint], arguments)
    assert context.root.expert_scale_compression.effective_encoding(context) == encoding
    assert manifest.get("expert_scale_compression") == encoding

    restored = DEFAULTS.from_manifest(manifest).expert_scale_compression
    restored_context = replace(context, root=replace(context.root, expert_scale_compression=restored))
    assert restored.effective_encoding(restored_context) == encoding


@pytest.mark.parametrize("manifest", [{}, {"expert_scale_compression": None}], ids=["absent", "null"])
def test_deepseek_entry_without_a_value_means_native(manifest):
    assert DEFAULTS.from_manifest(manifest).expert_scale_compression.encoding is None


@pytest.mark.parametrize("manifest", [{}, {"expert_scale_compression": None}], ids=["absent", "null"])
@pytest.mark.parametrize("recipe", [KIMI3, KIMI31], ids=["kimi3", "kimi31"])
def test_kimi_entry_without_a_value_keeps_the_recipe_default(recipe, manifest):
    # Kimi cores exported before the entry existed hold compressed scales.
    assert recipe.parameters.from_manifest(manifest).expert_scale_compression.encoding == "csf"


@pytest.mark.parametrize("source, arguments, encoding", [
    (NATIVE, [], None),
    ([], [], "csf"),
    (NATIVE, ["--expert-scale-compression", "csf"], "csf"),
    ([], NATIVE, None),
])
def test_rebuild_keeps_the_source_encoding_unless_a_flag_changes_it(source, arguments, encoding):
    context, manifest = export(STOCK, source)
    parser = argparse.ArgumentParser()
    DEFAULTS.add_arguments(parser, context)
    importer = SimpleNamespace(preparation_parameters=lambda: manifest, tensor_parallel=1)

    resolved, _ = resolve_rebuild_parameters(
        ResolvedModel(recipe=DEEPSEEK41, checkpoint=STOCK, directory=None),
        importer, parser.parse_args(arguments), Configuration.load(None),
    )

    assert resolved.expert_scale_compression.encoding == encoding
