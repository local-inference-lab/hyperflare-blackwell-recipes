# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the TrellisMX compiler inputs without opening a device."""

from contextlib import nullcontext
from pathlib import Path
import shutil

import pytest
import torch
import torch.utils.cpp_extension as extension

from hyperflare_recipes.components import trellis_moe_kernel
from hyperflare_recipes.components.trellis_moe_kernel import initialize


def test_projection_specializations(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(extension, "load", lambda **args: args)
    build = initialize.__wrapped__
    names = set()
    for arch in ((12, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _, sm=arch: sm)
        for world in (1, 2):
            width = f"-DFLARE_TRELLIS_INTERMEDIATE={2304 // world}"
            for derived in (False, True):
                args = build(str(tmp_path), 0, world, derived)
                names.add(args["name"])
                assert Path(args["build_directory"]).is_relative_to(tmp_path)
                target = f"{arch[0]}{arch[1]}a"
                assert f"-gencode=arch=compute_{target},code=sm_{target}" in args["extra_cuda_cflags"]
                for flags in (args["extra_cflags"], args["extra_cuda_cflags"]):
                    assert width in flags
                    assert ("-DFLARE_DERIVED_SCALES" in flags) == derived
                assert any(Path(p).name == "derived.cu" for p in args["sources"]) == derived
    assert len(names) == 8


def test_projection_rejects_unsupported_builds(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(extension, "load", lambda **args: pytest.fail("unexpected compile"))
    build = initialize.__wrapped__
    for world in (0, 3, 4):
        with pytest.raises(ValueError, match="TP1 or TP2"):
            build(str(tmp_path), 0, world)
    for arch in ((9, 0), (10, 0), (12, 2)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _, sm=arch: sm)
        with pytest.raises(RuntimeError, match="SM120 or SM121"):
            build(str(tmp_path), 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before capture"):
        build(str(tmp_path), 0)


def test_projection_cache_tracks_selected_schedule(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(extension, "load", lambda **args: args["name"])
    origin = Path(trellis_moe_kernel.__file__).parent
    package = tmp_path / origin.name
    shutil.copytree(origin / "csrc", package / "csrc")
    shared = tmp_path / "tiered_moe_kernel" / "csrc"
    shared.mkdir(parents=True)
    for header in ("routes.cuh", "arrival.cuh"):
        shutil.copyfile(origin.parent / "tiered_moe_kernel" / "csrc" / header, shared / header)
    monkeypatch.setattr(trellis_moe_kernel, "__file__", str(package / "__init__.py"))

    def keys():
        return [initialize.__wrapped__(str(tmp_path), 0, world, True) for world in (1, 2)]

    for index, schedule in enumerate(("single_pass.cuh", "sharded_pass.cuh")):
        before = keys()
        with (package / "csrc" / schedule).open("a") as out:
            out.write("\n// change in this schedule only\n")
        after = keys()
        assert before[index] != after[index]
        assert before[1 - index] == after[1 - index]
