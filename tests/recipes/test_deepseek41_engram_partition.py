"""Engram export and resident delivery use identical interleaved checkpoint rows."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from b12x.sequence import engram

from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import bootstrap
from hyperflare_recipes.recipes.deepseek41 import engram as ds_engram
from hyperflare_recipes.recipes.deepseek41.engram import (
    Tables,
    _load_presharded_engram_sources,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.runtime_core import FileSource


@pytest.mark.parametrize("world", [1, 2, 3, 4, 6, 8])
def test_core_planes_and_resident_segments_preserve_head_bytes(tmp_path, world):
    geometry = engram.build_geometry(layer_ids=(1,), base_table_size=101, compressed_vocab_size=32)
    rows = geometry.num_embeddings[0]
    sources, contents = [], []
    for width in (256, 8):
        data = bytes((row * 13 + column) % 251 for row in range(rows) for column in range(width))
        path = tmp_path / str(width)
        path.write_bytes(bytes(37) + data)
        sources.append(FileSource(path, 37, len(data)))
        contents.append(data)
    tables = Tables(geometry, tuple(range(32)), {1: tuple(sources)}, {}, {}, None,
                    TensorParallelShard(0, world), {}, None)
    metadata = tables.export_metadata()
    table = metadata["tables"][0]
    assert table["hash"]["primes"] == list(geometry.primes[0])
    assert table["hash"]["multipliers"] == list(geometry.multipliers[0])
    global_row = 0
    for rank in range(world):
        partition = tables.partition(0, rank)
        stored = table if world == 1 else table["shards"][rank]
        if world > 1:
            assert (stored["first_row"], stored["rows"]) == (global_row, partition.rows)
        for head in partition.heads:
            assert table["hash"]["offsets"][head] == global_row + partition.row_mapping[head][2]
        rank_tables = Tables(geometry, tables.token_map, tables.sources, {}, {}, None,
                             TensorParallelShard(rank, world), {}, None)
        resident = rank_tables.resident_catalog()["tables"][0]["planes"]
        for ordinal, (name, width, source) in enumerate(zip(("weights", "scales"), (256, 8), contents)):
            chunks = stored[name]
            actual = b"".join(Path(chunk["path"]).read_bytes()[chunk["offset"]:chunk["offset"] + chunk["nbytes"]]
                              for chunk in chunks)
            expected = b"".join(source[first * width:last * width] for first, last in partition.source_rows)
            assert actual == expected and len(actual) == partition.rows * width
            assert resident[ordinal]["segments"] == chunks
        global_row += partition.rows
    assert global_row == rows
    planes = [table] if world == 1 else table["shards"]
    assert sum(chunk["nbytes"] for plane in planes for name in ("weights", "scales")
               for chunk in plane[name]) == rows * 264


def _materialize_presharded_fixture(tmp_path: Path, geometry, *, world: int, lcm_shards: int | None,
                                    relative_paths: bool = False):
    """Build raw full tables and matching pre-sharded bucket files + manifest JSON."""
    buckets = EmbeddingHeadPartition.resolve_lcm_shards(24, world, lcm_shards)
    raw_sources = {}
    manifest_layers = {}
    bucket_files = {}
    for index, layer in enumerate(geometry.layer_ids):
        rows = geometry.num_embeddings[index]
        layer_raw_sources = []
        layer_raw_bytes = []
        for width in (256, 8):
            data = bytes((layer * 7 + row * 13 + col) % 251 for row in range(rows) for col in range(width))
            raw_path = tmp_path / f"raw_l{layer}_{width}.bin"
            raw_path.write_bytes(bytes(19) + data)
            layer_raw_sources.append(FileSource(raw_path, 19, len(data)))
            layer_raw_bytes.append(data)
        raw_sources[layer] = tuple(layer_raw_sources)

        entries = []
        layer_bucket_paths = []
        for bucket, part in enumerate(EmbeddingHeadPartition.lcm_buckets(geometry.offsets[index], rows, buckets)):
            entry = {}
            paths = []
            for kind, width, src_data in zip(("weights", "scales"), (256, 8), layer_raw_bytes, strict=True):
                payload = b"".join(src_data[start * width:end * width] for start, end in part.source_rows)
                assert len(payload) == part.rows * width
                rel = Path("blobs") / f"l{layer}_b{bucket}_{kind}.safetensors"
                full = tmp_path / rel
                full.parent.mkdir(parents=True, exist_ok=True)
                header_pad = 64
                full.write_bytes(bytes(header_pad) + payload)
                entry[kind] = {
                    "path": str(rel if relative_paths else full),
                    "offset": header_pad,
                    "nbytes": len(payload),
                }
                paths.append(full)
            entries.append(entry)
            layer_bucket_paths.append(tuple(paths))
        manifest_layers[str(layer)] = entries
        bucket_files[layer] = tuple(layer_bucket_paths)

    manifest_path = tmp_path / "engram_presharded.json"
    manifest_path.write_text(json.dumps({"layers": manifest_layers}), encoding="utf-8")
    return manifest_path, raw_sources, bucket_files


@pytest.mark.parametrize(
    ("world", "lcm_shards", "relative_paths"),
    [
        (1, None, False),
        (1, 4, False),
        (2, None, False),
        (2, None, True),
        (4, None, False),
        (2, 4, False),
    ],
)
def test_presharded_engram_matches_raw_checkpoint_export_and_resident_bytes(
    tmp_path, world, lcm_shards, relative_paths
):
    geometry = engram.build_geometry(layer_ids=(1, 14), base_table_size=101, compressed_vocab_size=32)
    buckets = EmbeddingHeadPartition.resolve_lcm_shards(24, world, lcm_shards)
    manifest_path, raw_sources, _ = _materialize_presharded_fixture(
        tmp_path, geometry, world=world, lcm_shards=lcm_shards, relative_paths=relative_paths
    )
    raw_r0 = Tables(geometry, tuple(range(32)), raw_sources, {}, {}, None,
                    TensorParallelShard(0, world), {}, None, lcm_shards=lcm_shards)
    presharded_r0_sources, manifest_sha = _load_presharded_engram_sources(
        manifest_path, geometry, TensorParallelShard(0, world), lcm_shards=lcm_shards
    )
    assert manifest_sha == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    pre_r0 = Tables(geometry, tuple(range(32)), {}, {}, {}, None,
                    TensorParallelShard(0, world), {}, None, lcm_shards=lcm_shards,
                    presharded_sources=presharded_r0_sources, presharded_manifest_sha256=manifest_sha)

    raw_meta = raw_r0.export_metadata()
    pre_meta = pre_r0.export_metadata()
    assert pre_meta["token_map"] == raw_meta["token_map"]
    assert pre_meta["compressed_vocabulary"] == raw_meta["compressed_vocabulary"]
    assert len(pre_meta["tables"]) == len(raw_meta["tables"]) == 2

    for raw_tbl, pre_tbl in zip(raw_meta["tables"], pre_meta["tables"], strict=True):
        assert pre_tbl["hash"] == raw_tbl["hash"]
        assert pre_tbl["rows"] == raw_tbl["rows"]
        raw_planes = [raw_tbl] if buckets == 1 else raw_tbl["shards"]
        pre_planes = [pre_tbl] if buckets == 1 else pre_tbl["shards"]
        assert len(pre_planes) == len(raw_planes)
        for rp, pp in zip(raw_planes, pre_planes, strict=True):
            if buckets > 1:
                assert (pp["rank"], pp["first_row"], pp["rows"]) == (rp["rank"], rp["first_row"], rp["rows"])
            for kind in ("weights", "scales"):
                raw_payload = b"".join(
                    Path(c["path"]).read_bytes()[c["offset"]:c["offset"] + c["nbytes"]]
                    for c in rp[kind]
                )
                pre_payload = b"".join(
                    Path(c["path"]).read_bytes()[c["offset"]:c["offset"] + c["nbytes"]]
                    for c in pp[kind]
                )
                assert pre_payload == raw_payload

    for rank in range(world):
        raw_rank = Tables(geometry, tuple(range(32)), raw_sources, {}, {}, None,
                          TensorParallelShard(rank, world), {}, None, lcm_shards=lcm_shards)
        pre_rank_sources, _ = _load_presharded_engram_sources(
            manifest_path, geometry, TensorParallelShard(rank, world), lcm_shards=lcm_shards
        )
        pre_rank = Tables(geometry, tuple(range(32)), {}, {}, {}, None,
                          TensorParallelShard(rank, world), {}, None, lcm_shards=lcm_shards,
                          presharded_sources=pre_rank_sources)
        raw_cat = raw_rank.resident_catalog()
        pre_cat = pre_rank.resident_catalog()
        for rt, pt in zip(raw_cat["tables"], pre_cat["tables"], strict=True):
            for rpl, ppl in zip(rt["planes"], pt["planes"], strict=True):
                assert ppl["row_bytes"] == rpl["row_bytes"]
                raw_bytes = b"".join(
                    Path(s["path"]).read_bytes()[s["offset"]:s["offset"] + s["nbytes"]]
                    for s in rpl["segments"]
                )
                pre_bytes = b"".join(
                    Path(s["path"]).read_bytes()[s["offset"]:s["offset"] + s["nbytes"]]
                    for s in ppl["segments"]
                )
                assert pre_bytes == raw_bytes


def test_presharded_engram_nonzero_rank_only_requires_local_blobs(tmp_path):
    """Multi-host non-zero ranks succeed without Rank 0's cached blobs on local disk."""
    geometry = engram.build_geometry(layer_ids=(1, 14), base_table_size=101, compressed_vocab_size=32)
    manifest_path, _, bucket_files = _materialize_presharded_fixture(tmp_path, geometry, world=2, lcm_shards=None)

    # Remove Rank 0's blobs to mirror a worker host that only caches its own rank's blobs.
    for layer in (1, 14):
        for path in bucket_files[layer][0]:
            path.unlink()

    # Rank 1 loads and serves its own buckets cleanly.
    r1_sources, _ = _load_presharded_engram_sources(manifest_path, geometry, TensorParallelShard(1, 2))
    r1_tables = Tables(geometry, tuple(range(32)), {}, {}, {}, None,
                       TensorParallelShard(1, 2), {}, None, presharded_sources=r1_sources)
    cat = r1_tables.resident_catalog()
    assert len(cat["tables"]) == 2
    for table in cat["tables"]:
        for plane in table["planes"]:
            assert len(plane["segments"]) == 1
            seg = plane["segments"][0]
            assert Path(seg["path"]).is_file()

    # Rank 0 must still fail fast because export_combine requires all ranks' blobs on Rank 0.
    with pytest.raises(FileNotFoundError, match="missing presharded Engram blob"):
        _load_presharded_engram_sources(manifest_path, geometry, TensorParallelShard(0, 2))


def test_presharded_engram_rejects_malformed_manifest_and_size_mismatches(tmp_path):
    geometry = engram.build_geometry(layer_ids=(1,), base_table_size=101, compressed_vocab_size=32)
    with pytest.raises(FileNotFoundError, match="Missing --engram-presharded manifest"):
        _load_presharded_engram_sources(tmp_path / "absent.json", geometry, TensorParallelShard(0, 2))

    # Wrong bucket count for world_size=2.
    manifest_path, _, _ = _materialize_presharded_fixture(tmp_path, geometry, world=2, lcm_shards=None)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["layers"]["1"] = raw["layers"]["1"][:1]
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="must list 2 bucket entries"):
        _load_presharded_engram_sources(manifest_path, geometry, TensorParallelShard(0, 2))

    # Wrong nbytes vs partition rows * width.
    manifest_path, _, _ = _materialize_presharded_fixture(tmp_path, geometry, world=2, lcm_shards=None)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["layers"]["1"][0]["weights"]["nbytes"] -= 256
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="byte length .* != expected"):
        _load_presharded_engram_sources(manifest_path, geometry, TensorParallelShard(0, 2))

    # Boolean offset rejected.
    manifest_path, _, _ = _materialize_presharded_fixture(tmp_path, geometry, world=2, lcm_shards=None)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["layers"]["1"][0]["scales"]["offset"] = True
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="offset must be a nonnegative int"):
        _load_presharded_engram_sources(manifest_path, geometry, TensorParallelShard(0, 2))

    # Truncated backing file rejected by FileSource bounds check.
    manifest_path, _, bucket_files = _materialize_presharded_fixture(tmp_path, geometry, world=2, lcm_shards=None)
    bucket_files[1][0][0].write_bytes(b"\x00" * 16)
    with pytest.raises(ValueError):
        _load_presharded_engram_sources(manifest_path, geometry, TensorParallelShard(0, 2))

    # Direct Tables instantiation with mismatched bucket count fails in both resident_catalog and export_metadata.
    manifest_path, _, _ = _materialize_presharded_fixture(tmp_path, geometry, world=2, lcm_shards=None)
    valid_sources, _ = _load_presharded_engram_sources(manifest_path, geometry, TensorParallelShard(0, 2))
    bad_tables = Tables(geometry, tuple(range(32)), {}, {}, {}, None,
                        TensorParallelShard(0, 2), {}, None,
                        presharded_sources={1: valid_sources[1][:1]})
    with pytest.raises(ValueError, match="has 1 buckets, expected 2"):
        bad_tables.resident_catalog()
    with pytest.raises(ValueError, match="has 1 buckets, expected 2"):
        bad_tables.export_metadata()


def test_tables_prepare_with_presharded_engram_omits_raw_manifest_tensors(monkeypatch, tmp_path):
    """Tables.prepare() succeeds with --engram-presharded and empty manifest.tensors on both ranks."""
    geometry = engram.build_geometry(layer_ids=(1, 14), base_table_size=101, compressed_vocab_size=32)
    manifest_path, raw_sources, bucket_files = _materialize_presharded_fixture(
        tmp_path, geometry, world=2, lcm_shards=None
    )

    import transformers
    monkeypatch.setattr(transformers, "PreTrainedTokenizerFast", lambda **kw: object())
    monkeypatch.setattr(ds_engram.engram, "build_compressed_token_map", lambda tok: (list(range(32)), 32))
    monkeypatch.setattr(ds_engram, "ReadinessTimings", SimpleNamespace(
        allocate=lambda frame, count: SimpleNamespace(
            timestamps=torch.zeros((2, 3 * count), dtype=torch.int64), frame=frame,
            buffers=lambda: {"readiness_timestamps": torch.zeros((2, 3 * count), dtype=torch.int64)},
        )
    ))

    class FakeEvent:
        def __init__(self, *, external=False):
            self.cuda_event = 11

        def record(self, stream):
            pass

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "stream")

    def host_alloc(name, shape, dtype):
        tensor = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(host_view=tensor, device_view=tensor)

    manifest = SimpleNamespace(metadata_path=tmp_path, snapshot=tmp_path, tensors={})
    config = SimpleNamespace(text={
        "engram_compressed_vocab_size": 32,
        "engram_layer_ids": [1, 14],
        "engram_vocab_size": 101,
        "engram_num_embeddings": list(geometry.num_embeddings),
    })

    # Rank 0 prepares with explicit --engram-presharded and no raw Engram tensors in manifest.tensors.
    r0_tables = Tables.prepare(
        manifest, config, tokens=16, device="cpu",
        sequence=torch.zeros(1, dtype=torch.int64), frame=torch.zeros(1, dtype=torch.int32),
        host_allocator=host_alloc, shard=TensorParallelShard(0, 2),
        engram_presharded=manifest_path,
    )
    expected_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert r0_tables.presharded_manifest_sha256 == expected_sha
    assert set(r0_tables.sources.keys()) == {1, 14}
    assert len(r0_tables.sources[1]) == 2
    assert r0_tables.sources[1][0].nbytes == r0_tables.partition(0, 0).rows * 256
    assert r0_tables.sources[1][1].nbytes == r0_tables.partition(0, 0).rows * 8

    raw_r0 = Tables(geometry, tuple(range(32)), raw_sources, {}, {}, None,
                    TensorParallelShard(0, 2), {}, None)
    pre_meta = r0_tables.export_metadata()
    raw_meta = raw_r0.export_metadata()
    assert [t["hash"] for t in pre_meta["tables"]] == [t["hash"] for t in raw_meta["tables"]]

    # Without --engram-presharded, an existing engram_presharded.json is NOT implicitly auto-loaded.
    with pytest.raises(KeyError, match="layers.1.engram.embed.weight"):
        Tables.prepare(
            manifest, config, tokens=16, device="cpu",
            sequence=torch.zeros(1, dtype=torch.int64), frame=torch.zeros(1, dtype=torch.int32),
            host_allocator=host_alloc, shard=TensorParallelShard(0, 2),
        )

    # Delete Rank 0's blobs and verify Rank 1 still prepares cleanly via Tables.prepare().
    for layer in (1, 14):
        for path in bucket_files[layer][0]:
            path.unlink()
    r1_tables = Tables.prepare(
        manifest, config, tokens=16, device="cpu",
        sequence=torch.zeros(1, dtype=torch.int64), frame=torch.zeros(1, dtype=torch.int32),
        host_allocator=host_alloc, shard=TensorParallelShard(1, 2),
        engram_presharded=manifest_path,
    )
    assert r1_tables.presharded_manifest_sha256 == expected_sha
    assert r1_tables.sources[14][0].nbytes == r1_tables.partition(1, 1).rows * 256
    assert len(r1_tables.resident_catalog()["tables"]) == 2


def test_engram_presharded_parameter_validation_and_provenance(tmp_path):
    """--engram-presharded validates explicitly and folds its SHA-256 into TARGET_WEIGHT and identity."""
    from dataclasses import replace

    from hyperflare_recipes.components.expert_placement import ExpertPlacement
    from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config

    manifest_a = tmp_path / "engram_a.json"
    manifest_a.write_text(json.dumps({"layers": {"1": []}}), encoding="utf-8")
    manifest_b = tmp_path / "engram_b.json"
    manifest_b.write_text(json.dumps({"layers": {"1": [], "14": []}}), encoding="utf-8")

    gb10_gpu = SimpleNamespace(capability=(12, 1), name="NVIDIA GB10", is_integrated=True, total_bytes=128 << 30)
    sm103_gpu = SimpleNamespace(capability=(10, 3), name="NVIDIA B300", is_integrated=False, total_bytes=260 << 30)
    base_ckpt = SimpleNamespace(
        alias="deepseek-v4.1-flash",
        exl3_codebook=None,
        trellismx_sidecar_bytes=None,
        scale_compressed_device_bytes={"csf": 1},
    )
    exl3_ckpt = SimpleNamespace(
        alias="deepseek-v4.1-flash-exl3",
        exl3_codebook="mul1",
        trellismx_sidecar_bytes=None,
        scale_compressed_device_bytes={},
    )

    # Valid on SM121 TP=2 non-EXL3.
    params_a = DeepSeek41Parameters(engram_presharded=str(manifest_a))
    ctx_gb10 = ParameterContext(checkpoint=base_ckpt, gpus=(gb10_gpu, gb10_gpu), world_size=2)
    params_a.validate(ctx_gb10)
    valid_cfg = bootstrap.PreparationConfig(
        devices=(0, 1),
        parameters=params_a,
        trellismx_sidecar_sha256="ab" * 32,
        is_sm121=True,
    )
    assert valid_cfg.engram_presharded == str(manifest_a)

    # Missing file rejected.
    with pytest.raises(UsageError, match="--engram-presharded file does not exist"):
        DeepSeek41Parameters(engram_presharded=str(tmp_path / "missing.json")).validate(ctx_gb10)

    # Reference SM103 rejected cleanly in both validate() and PreparationConfig.
    ctx_sm103 = ParameterContext(checkpoint=base_ckpt, gpus=(sm103_gpu,), world_size=1)
    with pytest.raises(UsageError, match="reference SM103 preparation does not support --engram-presharded"):
        params_a.validate(ctx_sm103)
    target = ExpertPlacement(384, tuple(range(160, 384)), tuple(range(256)))
    draft = ExpertPlacement(128, (), tuple(range(128)))
    sm103_cfg = SM103Config(
        tuple((f"layers.{i}.ffn", target) for i in range(40))
        + tuple((f"mtp.{i}.ffn", draft) for i in range(3))
    )
    sm103_params = replace(
        DeepSeek41Parameters(),
        row_shard_prefill=False,
        expert_scale_compression=replace(DeepSeek41Parameters().expert_scale_compression, encoding=None),
        engram_presharded=str(manifest_a),
    )
    with pytest.raises(ValueError, match="reference SM103 preparation does not support --engram-presharded"):
        bootstrap.PreparationConfig(devices=(0,), kernel_cache=tmp_path, sm103=sm103_cfg, parameters=sm103_params)

    # EXL3 rejected cleanly in both validate() and PreparationConfig.
    ctx_exl3 = ParameterContext(checkpoint=exl3_ckpt, gpus=(gb10_gpu, gb10_gpu), world_size=2)
    with pytest.raises(UsageError, match="EXL3 checkpoints do not support --engram-presharded"):
        params_a.validate(ctx_exl3)
    with pytest.raises(ValueError, match="EXL3 checkpoints do not support --engram-presharded"):
        bootstrap.PreparationConfig(devices=(0, 1), parameters=params_a, is_exl3=True, is_sm121=True)

    # manifest_parameters records TARGET_WEIGHT digest that tracks manifest content.
    entries_none = dict((k, (s, v)) for k, s, v in DeepSeek41Parameters().manifest_parameters(ctx_gb10))
    assert "deepseek41.engram_presharded_sha256" not in entries_none

    entries_a = dict((k, (s, v)) for k, s, v in params_a.manifest_parameters(ctx_gb10))
    entries_b = dict((k, (s, v)) for k, s, v in DeepSeek41Parameters(engram_presharded=str(manifest_b)).manifest_parameters(ctx_gb10))
    sha_a = hashlib.sha256(manifest_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(manifest_b.read_bytes()).hexdigest()
    assert entries_a["deepseek41.engram_presharded_sha256"] == (ParameterScope.TARGET_WEIGHT, sha_a)
    assert entries_b["deepseek41.engram_presharded_sha256"] == (ParameterScope.TARGET_WEIGHT, sha_b)
    assert sha_a != sha_b

    # _preparation_identity_payload folds engram_presharded_sha256 when present and omits when None.
    id_none = bootstrap._preparation_identity_payload({"k": 1}, ["h0"], world_size=2)
    id_a = bootstrap._preparation_identity_payload({"k": 1}, ["h0"], world_size=2, engram_presharded_sha256=sha_a)
    assert "engram_presharded_sha256" not in id_none
    assert id_a["engram_presharded_sha256"] == sha_a
