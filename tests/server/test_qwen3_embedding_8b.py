# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare native HTTP embeddings with individual Transformers forwards on SM120."""

import base64
import json
import os
import urllib.error
import urllib.request

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes.qwen3_embedding_8b.bootstrap import CAPACITIES
from hyperflare_recipes.recipes.qwen3_embedding_8b.recipe import CONTEXT, HIDDEN, MODEL, VOCAB


@pytest.fixture(scope="module")
def embed():
    url = os.environ.get("FLARE_QWEN3_EMBEDDING_8B_TEST_URL")
    if not url:
        pytest.skip("requires a native Qwen3-Embedding-8B server")

    def request(inputs, **options):
        body = json.dumps(dict(model=MODEL, input=inputs, **options)).encode()
        req = urllib.request.Request(url.rstrip("/") + "/v1/embeddings", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            reply = json.load(response)
        items = reply["data"]
        assert [item["index"] for item in items] == list(range(len(items)))
        values = [item["embedding"] for item in items]
        if options.get("encoding_format") == "base64":
            result = torch.stack([torch.frombuffer(bytearray(base64.b64decode(value)), dtype=torch.float32)
                                  for value in values])
        else:
            result = torch.tensor(values)
        assert result.shape[1] == options.get("dimensions", HIDDEN)
        torch.testing.assert_close(result.norm(dim=1), torch.ones(len(items)), atol=1e-5, rtol=0)
        return result, reply["usage"]["prompt_tokens"]

    return request


@pytest.mark.parametrize("ids, options", [([VOCAB], {}), ([1] * (CONTEXT + 1), {}), ([1], {"dimensions": HIDDEN + 1})],
                         ids=("vocabulary", "context", "dimensions"))
def test_reject_out_of_range(embed, ids, options):
    with pytest.raises(urllib.error.HTTPError) as error:
        embed(ids, **options)
    assert error.value.code == 400


@torch.inference_mode()
def test_packed_replay_against_transformers(embed):
    snapshot = os.environ.get("FLARE_QWEN3_EMBEDDING_8B_SNAPSHOT")
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not snapshot:
        pytest.skip("requires CUDA and the Qwen3-Embedding-8B checkpoint")
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True, use_safetensors=True,
                                      dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()

    def reference(ids):
        tokens = torch.tensor([ids], device="cuda")
        last = model(input_ids=tokens, use_cache=False).last_hidden_state[0, -1]
        return F.normalize(last.float(), dim=0).cpu()

    def check(inputs, token_count, expected, **options):
        actual, count = embed(inputs, **options)
        assert count == token_count
        assert actual.shape == expected.shape
        assert F.cosine_similarity(actual, expected).min() >= 0.999

    texts = ["The capital of France is Paris.", "温度计测量温度。", "What is the capital of France?"]
    ids = [tokenizer.encode(text) for text in texts]
    expected = torch.stack([reference(row) for row in ids])
    check(texts, sum(map(len, ids)), expected)
    check(ids, sum(map(len, ids)), expected, encoding_format="base64")
    check(texts[0], len(ids[0]), F.normalize(expected[:1, :512]), dimensions=512)
    check(texts[:1] * 33, 33 * len(ids[0]), expected[:1].expand(33, -1), encoding_format="base64")

    # Alternate the anchor lane and cover every exact packed capacity.
    suffix = tokenizer.encode("")
    passage = tokenizer.encode("Light passing through a prism separates into colors. ", add_special_tokens=False)
    for i, size in enumerate(CAPACITIES):
        length = size - len(ids[2]) - len(suffix)
        row = (passage * (length // len(passage) + 1))[:length] + suffix
        batch = [ids[2], row]
        vectors = [expected[2], reference(row)]
        if i % 2:
            batch.reverse()
            vectors.reverse()
        check(batch, size, torch.stack(vectors), encoding_format="base64")

    text = " hello" * (CONTEXT - 1)
    tokens = tokenizer.encode(text)
    assert len(tokens) == CONTEXT
    check(text, CONTEXT, reference(tokens)[None])
