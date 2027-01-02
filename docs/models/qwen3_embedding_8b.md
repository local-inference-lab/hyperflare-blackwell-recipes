# Qwen3-Embedding-8B

The `qwen3-embedding-8b` recipe prepares
[Qwen/Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B/tree/1d8ad4ca9b3dd8059ad90a75d4983776a23d44af)
in BF16 on one SM120 GPU. Use the [preparation environment](../model-preparation.md#environment-setup)
and run the exported core with Flare.

```sh
ignition export qwen3-embedding-8b --gpus 0
flare run "$EXPORTED_DIRECTORY/model.safetensors"
```

## Request format

Send documents as plain strings. Include any retrieval instruction in the
query string. The text frontend appends the checkpoint's end-of-text token
(151643). Token arrays go directly to the encoder, so include that token
when matching text inputs. The 32,768-token limit includes framing.

```sh
curl http://127.0.0.1:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-Embedding-8B","input":["What is the capital of France?","Paris is the capital of France."]}'
```

## Execution and qualification

The encoder packs up to 32 inputs and 32,768 tokens into one `ENCODE`
submission. Each sequence has independent causal attention and positions.
Each input runs in one pass without KV pages or continuation rows.
Ignition rejects `--prefill-chunk-size` for this recipe. Use
`--max-concurrency` at export to lower the admission limit. Graph lanes
round up to the next power of two.

After the last attention layer, only the final token of each input passes
through the output projection and feed-forward block. In each block,
SwiGLU writes its result into the gate columns of the packed gate/up
projection. The down projection reads those columns with the original
row stride. The graph normalizes the 4,096-dimensional result in FP32.

The default TP1 catalog on an RTX PRO 6000 Blackwell Max-Q has 60 graphs
sharing a 2,714 MiB capture pool. Run the native comparison with the
server running, the pinned snapshot available locally and sufficient GPU
memory for a separate BF16 Transformers model.

```sh
FLARE_RUN_CUDA_TESTS=1 \
FLARE_QWEN3_EMBEDDING_8B_SNAPSHOT="$SNAPSHOT" \
FLARE_QWEN3_EMBEDDING_8B_TEST_URL=http://127.0.0.1:8000 \
python -m pytest -q tests/server/test_qwen3_embedding_8b.py
```

The comparison checks text and token inputs, normalized prefixes, request
ordering, every packed capacity and the full single-sequence limit. Each
embedding must have cosine similarity of at least 0.999 to its individual
Transformers reference.
