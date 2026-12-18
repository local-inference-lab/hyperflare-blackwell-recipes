# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the NemoChonk Tekken v15 tokenizer converter, Jinja template, and frontend."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
from typing import Any

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
import pytest
import tiktoken
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from hyperflare_recipes.recipes.nemochonk.config import VOCAB_SIZE
from hyperflare_recipes.recipes.nemochonk.frontend import (
    CHAT_TEMPLATE_PATH,
    EOS_TOKEN_ID,
    prepare_frontend,
    runtime_assets,
)
from hyperflare_recipes.recipes.nemochonk.tokenizer import (
    NUM_SPECIAL_TOKENS,
    REQUIRED_CONTROL_TOKENS,
    convert,
    convert_tekken,
)

NANO_CHECKPOINT = Path("/data/checkpoints/NemoChonk-Nano-95B-A7B-Preview")
FLASH_CHECKPOINT = Path("/data/checkpoints/NemoChonk-Flash-422B-A24B-Preview")

V15_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

MARK_SENTINEL = "\x1e"


class _TemplateError(RuntimeError):
    """Error raised by Jinja ``raise_exception`` calls during template tests."""


class _MarkExtension(Extension):
    """Minimal Jinja2 extension translating Helios ``{% mark %}`` tags into a sentinel."""

    tags = {"mark"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        return nodes.Output([nodes.Const(MARK_SENTINEL)], lineno=lineno)


def _render_template(**context: Any) -> tuple[str, list[int]]:
    """Render the NemoChonk chat template and return ``(text, mark_char_offsets)``."""
    env = jinja2.Environment(extensions=[_MarkExtension])
    env.filters["tojson"] = lambda value, **kw: json.dumps(
        value, ensure_ascii=kw.get("ensure_ascii", False), sort_keys=kw.get("sort_keys", False)
    )

    def _raise_exception(message: str) -> None:
        raise _TemplateError(message)

    env.globals["raise_exception"] = _raise_exception
    template = env.from_string(CHAT_TEMPLATE_PATH.read_text(encoding="utf-8"))
    raw = template.render(**context)
    parts = raw.split(MARK_SENTINEL)
    offsets: list[int] = []
    pos = 0
    for segment in parts[:-1]:
        pos += len(segment)
        offsets.append(pos)
    return "".join(parts), offsets


def _make_special_tokens(count: int) -> list[dict[str, Any]]:
    tokens: list[dict[str, Any]] = []
    for rank in range(count):
        token_str = REQUIRED_CONTROL_TOKENS.get(rank, f"<SPECIAL_{rank}>")
        tokens.append(
            {
                "rank": rank,
                "token_str": token_str,
                "is_control": token_str not in ("[THINK]", "[/THINK]"),
            }
        )
    return tokens


def _make_synthetic_tekken(
    *,
    num_special: int = 40,
    extra_merges: tuple[bytes, ...] = (
        b"ab",
        b"cd",
        b"bc",
        b"abc",
        b"bcd",
        b"abcd",
        b"he",
        b"ll",
        b"lo",
        b"hel",
        b"llo",
        b"hello",
        b" world",
        b"12",
        b"23",
        b"123",
        b"456",
        b"789",
        b"\xe6\x97\xa5",  # 日
        b"\xe6\x9c\xac",  # 本
        b"\xe6\x97\xa5\xe6\x9c\xac",  # 日本
    ),
) -> dict[str, Any]:
    vocab: list[dict[str, Any]] = []
    for byte in range(256):
        vocab.append(
            {
                "rank": byte,
                "token_bytes": base64.b64encode(bytes([byte])).decode("ascii"),
                "token_str": chr(byte) if byte < 128 else None,
            }
        )
    for offset, token_bytes in enumerate(extra_merges, start=256):
        vocab.append(
            {
                "rank": offset,
                "token_bytes": base64.b64encode(token_bytes).decode("ascii"),
                "token_str": token_bytes.decode("utf-8", errors="ignore"),
            }
        )
    vocab_size = num_special + len(vocab)
    return {
        "config": {
            "pattern": V15_PATTERN,
            "num_vocab_tokens": vocab_size,
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": _make_special_tokens(num_special),
    }


def _tiktoken_from_tekken(data: dict[str, Any]) -> tiktoken.Encoding:
    cfg = data["config"]
    inner = cfg["default_vocab_size"] - cfg["default_num_special_tokens"]
    mergeable_ranks = {
        base64.b64decode(entry["token_bytes"]): entry["rank"]
        for entry in data["vocab"][:inner]
    }
    return tiktoken.Encoding(
        name="tekken_v15_ref",
        pat_str=cfg["pattern"],
        mergeable_ranks=mergeable_ranks,
        special_tokens={},
    )


def _reference_encode_with_specials(
    tik: tiktoken.Encoding,
    special_tokens: list[dict[str, Any]],
    num_special: int,
    text: str,
) -> list[int]:
    st_map = {st["token_str"]: st["rank"] for st in special_tokens}
    sp_re = re.compile(
        "|".join(re.escape(k) for k in sorted(st_map, key=len, reverse=True))
    )
    out: list[int] = []
    pos = 0
    for match in sp_re.finditer(text):
        if match.start() > pos:
            out.extend(t + num_special for t in tik.encode(text[pos : match.start()]))
        out.append(st_map[match.group(0)])
        pos = match.end()
    if pos < len(text):
        out.extend(t + num_special for t in tik.encode(text[pos:]))
    return out


@pytest.fixture(scope="module")
def real_nano_tokenizer() -> tuple[Tokenizer, dict[str, Any], tiktoken.Encoding]:
    tekken_path = NANO_CHECKPOINT / "tekken.json"
    if not tekken_path.exists():
        pytest.skip(f"checkpoint Tekken file is not present: {tekken_path}")
    data = json.loads(tekken_path.read_text(encoding="utf-8"))
    tok = convert(NANO_CHECKPOINT)
    tik = _tiktoken_from_tekken(data)
    return tok, data, tik


def test_synthetic_mini_tekken_conversion_and_tiktoken_parity():
    data = _make_synthetic_tekken()
    num_special = data["config"]["default_num_special_tokens"]
    vocab_size = data["config"]["default_vocab_size"]

    tok = convert_tekken(data, expected_vocab_size=None, expected_num_special=None)
    tik = _tiktoken_from_tekken(data)

    assert tok.get_vocab_size(with_added_tokens=True) == vocab_size
    assert tok.get_vocab_size(with_added_tokens=False) == vocab_size

    serialized = json.loads(tok.to_str())
    assert serialized["model"]["type"] == "BPE"
    assert serialized["model"]["ignore_merges"] is True
    assert serialized["post_processor"]["type"] == "ByteLevel"
    assert serialized["decoder"]["type"] == "ByteLevel"
    assert serialized["pre_tokenizer"]["type"] == "Sequence"
    assert serialized["pre_tokenizer"]["pretokenizers"][1]["type"] == "ByteLevel"
    assert len(serialized["added_tokens"]) == num_special
    for entry in serialized["added_tokens"]:
        assert entry["special"] is True
        assert entry["normalized"] is False
        assert serialized["model"]["vocab"][entry["content"]] == entry["id"]

    # Confirm multi-split token "abcd" emits both ("ab", "cd") and ("a", "bcd") / ("abc", "d") merges.
    merges = {tuple(pair) for pair in serialized["model"]["merges"]}
    assert ("ab", "cd") in merges
    assert ("a", "bcd") in merges
    assert ("abc", "d") in merges

    for tid, token_str in REQUIRED_CONTROL_TOKENS.items():
        assert tok.token_to_id(token_str) == tid
        assert tok.id_to_token(tid) == token_str
        assert tok.encode(token_str, add_special_tokens=False).ids == [tid]

    samples = [
        "",
        "hello world",
        "abcd xabcdy abcde abcdabcd",
        "1 12 123 1234 12345 123456 1234567 1234567890",
        "日本語 🚀🔥 \U0010fffd",
        "def f(x):\n    return x + 1234567\n",
    ]
    for sample in samples:
        expected = [t + num_special for t in tik.encode(sample)]
        actual = tok.encode(sample, add_special_tokens=False).ids
        assert actual == expected, f"mismatch on {sample!r}"
        assert tok.decode(actual, skip_special_tokens=False) == sample

    prompt = (
        '<s>[SYSTEM_PROMPT]hello[/SYSTEM_PROMPT]'
        '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        '[INST]abcd 1234567[/INST][THINK]日本[/THINK]hello world</s>'
    )
    expected_prompt_ids = _reference_encode_with_specials(
        tik, data["special_tokens"], num_special, prompt
    )
    actual_prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
    assert actual_prompt_ids == expected_prompt_ids
    assert tok.decode(actual_prompt_ids, skip_special_tokens=False) == prompt

    reloaded = Tokenizer.from_str(tok.to_str())
    assert reloaded.encode(prompt, add_special_tokens=False).ids == expected_prompt_ids


def test_tekken_validation_rejects_invalid_definitions(tmp_path: Path):
    base = _make_synthetic_tekken()

    wrong_version = json.loads(json.dumps(base))
    wrong_version["config"]["version"] = "v13"
    with pytest.raises(ValueError, match="v15"):
        convert_tekken(wrong_version, expected_vocab_size=None, expected_num_special=None)

    # Full NemoChonk convert() enforces exact 262,144 vocabulary and 1,000 special tokens.
    (tmp_path / "tekken.json").write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ValueError, match="262144"):
        convert(tmp_path)

    bad_control = json.loads(json.dumps(base))
    bad_control["special_tokens"][34]["token_str"] = "<WRONG_THINK>"
    with pytest.raises(ValueError, match="34"):
        convert_tekken(bad_control, expected_vocab_size=None, expected_num_special=None)

    missing_byte = json.loads(json.dumps(base))
    missing_byte["vocab"] = missing_byte["vocab"][1:]
    missing_byte["config"]["default_vocab_size"] -= 1
    for idx, entry in enumerate(missing_byte["vocab"]):
        entry["rank"] = idx
    with pytest.raises(ValueError, match="256 single-byte"):
        convert_tekken(missing_byte, expected_vocab_size=None, expected_num_special=None)


def test_real_checkpoint_tekken_conversion_and_tiktoken_parity(real_nano_tokenizer):
    tok, data, tik = real_nano_tokenizer

    assert tok.get_vocab_size(with_added_tokens=True) == VOCAB_SIZE
    assert tok.get_vocab_size(with_added_tokens=False) == VOCAB_SIZE

    serialized = json.loads(tok.to_str())
    assert len(serialized["added_tokens"]) == NUM_SPECIAL_TOKENS
    assert serialized["model"]["ignore_merges"] is True
    for idx, entry in enumerate(serialized["added_tokens"]):
        assert entry["id"] == idx
        assert entry["special"] is True
        assert entry["normalized"] is False
        assert serialized["model"]["vocab"][entry["content"]] == idx

    expected_key_tokens = {
        0: "<unk>",
        1: "<s>",
        2: "</s>",
        3: "[INST]",
        4: "[/INST]",
        9: "[TOOL_CALLS]",
        10: "[IMG]",
        11: "<pad>",
        12: "[IMG_BREAK]",
        13: "[IMG_END]",
        17: "[SYSTEM_PROMPT]",
        18: "[/SYSTEM_PROMPT]",
        32: "[ARGS]",
        34: "[THINK]",
        35: "[/THINK]",
        36: "[MODEL_SETTINGS]",
        37: "[/MODEL_SETTINGS]",
    }
    for tid, token_str in expected_key_tokens.items():
        assert tok.token_to_id(token_str) == tid
        assert tok.id_to_token(tid) == token_str
        assert tok.encode(token_str, add_special_tokens=False).ids == [tid]

    diverse_cases = [
        "",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog. Don't you think we'd've gone?",
        "1 12 123 1234 12345 123456 1234567 1234567890 123456789012345",
        "2026-12-17T18:30:22.123456Z 1,234,567.890123 0xDEADBEEF123456",
        "٠ ١٢ ١٢٣ ١٢٣٤ ١٢٣٤٥ ١٢٣٤٥٦٧ ０１２３４５６７８９",
        "混合专家架构包含七十二个子层，支持百万级上下文窗口。日本語テスト 🚀🔥",
        "한국어 토큰화 테스트 1234567원. مَرْحَبًا ١٢٣٤٥. नमस्ते दुनिया। สวัสดีชาวโลก",
        "👋🏻 👩🏾‍💻 👨‍👩‍👧‍👦 🏳️‍🌈 🇺🇸 1️⃣ \U0010fffd 𠀀𪛖",
        "def fib(n: int) -> list[int]:\n    return [0, 1] if n >= 2 else [0][:n]\n",
        "__global__ void f(const float* __restrict__ x, int n) { if (n > 0) x; }\n",
        "/// http://a/b//c/\n   \t\t\r\n   trailing   ",
    ]
    for text in diverse_cases:
        expected = [t + NUM_SPECIAL_TOKENS for t in tik.encode(text)]
        actual = tok.encode(text, add_special_tokens=False).ids
        assert actual == expected, f"tiktoken mismatch on {text!r}"
        assert tok.decode(actual, skip_special_tokens=False) == text

    v15_prompt = (
        "<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"
        '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather"}}][/AVAILABLE_TOOLS]'
        '[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS]'
        "[INST]Weather in Paris for 1234567? 🚀[/INST]"
        '[THINK]Let me check 日本語.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'
        "[TOOL_RESULTS]Sunny, 22°C[/TOOL_RESULTS]"
        "[THINK]Got it.[/THINK]It is sunny and 22°C in Paris.</s>"
    )
    expected_ids = _reference_encode_with_specials(
        tik, data["special_tokens"], NUM_SPECIAL_TOKENS, v15_prompt
    )
    actual_ids = tok.encode(v15_prompt, add_special_tokens=False).ids
    assert actual_ids == expected_ids
    assert tok.decode(actual_ids, skip_special_tokens=False) == v15_prompt

    # Verify incremental decoding matches full decode across interleaved special and multi-byte tokens.
    stream = DecodeStream(skip_special_tokens=False)
    streamed = [
        piece for tid in actual_ids if (piece := stream.step(tok, tid)) is not None
    ]
    assert "".join(streamed) == v15_prompt

    # Clearing added_tokens mirrors Helios ordinary_tokenizer and must never emit IDs < 1000.
    ordinary_payload = json.loads(tok.to_str())
    ordinary_payload["added_tokens"] = []
    ordinary_tok = Tokenizer.from_str(json.dumps(ordinary_payload))
    for st in data["special_tokens"]:
        ord_ids = ordinary_tok.encode(st["token_str"], add_special_tokens=False).ids
        assert all(tid >= NUM_SPECIAL_TOKENS for tid in ord_ids)


def test_flash_checkpoint_matches_nano_tekken_when_present():
    nano = NANO_CHECKPOINT / "tekken.json"
    flash = FLASH_CHECKPOINT / "tekken.json"
    if not (nano.exists() and flash.exists()):
        pytest.skip("both Nano and Flash checkpoints are not present")
    assert prepare_frontend(FLASH_CHECKPOINT) == prepare_frontend(NANO_CHECKPOINT)


def test_chat_template_header_and_mark_annotations():
    source = CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: Apache-2.0" in source
    assert "{%- mark -%}" in source


def test_chat_template_rendering_and_boundaries():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    messages = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "reasoning_content": "Call get_weather.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22°C"},
        {
            "role": "assistant",
            "reasoning": "Summarize result.",
            "content": "It is sunny and 22°C.",
        },
        {"role": "user", "content": [{"type": "text", "text": "And tomorrow?"}]},
    ]

    rendered, marks = _render_template(messages=messages, tools=tools)
    expected = (
        "<s>"
        "[SYSTEM_PROMPT]You are concise.[/SYSTEM_PROMPT]"
        f"[AVAILABLE_TOOLS]{json.dumps(tools, ensure_ascii=False)}[/AVAILABLE_TOOLS]"
        '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        "[INST]Weather in Paris?[/INST]"
        '[THINK]Call get_weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'
        "[TOOL_RESULTS]Sunny, 22°C[/TOOL_RESULTS]"
        "[THINK]Summarize result.[/THINK]It is sunny and 22°C.</s>"
        "[INST]And tomorrow?[/INST]"
    )
    assert rendered == expected

    # Preamble appears once, immediately before the first user [INST].
    assert rendered.count("[AVAILABLE_TOOLS]") == 1
    assert rendered.count("[MODEL_SETTINGS]") == 1

    # Message boundary marks occur immediately after each message terminator in output order.
    assert marks == sorted(marks)
    assert len(marks) == len(messages)
    boundaries = [rendered[:offset] for offset in marks]
    assert boundaries[0].endswith("[/SYSTEM_PROMPT]")
    assert boundaries[1].endswith("[/INST]")
    assert boundaries[2].endswith("</s>")
    assert boundaries[3].endswith("[/TOOL_RESULTS]")
    assert boundaries[4].endswith("</s>")
    assert boundaries[5] == rendered


def test_chat_template_reasoning_effort_validation_and_discovery():
    messages = [{"role": "user", "content": "Hi"}]

    # Default when omitted or None is "high".
    default_text, _ = _render_template(messages=messages)
    none_text, _ = _render_template(messages=messages, reasoning_effort=None)
    assert (
        default_text
        == '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]'
    )
    assert none_text == default_text

    # Allowed effort levels render cleanly and distinctly.
    rendered_by_effort = {}
    for effort in ("low", "high", "max"):
        text, _ = _render_template(messages=messages, reasoning_effort=effort)
        assert f'[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS]' in text
        rendered_by_effort[effort] = text
    assert len(set(rendered_by_effort.values())) == 3

    # Unsupported effort levels raise via raise_exception for Helios auto-discovery.
    for invalid in ("medium", "xhigh", "__flare_unknown_effort__", "", "none"):
        with pytest.raises(_TemplateError, match="reasoning_effort"):
            _render_template(messages=messages, reasoning_effort=invalid)


def test_chat_template_tool_call_argument_variants_and_multimodal_parts():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe."},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"function": {"name": "a", "arguments": '{"k": 1}'}},
                {"function": {"name": "b", "arguments": None}},
            ],
        },
    ]
    rendered, _ = _render_template(messages=messages, reasoning_effort="low")
    assert rendered == (
        '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
        "[INST][IMG]Describe.[/INST]"
        '[TOOL_CALLS]a[ARGS]{"k": 1}[TOOL_CALLS]b[ARGS]{}</s>'
    )


def test_chat_template_tokens_align_with_real_tokenizer(real_nano_tokenizer):
    tok, _, _ = real_nano_tokenizer
    rendered, marks = _render_template(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "2 + 2?"},
            {"role": "assistant", "reasoning_content": "4.", "content": "4"},
            {"role": "user", "content": "Thanks."},
        ],
        reasoning_effort="max",
    )
    ids = tok.encode(rendered, add_special_tokens=False).ids
    assert ids[0] == 1  # <s>
    assert 17 in ids and 18 in ids  # [SYSTEM_PROMPT] ... [/SYSTEM_PROMPT]
    assert 36 in ids and 37 in ids  # [MODEL_SETTINGS] ... [/MODEL_SETTINGS]
    assert ids.count(3) == 2 and ids.count(4) == 2  # [INST] ... [/INST]
    assert 34 in ids and 35 in ids  # [THINK] ... [/THINK]
    assert 2 in ids  # </s>
    assert len(marks) == 4


def test_prepare_frontend_and_runtime_assets_synthetic(tmp_path: Path):
    tekken = {
        "config": {
            "pattern": V15_PATTERN,
            "num_vocab_tokens": VOCAB_SIZE,
            "default_vocab_size": VOCAB_SIZE,
            "default_num_special_tokens": NUM_SPECIAL_TOKENS,
            "version": "v15",
        },
        "special_tokens": _make_special_tokens(NUM_SPECIAL_TOKENS),
        "vocab": [],
    }
    (tmp_path / "tekken.json").write_text(json.dumps(tekken), encoding="utf-8")

    frontend = prepare_frontend(tmp_path)
    assert frontend["eos_token_ids"] == [EOS_TOKEN_ID]
    assert frontend["tokenizer"]["bos_token"] == "<s>"
    assert frontend["tokenizer"]["eos_token"] == "</s>"
    assert frontend["tokenizer"]["unk_token"] == "<unk>"
    assert frontend["tokenizer"]["pad_token"] == "<pad>"
    additional = frontend["tokenizer"]["additional_special_tokens"]["values"]
    for control in ("[INST]", "[/INST]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"):
        assert control in additional
    assert not any(tok.startswith("<SPECIAL_") for tok in additional)

    # Validate FrontendSettings wire compatibility with Helios protobuf export.
    from ignition.declaration import SamplingDefaults
    from ignition.preparation.core_proto import serving
    from ignition.preparation.runtime_core_pb2 import ModelIndex

    index = ModelIndex()
    serving(
        index,
        dict(
            assets={"tokenizer": {}, "chat_template": {}},
            frontend=frontend,
            sampling_defaults=SamplingDefaults(
                temperature=1.0, top_p=1.0, top_k=-1, min_p=0.005
            ).as_dict(),
        ),
    )
    restored = ModelIndex.FromString(index.SerializeToString())
    assert list(restored.frontend.eos_token_ids) == [2]
    assert restored.frontend.tokenizer.bos_token == "<s>"
    assert restored.frontend.tokenizer.eos_token == "</s>"
    assert restored.frontend.tokenizer.pad_token == "<pad>"
    assert restored.frontend.tokenizer.unk_token == "<unk>"

    mini_tok = convert_tekken(
        _make_synthetic_tekken(), expected_vocab_size=None, expected_num_special=None
    )
    assets = runtime_assets(mini_tok)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert "text" in assets["tokenizer"]
    assert Tokenizer.from_str(assets["tokenizer"]["text"]).get_vocab_size() == mini_tok.get_vocab_size()
    template_path = Path(assets["chat_template"]["path"])
    assert template_path.is_absolute()
    assert template_path == CHAT_TEMPLATE_PATH
    assert template_path.is_file()


def test_prepare_frontend_and_runtime_assets_real_checkpoint(real_nano_tokenizer):
    tok, _, _ = real_nano_tokenizer
    frontend = prepare_frontend(NANO_CHECKPOINT)
    assert frontend["eos_token_ids"] == [2]
    assert frontend["tokenizer"]["bos_token"] == "<s>"
    assert frontend["tokenizer"]["eos_token"] == "</s>"
    assert frontend["tokenizer"]["unk_token"] == "<unk>"
    assert frontend["tokenizer"]["pad_token"] == "<pad>"

    assets = runtime_assets(tok)
    assert assets["tokenizer"]["text"] == tok.to_str()
    assert Path(assets["chat_template"]["path"]) == CHAT_TEMPLATE_PATH
