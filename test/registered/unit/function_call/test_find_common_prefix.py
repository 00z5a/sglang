import json
import random

import pytest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.utils import _find_common_prefix
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(2, "base-a-test-cpu")


def _reference(s1: str, s2: str) -> str:
    i = 0
    while i < min(len(s1), len(s2)) and s1[i] == s2[i]:
        i += 1
    return s1[:i]


@pytest.mark.parametrize(
    "s1, s2",
    [
        ("", ""),
        ("", "abc"),
        ("abc", ""),
        ("abc", "abc"),
        ("abc", "abx"),
        ("abc", "xbc"),
        ("ab", "abc"),
        ("abcd", "ab"),
        ('{"a": "x\\u00', '{"a": "x\\u00e9"}'),
        ("éè", "éê"),
    ],
)
def test_find_common_prefix_cases(s1, s2):
    assert _find_common_prefix(s1, s2) == _reference(s1, s2)


def test_find_common_prefix_matches_reference_on_random_strings():
    rng = random.Random(0)
    alphabet = 'ab"\\é'
    for _ in range(20000):
        s1 = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        if rng.random() < 0.8:
            cut = rng.randint(0, len(s1))
            tail = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
            s2 = s1[:cut] + tail
        else:
            s2 = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert _find_common_prefix(s1, s2) == _reference(s1, s2)


def test_streamed_long_argument_is_reassembled_exactly():
    tool = Tool(
        type="function",
        function=Function(
            name="write",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
            },
        ),
    )
    args = {"path": "a.py", "content": 'print("x\\n")\n' * 400}
    text = (
        "<tool_call>\n"
        + json.dumps({"name": "write", "arguments": args})
        + "\n</tool_call>"
    )
    parser = FunctionCallParser([tool], "qwen")
    streamed = ""
    for i in range(0, len(text), 3):
        _, calls = parser.parse_stream_chunk(text[i : i + 3])
        streamed += "".join(c.parameters or "" for c in calls)
    assert json.loads(streamed) == args
