"""DeepSeek V3 / V3.1 streaming parsers scan a long call once, not once per chunk."""

import json
import random
import re
import unittest
from unittest.mock import patch

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call import deepseekv3_detector, deepseekv31_detector
from sglang.srt.function_call.deepseekv3_detector import DeepSeekV3Detector
from sglang.srt.function_call.deepseekv31_detector import DeepSeekV31Detector
from sglang.srt.function_call.utils import _DelimiterScan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")

CALLS_BEGIN = "<｜tool▁calls▁begin｜>"
CALLS_END = "<｜tool▁calls▁end｜>"
CALL_BEGIN = "<｜tool▁call▁begin｜>"
CALL_END = "<｜tool▁call▁end｜>"
SEP = "<｜tool▁sep｜>"
SPECIAL = re.compile("(<｜[^｜]*｜>)")

TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="write_file",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
            },
        ),
    )
]


def _v3_call(name, args):
    return f"{CALL_BEGIN}function{SEP}{name}\n```json\n{args}\n```{CALL_END}"


def _v31_call(name, args):
    return f"{CALL_BEGIN}{name}{SEP}{args}{CALL_END}"


def _chunks(text, size):
    # Special tokens arrive whole; other text in pieces of `size` characters.
    for part in SPECIAL.split(text):
        if SPECIAL.fullmatch(part):
            yield part
        else:
            for i in range(0, len(part), size):
                yield part[i : i + size]


class _CountingRe:
    """Stands in for the `re` module and counts the characters searched."""

    def __init__(self):
        self.scanned = 0

    def __getattr__(self, name):
        return getattr(re, name)

    def search(self, pattern, string, flags=0):
        self.scanned += len(string)
        return re.search(pattern, string, flags)

    def match(self, pattern, string, flags=0):
        self.scanned += len(string)
        return re.match(pattern, string, flags)


class TestDeepSeekV3StreamingScan(CustomTestCase):
    CASES = [
        (deepseekv3_detector, DeepSeekV3Detector, _v3_call),
        (deepseekv31_detector, DeepSeekV31Detector, _v31_call),
    ]

    def _stream(self, detector_cls, text, size=4):
        detector = detector_cls()
        names, args = [], {}
        for piece in _chunks(text, size):
            for result in detector.parse_streaming_segments(piece, TOOLS):
                for call in result.calls:
                    if call.name:
                        names.append(call.name)
                    args[call.tool_index] = args.get(call.tool_index, "") + (
                        call.parameters or ""
                    )
        return names, args

    def test_long_call_is_scanned_in_linear_time(self):
        """Streaming one long call must not rescan the whole buffer on every chunk."""
        content = "x = 1\n" * 3000
        args = json.dumps({"path": "a.py", "content": content})
        for module, detector_cls, call in self.CASES:
            with self.subTest(detector=detector_cls.__name__):
                text = f"Sure.{CALLS_BEGIN}{call('write_file', args)}{CALLS_END}"
                counting = _CountingRe()
                with patch.object(module, "re", counting):
                    names, streamed = self._stream(detector_cls, text)
                self.assertEqual(names, ["write_file"])
                self.assertEqual(json.loads(streamed[0]), json.loads(args))
                self.assertLess(counting.scanned, 4 * len(text))


class TestDelimiterScan(CustomTestCase):
    def test_matches_non_greedy_regex_on_growing_buffers(self):
        delims = (CALL_BEGIN, SEP, "\n```json\n", "\n```")
        pattern = re.compile("(.*?)".join(map(re.escape, delims)), re.DOTALL)
        # Fragments that look like, or overlap, the delimiters.
        alphabet = list(delims) + ["\n", "`", "``", "json", "a", "<｜", "｜>", "\n```j"]
        rng = random.Random(0)
        for _ in range(500):
            scan, text = _DelimiterScan(*delims), ""
            for _ in range(40):
                roll = rng.random()
                if roll < 0.05:
                    text = text[rng.randrange(len(text) + 1) :]  # buffer trimmed
                else:
                    text += "".join(rng.choice(alphabet) for _ in range(3))
                found = scan.find(text)
                match = pattern.search(text)
                if match is None:
                    self.assertLess(len(found), len(delims), text)
                else:
                    # Each delimiter starts where the group before it ends.
                    starts = (match.start(),) + tuple(
                        match.end(g) for g in range(1, len(delims))
                    )
                    self.assertEqual(found, starts, text)


if __name__ == "__main__":
    unittest.main()
