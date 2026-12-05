"""Replay a tool call cut off by the output limit without corrupting the next turn."""

import unittest

from scripts.bench_coding import record_coding_turn


class CodingHistoryTests(unittest.TestCase):
    def test_incomplete_arguments_stay_in_receipt_and_completed_call_gets_its_fixture(self):
        truncated = {"name": "read_file", "arguments": '{"path":"src/'}
        complete = {"call_id": "tool_12", "name": "run_tests", "arguments": '{"package":"ds-engine"}'}
        reply = {
            "status": "incomplete",
            "reasoning_text": "",
            "assistant_text": "I will test the queue.",
            "tool_calls": [truncated, complete],
        }
        history = []
        receipt = record_coding_turn(reply, history, stream_id=1, turn=1)

        self.assertEqual(receipt["invalid_tool_calls"], [truncated])
        self.assertEqual(receipt["valid_tool_calls"], 1)
        self.assertEqual(history[0], {"role": "assistant", "content": reply["assistant_text"]})
        self.assertEqual(history[1:], [
            {"type": "function_call", **complete},
            {"type": "function_call_output", "call_id": "tool_12",
             "output": "test result: ok. 4 passed; 0 failed; finished in 0.01s\n"},
        ])
