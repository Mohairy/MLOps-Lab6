"""Offline tests: mock Ollama; do not need GPU/model during test."""
import unittest
from unittest.mock import Mock, patch

import app.main as a

class TestLocalAssistant(unittest.TestCase):
    def test_default_model_prefers_existing(self):
        self.assertEqual(a.default_model(["deepseek-r1:8b", "something:latest"]), "deepseek-r1:8b")
    def test_clean_code_thinking_and_fence(self):
        code = a.clean_code("<think>planning</think>\n```python\ndef is_prime(n):\n    return n > 1\n```")
        self.assertTrue(code.startswith("def is_prime"))
        self.assertNotIn("planning", code)

    def test_clean_code_extracts_one_fenced_block_from_prose(self):
        self.assertEqual(a.clean_code("Here is the code:\n```py\nx = 1\n```\nDone."), "x = 1")

    def test_clean_code_preserves_think_tags_in_python_strings(self):
        code = 'example = "<think>text</think>"'
        self.assertEqual(a.clean_code(code), code)

    def test_clean_code_ignores_unfinished_reasoning(self):
        self.assertEqual(a.clean_code("<think>still reasoning"), "")

    @patch("app.main.requests.post")
    def test_generate_python_handles_null_message(self, post):
        post.return_value.json.return_value = {"message": None}
        code, status = a.generate_python("write function", "deepseek-r1:8b")
        self.assertEqual(code, "")
        self.assertIn("expected text in message.content", status)

    @patch("app.main.requests.post")
    def test_generate_python_reports_output_limit(self, post):
        post.return_value.json.return_value = {
            "message": {"content": "def example("},
            "done_reason": "length",
        }
        code, status = a.generate_python("write function", "deepseek-r1:8b")
        self.assertEqual(code, "def example(")
        self.assertIn("may be incomplete", status)

    @patch("app.main.requests.post")
    def test_generate_python_uses_chat_api(self, post):
        response = Mock()
        response.json.return_value = {"message": {"content": "```python\ndef hi():\n    return 'hi'\n```"}, "total_duration": 1000000000, "eval_count": 12}
        post.return_value = response
        code, status = a.generate_python("write function", "deepseek-r1:8b")
        self.assertIn("def hi", code)
        self.assertIn("deepseek-r1:8b", status)
        self.assertIn("/api/chat", post.call_args.args[0])
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "deepseek-r1:8b")
        self.assertEqual(payload["messages"][0], {"role": "system", "content": a.SYSTEM_PROMPT})
        self.assertEqual(payload["messages"][1], {"role": "user", "content": "write function"})
        self.assertFalse(payload["stream"])

if __name__ == "__main__":
    unittest.main()
