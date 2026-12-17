import os
import tempfile
import unittest
from pathlib import Path

from relaydiff.cli import _parse_tokens, _resolve_key, _validate_url


class CliHelperTests(unittest.TestCase):
    def test_parse_tokens(self):
        self.assertEqual(_parse_tokens("32000"), [32000])
        self.assertEqual(_parse_tokens("32k, 100K"), [32000, 100000])
        self.assertEqual(_parse_tokens(""), [])
        with self.assertRaises(SystemExit):
            _parse_tokens("10")
        with self.assertRaises(SystemExit):
            _parse_tokens("abc")

    def test_validate_url(self):
        self.assertEqual(_validate_url("https://api.example.com/v1", "x"), "https://api.example.com/v1")
        with self.assertRaises(SystemExit):
            _validate_url("ftp://example.com", "x")
        with self.assertRaises(SystemExit):
            _validate_url("not-a-url", "x")

    def test_http_requires_explicit_opt_in(self):
        with self.assertRaises(SystemExit) as ctx:
            _validate_url("http://api.example.com/v1", "x")
        self.assertIn("--allow-insecure-http", str(ctx.exception))
        self.assertEqual(
            _validate_url("http://127.0.0.1:8000/v1", "x", allow_insecure=True),
            "http://127.0.0.1:8000/v1",
        )

    def test_resolve_key_file_and_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "key.txt"
            path.write_text("sk-from-file\n", encoding="utf-8")
            self.assertEqual(_resolve_key(str(path), "NO_SUCH_ENV", "测试"), "sk-from-file")

        old = os.environ.get("RELAY_DIFF_TEST_KEY")
        try:
            os.environ["RELAY_DIFF_TEST_KEY"] = "sk-from-env"
            self.assertEqual(_resolve_key(None, "RELAY_DIFF_TEST_KEY", "测试"), "sk-from-env")
        finally:
            if old is None:
                os.environ.pop("RELAY_DIFF_TEST_KEY", None)
            else:
                os.environ["RELAY_DIFF_TEST_KEY"] = old

        with self.assertRaises(SystemExit):
            _resolve_key(None, "RELAY_DIFF_MISSING_KEY_XYZ", "测试")


if __name__ == "__main__":
    unittest.main()
