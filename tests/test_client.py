import io
import json
import unittest
import urllib.error
from unittest import mock

from relaydiff.client import APIError, ChatClient, normalize_endpoint


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200, lines: list[bytes] | None = None):
        self._body = body
        self.status = status
        self._lines = lines or []

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        yield from self._lines


def http_error(code: int, body: bytes = b'{"error":"bad"}') -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://example.com/v1/chat/completions",
        code=code,
        msg="err",
        hdrs=None,
        fp=io.BytesIO(body),
    )


class ClientTests(unittest.TestCase):
    def test_normalize_endpoint(self):
        self.assertEqual(
            normalize_endpoint("https://api.deepseek.com"),
            "https://api.deepseek.com/v1/chat/completions",
        )
        self.assertEqual(
            normalize_endpoint("https://api.deepseek.com/v1/"),
            "https://api.deepseek.com/v1/chat/completions",
        )
        self.assertEqual(
            normalize_endpoint("https://relay.example.com/v1/chat/completions"),
            "https://relay.example.com/v1/chat/completions",
        )
        with self.assertRaises(ValueError):
            normalize_endpoint("   ")

    def test_chat_success_and_request_shape(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=0)
        body = {"choices": [{"message": {"content": "pong"}}], "usage": {"prompt_tokens": 1}}
        fake = FakeResponse(json.dumps(body).encode())
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["data"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return fake

        with mock.patch("relaydiff.client.urllib.request.urlopen", side_effect=fake_urlopen):
            res = client.chat({"model": "deepseek-flash", "messages": []}, timeout=5)

        self.assertEqual(res.body, body)
        self.assertEqual(res.status, 200)
        self.assertEqual(captured["url"], "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer sk-test-secret")
        self.assertEqual(captured["timeout"], 5)

    def test_http_error_not_retried_on_401(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=2, retry_backoff=0)
        with mock.patch(
            "relaydiff.client.urllib.request.urlopen", side_effect=http_error(401)
        ) as mocked:
            with self.assertRaises(APIError) as ctx:
                client.chat({"model": "x", "messages": []})
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertEqual(mocked.call_count, 1)

    def test_http_error_retried_on_500(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=1, retry_backoff=0)
        ok = FakeResponse(json.dumps({"choices": []}).encode())
        with mock.patch(
            "relaydiff.client.urllib.request.urlopen", side_effect=[http_error(500), ok]
        ) as mocked:
            res = client.chat({"model": "x", "messages": []})
            self.assertEqual(res.status, 200)
            self.assertEqual(mocked.call_count, 2)

    def test_chat_error_inside_200_response(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=0)
        fake = FakeResponse(json.dumps({"error": {"message": "invalid token"}}).encode())
        with mock.patch("relaydiff.client.urllib.request.urlopen", return_value=fake):
            with self.assertRaises(APIError) as ctx:
                client.chat({"model": "x", "messages": []})
            self.assertEqual(ctx.exception.status_code, 200)
            self.assertIn("invalid token", str(ctx.exception))

    def test_chat_stream_parses_sse(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=0)
        lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"hel"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n',
            b'data: [DONE]\n',
        ]
        fake = FakeResponse(b"", lines=lines)
        with mock.patch("relaydiff.client.urllib.request.urlopen", return_value=fake):
            res = client.chat_stream({"model": "x", "messages": []})
        self.assertEqual(res.text, "hello")
        self.assertEqual(res.reasoning, "think ")
        self.assertEqual(res.finish_reason, "stop")
        self.assertEqual(res.usage["prompt_tokens"], 5)
        self.assertEqual(res.chunks, 4)


if __name__ == "__main__":
    unittest.main()
