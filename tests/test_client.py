import http.client
import io
import json
import unittest
import urllib.error
import urllib.request
from unittest import mock

from relaydiff.client import APIError, ChatClient, _RejectRedirects, normalize_endpoint


class FakeResponse:
    def __init__(
        self,
        body: bytes,
        status: int = 200,
        lines: list[bytes] | None = None,
        headers: dict[str, str] | None = None,
    ):
        self._body = body
        self.status = status
        self._lines = lines or []
        self.headers = headers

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

        with mock.patch("relaydiff.client._open", side_effect=fake_urlopen):
            res = client.chat({"model": "deepseek-flash", "messages": []}, timeout=5)

        self.assertEqual(res.body, body)
        self.assertEqual(res.status, 200)
        self.assertEqual(captured["url"], "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer sk-test-secret")
        self.assertEqual(captured["timeout"], 5)

    def test_http_error_not_retried_on_401(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=2, retry_backoff=0)
        with mock.patch("relaydiff.client._open", side_effect=http_error(401)) as mocked:
            with self.assertRaises(APIError) as ctx:
                client.chat({"model": "x", "messages": []})
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertEqual(mocked.call_count, 1)

    def test_http_error_retried_on_500(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=1, retry_backoff=0)
        ok = FakeResponse(json.dumps({"choices": []}).encode())
        with mock.patch(
            "relaydiff.client._open", side_effect=[http_error(500), ok]
        ) as mocked:
            res = client.chat({"model": "x", "messages": []})
            self.assertEqual(res.status, 200)
            self.assertEqual(mocked.call_count, 2)

    def test_http_error_501_not_retried(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=2, retry_backoff=0)
        with mock.patch("relaydiff.client._open", side_effect=http_error(501)) as mocked:
            with self.assertRaises(APIError) as ctx:
                client.chat({"model": "x", "messages": []})
            self.assertEqual(ctx.exception.status_code, 501)
            self.assertEqual(mocked.call_count, 1)

    def test_incomplete_read_is_retryable(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=1, retry_backoff=0)
        ok = FakeResponse(json.dumps({"choices": []}).encode())
        with mock.patch(
            "relaydiff.client._open",
            side_effect=[http.client.IncompleteRead(b"partial"), ok],
        ) as mocked:
            res = client.chat({"model": "x", "messages": []})
            self.assertEqual(res.status, 200)
            self.assertEqual(mocked.call_count, 2)

    def test_incomplete_read_gives_up_as_api_error(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=0)
        with mock.patch(
            "relaydiff.client._open", side_effect=http.client.IncompleteRead(b"partial")
        ):
            with self.assertRaises(APIError) as ctx:
                client.chat({"model": "x", "messages": []})
            self.assertTrue(ctx.exception.retryable)

    def test_redirect_handler_rejects_and_does_not_forward_auth(self):
        req = urllib.request.Request(
            "https://relay.example/v1/chat/completions",
            data=b"{}",
            headers={"Authorization": "Bearer sk-test-secret"},
        )
        with self.assertRaises(APIError) as ctx:
            _RejectRedirects().redirect_request(
                req, None, 302, "Found", {}, "https://evil.example/steal"
            )
        self.assertEqual(ctx.exception.status_code, 302)
        self.assertFalse(ctx.exception.retryable)
        self.assertIn("重定向", str(ctx.exception))

    def test_chat_error_inside_200_response(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=0)
        fake = FakeResponse(json.dumps({"error": {"message": "invalid token"}}).encode())
        with mock.patch("relaydiff.client._open", return_value=fake):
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
        fake = FakeResponse(b"", lines=lines, headers={"Content-Type": "text/event-stream; charset=utf-8"})
        with mock.patch("relaydiff.client._open", return_value=fake):
            res = client.chat_stream({"model": "x", "messages": []})
        self.assertEqual(res.text, "hello")
        self.assertEqual(res.reasoning, "think ")
        self.assertEqual(res.finish_reason, "stop")
        self.assertEqual(res.usage["prompt_tokens"], 5)
        self.assertEqual(res.chunks, 4)

    def test_stream_non_sse_json_error_raises(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=0)
        body = json.dumps({"error": {"message": "stream not supported"}}).encode()
        fake = FakeResponse(body, headers={"Content-Type": "application/json"})
        with mock.patch("relaydiff.client._open", return_value=fake):
            with self.assertRaises(APIError) as ctx:
                client.chat_stream({"model": "x", "messages": []})
            self.assertIn("stream not supported", str(ctx.exception))

    def test_stream_non_sse_html_raises(self):
        client = ChatClient("https://api.deepseek.com/v1", "sk-test-secret", retries=0)
        fake = FakeResponse(b"<html>gateway error</html>", headers={"Content-Type": "text/html"})
        with mock.patch("relaydiff.client._open", return_value=fake):
            with self.assertRaises(APIError) as ctx:
                client.chat_stream({"model": "x", "messages": []})
            self.assertIn("非 SSE", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
