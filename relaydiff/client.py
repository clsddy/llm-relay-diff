"""Minimal OpenAI-compatible HTTP client using only the Python standard library."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from . import __version__


RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class APIError(Exception):
    def __init__(self, status_code: int, message: str, retryable: bool = False):
        prefix = f"HTTP {status_code}: " if status_code else ""
        super().__init__(prefix + message)
        self.status_code = status_code
        self.message = message
        self.retryable = retryable


@dataclass
class APIResponse:
    body: dict[str, Any]
    latency_ms: float
    status: int = 200


@dataclass
class StreamResponse:
    text: str
    reasoning: str
    finish_reason: str | None
    usage: dict[str, Any] | None
    chunks: int
    latency_ms: float


def normalize_endpoint(base_url: str) -> str:
    """Turn a base URL into a chat-completions endpoint.

    Accepts:
      https://api.deepseek.com
      https://api.deepseek.com/v1
      https://relay.example.com/v1/chat/completions
    """
    url = (base_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("base_url 不能为空")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def _read_error_body(err: urllib.error.HTTPError) -> str:
    try:
        raw = err.read()
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    except Exception:  # noqa: BLE001
        text = ""
    text = " ".join(text.split())
    return text[:600] or str(err.reason)


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect so Authorization can never be forwarded to another host.

    urllib's default handler copies request headers (including Authorization) to the
    redirect target and turns POST into GET on 301/302/303. A relay is untrusted input
    here, so a redirect is treated as a hard error instead of being followed.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise APIError(
            int(code or 0),
            f"中转返回重定向，已拒绝以避免泄露 Authorization (Location: {str(newurl)[:200]})",
            retryable=False,
        )


_OPENER = urllib.request.build_opener(_RejectRedirects())


def _open(req: urllib.request.Request, timeout: float | None):
    return _OPENER.open(req, timeout=timeout)


class ChatClient:
    """Synchronous chat-completions client with SSE streaming support."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 180.0,
        retries: int = 1,
        retry_backoff: float = 1.5,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.endpoint = normalize_endpoint(base_url)
        self._api_key = api_key
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.retry_backoff = retry_backoff

    def _headers(self, accept: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": accept,
            "User-Agent": f"llm-relay-diff/{__version__}",
        }

    def _request(self, payload: dict[str, Any], timeout: float | None, accept: str):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint, data=body, headers=self._headers(accept), method="POST"
        )
        return _open(req, timeout or self.timeout)

    def _with_retries(self, fn):
        last_err: APIError | None = None
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except APIError as err:
                last_err = err
                if attempt < self.retries and err.retryable:
                    time.sleep(self.retry_backoff * (attempt + 1))
                    continue
                raise
        raise last_err or APIError(0, "unknown request error")

    def chat(self, payload: dict[str, Any], timeout: float | None = None) -> APIResponse:
        def once() -> APIResponse:
            t0 = time.perf_counter()
            try:
                with self._request(payload, timeout, "application/json") as resp:
                    raw = resp.read()
                    status = getattr(resp, "status", 200)
            except urllib.error.HTTPError as err:
                code = err.code
                raise APIError(
                    code,
                    _read_error_body(err),
                    retryable=code in RETRYABLE_STATUS,
                ) from err
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as err:
                raise APIError(0, str(err), retryable=True) from err
            latency_ms = (time.perf_counter() - t0) * 1000.0
            try:
                data = json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError as err:
                preview = raw[:200].decode("utf-8", "replace")
                raise APIError(status, f"响应不是合法 JSON: {preview!r}") from err
            if not isinstance(data, dict):
                raise APIError(status, "响应 JSON 不是对象")
            if data.get("error"):
                raise APIError(status, f"响应包含 error: {str(data['error'])[:300]}")
            return APIResponse(body=data, latency_ms=latency_ms, status=status)

        return self._with_retries(once)

    def chat_stream(
        self, payload: dict[str, Any], timeout: float | None = None
    ) -> StreamResponse:
        body_payload = dict(payload)
        body_payload["stream"] = True

        def once() -> StreamResponse:
            t0 = time.perf_counter()
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            finish_reason: str | None = None
            usage: dict[str, Any] | None = None
            chunks = 0
            try:
                with self._request(body_payload, timeout, "text/event-stream") as resp:
                    status = getattr(resp, "status", 200)
                    headers = getattr(resp, "headers", None)
                    content_type = ""
                    if headers is not None:
                        content_type = str(headers.get("Content-Type") or "")
                    if content_type and "text/event-stream" not in content_type.lower():
                        raw = resp.read()
                        preview = " ".join(raw.decode("utf-8", "replace").split())[:300]
                        parsed_error = None
                        try:
                            parsed = json.loads(raw.decode("utf-8", "replace"))
                            if isinstance(parsed, dict) and parsed.get("error"):
                                parsed_error = str(parsed["error"])[:300]
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            parsed_error = None
                        if parsed_error:
                            raise APIError(status, f"流式请求返回 error: {parsed_error}")
                        raise APIError(
                            status,
                            "流式请求返回了非 SSE 响应 "
                            f"(Content-Type: {content_type}): {preview!r}",
                        )
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", "replace").strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        chunks += 1
                        if isinstance(chunk.get("usage"), dict):
                            usage = chunk["usage"]
                        if chunk.get("error"):
                            raise APIError(
                                200, f"流式响应包含 error: {str(chunk['error'])[:300]}"
                            )
                        for choice in chunk.get("choices") or []:
                            if not isinstance(choice, dict):
                                continue
                            if choice.get("finish_reason") is not None:
                                finish_reason = choice.get("finish_reason")
                            delta = choice.get("delta")
                            if not isinstance(delta, dict):
                                continue
                            content = delta.get("content")
                            if isinstance(content, str):
                                text_parts.append(content)
                            reasoning = delta.get("reasoning_content")
                            if isinstance(reasoning, str):
                                reasoning_parts.append(reasoning)
            except urllib.error.HTTPError as err:
                code = err.code
                raise APIError(
                    code,
                    _read_error_body(err),
                    retryable=code in RETRYABLE_STATUS,
                ) from err
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as err:
                raise APIError(0, str(err), retryable=True) from err
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return StreamResponse(
                text="".join(text_parts),
                reasoning="".join(reasoning_parts),
                finish_reason=finish_reason,
                usage=usage,
                chunks=chunks,
                latency_ms=latency_ms,
            )

        return self._with_retries(once)
