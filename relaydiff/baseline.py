"""Record official API responses into a portable baseline file and replay them later.

A baseline lets a relay be compared against a fixed official snapshot without
calling the official API again. Only response data and request fingerprints are
stored; request bodies (which may contain a 32k-token haystack) are not.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .client import APIError, APIResponse, StreamResponse

BASELINE_SCHEMA_VERSION = 1
BASELINE_KIND = "llm-relay-diff-baseline"


def request_fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))


class RecordingClient:
    """Wrap a ChatClient and record every response/error per probe."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.base_url = getattr(inner, "base_url", "")
        self._probe: str | None = None
        self.traces: dict[str, list[dict[str, Any]]] = {}

    def start_probe(self, name: str) -> None:
        self._probe = name
        self.traces.setdefault(name, [])

    def _append(self, entry: dict[str, Any]) -> None:
        if self._probe is None:
            raise RuntimeError("RecordingClient.start_probe() must be called first")
        self.traces[self._probe].append(entry)

    def chat(self, payload: dict[str, Any], timeout: float | None = None) -> APIResponse:
        fingerprint = request_fingerprint(payload)
        try:
            res: APIResponse = self.inner.chat(payload, timeout=timeout)
        except APIError as err:
            self._append(
                {
                    "kind": "chat_error",
                    "request_fingerprint": fingerprint,
                    "status_code": err.status_code,
                    "message": err.message,
                    "retryable": err.retryable,
                }
            )
            raise
        self._append(
            {
                "kind": "chat",
                "request_fingerprint": fingerprint,
                "status": res.status,
                "latency_ms": round(res.latency_ms, 3),
                "body": _json_copy(res.body),
            }
        )
        return res

    def chat_stream(self, payload: dict[str, Any], timeout: float | None = None) -> StreamResponse:
        fingerprint = request_fingerprint(payload)
        try:
            res: StreamResponse = self.inner.chat_stream(payload, timeout=timeout)
        except APIError as err:
            self._append(
                {
                    "kind": "stream_error",
                    "request_fingerprint": fingerprint,
                    "status_code": err.status_code,
                    "message": err.message,
                    "retryable": err.retryable,
                }
            )
            raise
        self._append(
            {
                "kind": "stream",
                "request_fingerprint": fingerprint,
                "text": res.text,
                "reasoning": res.reasoning,
                "finish_reason": res.finish_reason,
                "usage": _json_copy(res.usage),
                "chunks": res.chunks,
                "latency_ms": round(res.latency_ms, 3),
            }
        )
        return res

    def export(self) -> dict[str, list[dict[str, Any]]]:
        return _json_copy(self.traces)


class ReplayClient:
    """Replay recorded official responses so existing probes can build comparisons."""

    def __init__(self, traces: dict[str, list[dict[str, Any]]]) -> None:
        self.traces = traces
        self.base_url = ""
        self._probe: str | None = None
        self._index = 0

    def start_probe(self, name: str) -> None:
        entries = self.traces.get(name)
        if not isinstance(entries, list) or not entries:
            raise APIError(0, f"基线文件缺少探针 {name} 的响应记录", retryable=False)
        self._probe = name
        self._index = 0

    def _next(self, payload: dict[str, Any], expected_kinds: tuple[str, ...]) -> dict[str, Any]:
        if self._probe is None:
            raise APIError(0, "ReplayClient.start_probe() 未调用", retryable=False)
        entries = self.traces.get(self._probe) or []
        if self._index >= len(entries):
            raise APIError(
                0,
                f"基线中 {self._probe} 的响应记录已用完（探针与基线不兼容，请重新生成基线）",
                retryable=False,
            )
        entry = entries[self._index]
        self._index += 1
        if not isinstance(entry, dict):
            raise APIError(0, f"基线 {self._probe} 的记录格式非法", retryable=False)
        if entry.get("request_fingerprint") != request_fingerprint(payload):
            raise APIError(
                0,
                f"基线 {self._probe} 的请求指纹不匹配（探针已变化，请重新生成基线）",
                retryable=False,
            )
        kind = entry.get("kind")
        if kind not in expected_kinds:
            raise APIError(
                0,
                f"基线 {self._probe} 的记录类型不匹配: 期望 {expected_kinds}，实际 {kind!r}",
                retryable=False,
            )
        if kind in ("chat_error", "stream_error"):
            raise APIError(
                int(entry.get("status_code") or 0),
                str(entry.get("message") or ""),
                retryable=bool(entry.get("retryable")),
            )
        return entry

    def chat(self, payload: dict[str, Any], timeout: float | None = None) -> APIResponse:
        entry = self._next(payload, ("chat", "chat_error"))
        return APIResponse(
            body=_json_copy(entry.get("body") or {}),
            latency_ms=float(entry.get("latency_ms") or 0.0),
            status=int(entry.get("status") or 200),
        )

    def chat_stream(self, payload: dict[str, Any], timeout: float | None = None) -> StreamResponse:
        entry = self._next(payload, ("stream", "stream_error"))
        usage = entry.get("usage")
        return StreamResponse(
            text=str(entry.get("text") or ""),
            reasoning=str(entry.get("reasoning") or ""),
            finish_reason=entry.get("finish_reason"),
            usage=_json_copy(usage) if isinstance(usage, dict) else None,
            chunks=int(entry.get("chunks") or 0),
            latency_ms=float(entry.get("latency_ms") or 0.0),
        )


class DisabledClient:
    """Placeholder relay client used while recording an official-only baseline."""

    base_url = "(baseline-mode)"

    def start_probe(self, name: str) -> None:
        return None

    def chat(self, payload: dict[str, Any], timeout: float | None = None) -> APIResponse:
        raise APIError(0, "baseline 模式不会调用中转端点", retryable=False)

    def chat_stream(self, payload: dict[str, Any], timeout: float | None = None) -> StreamResponse:
        raise APIError(0, "baseline 模式不会调用中转端点", retryable=False)


def build_baseline_file(
    *,
    traces: dict[str, list[dict[str, Any]]],
    official_meta: dict[str, Any],
    suite: str,
    trials: int,
    long_context_tokens: list[int],
    timeout: float,
    retries: int,
    generated_at: str,
    tool_version: str,
) -> dict[str, Any]:
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "kind": BASELINE_KIND,
        "generated_at": generated_at,
        "tool_version": tool_version,
        "official": dict(official_meta),
        "suite": suite,
        "trials": int(trials),
        "long_context_tokens": [int(t) for t in long_context_tokens],
        "timeout": float(timeout),
        "retries": int(retries),
        "probes": list(traces.keys()),
        "traces": traces,
    }


def load_baseline_file(path: str) -> dict[str, Any]:
    try:
        raw = Path(path).read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"无法读取基线文件: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"基线文件不是合法 JSON: {exc}") from exc
    return validate_baseline(data)


def validate_baseline(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("基线文件顶层必须是 JSON 对象")
    if data.get("kind") != BASELINE_KIND:
        raise ValueError(f"不是 llm-relay-diff 基线文件（kind={data.get('kind')!r}）")
    if data.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(
            f"基线 schema_version={data.get('schema_version')!r} 不受支持"
            f"（当前支持 {BASELINE_SCHEMA_VERSION}）"
        )
    traces = data.get("traces")
    if not isinstance(traces, dict) or not traces:
        raise ValueError("基线文件缺少 traces")
    if data.get("suite") not in ("quick", "standard", "full"):
        raise ValueError(f"基线 suite 非法: {data.get('suite')!r}")
    official = data.get("official")
    if (
        not isinstance(official, dict)
        or not isinstance(official.get("model"), str)
        or not official.get("model")
    ):
        raise ValueError("基线文件缺少 official.model")
    if "key_masked" in official:
        raise ValueError("基线文件不应包含官方 key（请重新生成不含 key_masked 的基线）")
    trials = data.get("trials")
    if not isinstance(trials, int) or isinstance(trials, bool) or not 1 <= trials <= 50:
        raise ValueError(f"基线 trials 非法: {trials!r}")
    tokens = data.get("long_context_tokens")
    if tokens is None:
        data["long_context_tokens"] = []
    elif not isinstance(tokens, list) or not all(
        isinstance(t, int) and not isinstance(t, bool) and t >= 200 for t in tokens
    ):
        raise ValueError("基线 long_context_tokens 非法")
    timeout = data.get("timeout")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or float(timeout) <= 0
    ):
        raise ValueError(f"基线 timeout 非法: {timeout!r}")
    retries = data.get("retries")
    if retries is not None and (
        not isinstance(retries, int) or isinstance(retries, bool) or not 0 <= retries <= 10
    ):
        raise ValueError(f"基线 retries 非法: {retries!r}")
    tool_version = data.get("tool_version")
    if tool_version is not None and not isinstance(tool_version, str):
        raise ValueError("基线 tool_version 非法")

    probes = data.get("probes")
    if probes is not None:
        if (
            not isinstance(probes, list)
            or not all(isinstance(name, str) and name for name in probes)
            or len(probes) != len(set(probes))
        ):
            raise ValueError("基线 probes 非法")
        if list(probes) != list(traces.keys()):
            raise ValueError("基线 probes 与 traces 的探针列表不一致")

    allowed_kinds = {"chat", "chat_error", "stream", "stream_error"}
    for name, entries in traces.items():
        if not isinstance(name, str) or not name:
            raise ValueError("基线 traces 的探针名非法")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"基线 {name} 的响应记录必须是非空列表")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"基线 {name}[{index}] 记录不是对象")
            kind = entry.get("kind")
            if kind not in allowed_kinds:
                raise ValueError(f"基线 {name}[{index}] kind 非法: {kind!r}")
            fingerprint = entry.get("request_fingerprint")
            if not isinstance(fingerprint, str) or not fingerprint:
                raise ValueError(f"基线 {name}[{index}] 缺少 request_fingerprint")
            if kind == "chat" and not isinstance(entry.get("body"), dict):
                raise ValueError(f"基线 {name}[{index}] chat 记录缺少 body")
            if kind in ("chat_error", "stream_error"):
                if not isinstance(entry.get("status_code"), int) or isinstance(
                    entry.get("status_code"), bool
                ):
                    raise ValueError(f"基线 {name}[{index}] 错误记录缺少 status_code")
    return data
