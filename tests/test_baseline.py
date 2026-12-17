import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from relaydiff.baseline import (
    BASELINE_KIND,
    BASELINE_SCHEMA_VERSION,
    DisabledClient,
    RecordingClient,
    ReplayClient,
    build_baseline_file,
    load_baseline_file,
    request_fingerprint,
    validate_baseline,
)
from relaydiff.cli import main
from relaydiff.client import APIError, APIResponse, StreamResponse


def usage(prompt=10, completion=2):
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def make_resp(content="", *, prompt=10, completion=2, finish="stop", tool_calls=None, model="deepseek-flash"):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": usage(prompt, completion),
    }


class InnerClient:
    base_url = "https://official.example/v1"

    def __init__(self, chat_fn=None, stream_fn=None):
        self.chat_fn = chat_fn
        self.stream_fn = stream_fn

    def chat(self, payload, timeout=None):
        return self.chat_fn(payload)

    def chat_stream(self, payload, timeout=None):
        return self.stream_fn(payload)


class BaselineClientTests(unittest.TestCase):
    def test_record_and_replay_chat(self):
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        body = make_resp("pong", prompt=12)
        inner = InnerClient(chat_fn=lambda p: APIResponse(body=body, latency_ms=5.0, status=200))
        rec = RecordingClient(inner)
        rec.start_probe("basic_parity")
        res = rec.chat(payload)
        self.assertEqual(res.body, body)
        traces = rec.export()
        self.assertEqual(len(traces["basic_parity"]), 1)
        self.assertEqual(traces["basic_parity"][0]["request_fingerprint"], request_fingerprint(payload))
        self.assertNotIn("model\": \"m\", \"messages", json.dumps(traces))

        replay = ReplayClient(traces)
        replay.start_probe("basic_parity")
        replayed = replay.chat(payload)
        self.assertEqual(replayed.body, body)
        self.assertEqual(replayed.status, 200)

    def test_record_and_replay_error(self):
        payload = {"model": "m", "messages": []}

        def fail(p):
            raise APIError(400, "json_schema not supported", retryable=False)

        rec = RecordingClient(InnerClient(chat_fn=fail))
        rec.start_probe("structured_output")
        with self.assertRaises(APIError):
            rec.chat(payload)
        traces = rec.export()
        replay = ReplayClient(traces)
        replay.start_probe("structured_output")
        with self.assertRaises(APIError) as ctx:
            replay.chat(payload)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("json_schema", str(ctx.exception))

    def test_record_and_replay_stream(self):
        payload = {"model": "m", "messages": [], "stream_options": {"include_usage": True}}
        stream = StreamResponse("hello", "think", "stop", usage(20, 5), 4, 7.0)
        rec = RecordingClient(InnerClient(stream_fn=lambda p: stream))
        rec.start_probe("stream_consistency")
        rec.chat_stream(payload)
        traces = rec.export()

        replay = ReplayClient(traces)
        replay.start_probe("stream_consistency")
        res = replay.chat_stream(payload)
        self.assertEqual(res.text, "hello")
        self.assertEqual(res.reasoning, "think")
        self.assertEqual(res.finish_reason, "stop")
        self.assertEqual(res.usage, usage(20, 5))
        self.assertEqual(res.chunks, 4)

    def test_replay_detects_payload_change(self):
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        rec = RecordingClient(
            InnerClient(chat_fn=lambda p: APIResponse(body=make_resp("pong"), latency_ms=1.0))
        )
        rec.start_probe("basic_parity")
        rec.chat(payload)
        replay = ReplayClient(rec.export())
        replay.start_probe("basic_parity")
        with self.assertRaises(APIError) as ctx:
            replay.chat({**payload, "temperature": 1})
        self.assertIn("指纹", str(ctx.exception))

    def test_replay_missing_probe_or_exhausted(self):
        replay = ReplayClient({"basic_parity": []})
        with self.assertRaises(APIError):
            replay.start_probe("basic_parity")
        with self.assertRaises(APIError):
            replay.start_probe("token_scaling")

        rec = RecordingClient(
            InnerClient(chat_fn=lambda p: APIResponse(body=make_resp("pong"), latency_ms=1.0))
        )
        rec.start_probe("basic_parity")
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        rec.chat(payload)
        replay2 = ReplayClient(rec.export())
        replay2.start_probe("basic_parity")
        replay2.chat(payload)
        with self.assertRaises(APIError) as ctx:
            replay2.chat(payload)
        self.assertIn("用完", str(ctx.exception))

    def test_disabled_client_never_returns(self):
        client = DisabledClient()
        client.start_probe("x")
        with self.assertRaises(APIError):
            client.chat({})
        with self.assertRaises(APIError):
            client.chat_stream({})

    def test_baseline_file_roundtrip_and_validation(self):
        traces = {
            "basic_parity": [
                {"kind": "chat", "request_fingerprint": "abc", "body": make_resp("pong")}
            ]
        }
        doc = build_baseline_file(
            traces=traces,
            official_meta={"base_url": "https://api.deepseek.com/v1", "model": "deepseek-flash"},
            suite="quick",
            trials=2,
            long_context_tokens=[2000],
            timeout=600.0,
            retries=1,
            generated_at="2026-12-17T00:00:00+00:00",
            tool_version="0.1.0",
        )
        self.assertEqual(doc["kind"], BASELINE_KIND)
        self.assertEqual(doc["schema_version"], BASELINE_SCHEMA_VERSION)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            loaded = load_baseline_file(str(path))
        self.assertEqual(loaded["traces"], traces)
        self.assertEqual(loaded["long_context_tokens"], [2000])

        with self.assertRaises(ValueError):
            validate_baseline({**doc, "kind": "other"})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "schema_version": 999})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "traces": {}})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "suite": "nope"})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "trials": 0})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "long_context_tokens": [10]})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "official": {}})
        with self.assertRaises(ValueError):
            validate_baseline(
                {
                    **doc,
                    "official": {**doc["official"], "key_masked": "sk-…f6"},
                }
            )
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "timeout": "abc"})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "timeout": 0})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "retries": -1})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "probes": ["other"]})
        with self.assertRaises(ValueError):
            validate_baseline({**doc, "probes": list(traces), "traces": {"basic_parity": []}})
        with self.assertRaises(ValueError):
            validate_baseline(
                {
                    **doc,
                    "traces": {"basic_parity": [{"kind": "chat", "request_fingerprint": "abc"}]},
                }
            )
        with self.assertRaises(ValueError):
            validate_baseline(
                {
                    **doc,
                    "traces": {
                        "basic_parity": [
                            {"kind": "stream_error", "request_fingerprint": "abc", "status_code": "400"}
                        ]
                    },
                }
            )


class FakeServer:
    def __init__(self, base_url, handler):
        self.base_url = base_url
        self.handler = handler

    def chat(self, payload, timeout=None):
        result = self.handler(payload)
        if isinstance(result, Exception):
            raise result
        return APIResponse(body=result, latency_ms=10.0)


def quick_suite_handler(payload):
    model = payload.get("model", "deepseek-flash")
    messages = payload["messages"]
    prompt = messages[-1]["content"]
    tools = payload.get("tools")
    if tools:
        names = sorted(t["function"]["name"] for t in tools)
        if "get_time" in names:
            calls = [
                {"id": "call_w", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Beijing"})}},
                {"id": "call_t", "type": "function", "function": {"name": "get_time", "arguments": json.dumps({"city": "Beijing"})}},
            ]
            return make_resp("", finish="tool_calls", prompt=372, tool_calls=calls, model=model)
        calls = [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Beijing", "unit": "celsius"})}}
        ]
        return make_resp("", finish="tool_calls", prompt=341, tool_calls=calls, model=model)
    if prompt == "Reply with exactly: pong":
        return make_resp("pong", prompt=36, model=model)
    if prompt.startswith("Reply with exactly: ok"):
        if "Reference text" in prompt:
            return make_resp("ok", prompt=119, model=model)
        return make_resp("ok", prompt=35, model=model)
    if "好的" in prompt:
        return make_resp("好的", prompt=35, model=model)
    raise AssertionError(f"unexpected prompt: {prompt[:80]}")


class RepoBaselineTests(unittest.TestCase):
    def test_committed_baseline_is_valid_and_redacted(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "baselines"
            / "deepseek-flash"
            / "standard-32k.json"
        )
        data = load_baseline_file(str(path))
        self.assertEqual(data["official"]["model"], "deepseek-flash")
        self.assertEqual(data["suite"], "standard")
        self.assertEqual(data["long_context_tokens"], [32000])
        for name in (
            "basic_parity",
            "token_scaling",
            "structured_output",
            "tool_calling",
            "parallel_tool_calls",
            "agent_loop",
            "stream_consistency",
            "long_context",
        ):
            self.assertIn(name, data["traces"])
            self.assertTrue(data["traces"][name])
        text = path.read_text(encoding="utf-8")
        self.assertEqual(set(data["official"]), {"base_url", "model"})
        self.assertNotIn("Authorization", text)
        self.assertNotIn("key_masked", text)
        self.assertNotIn("sk-", text)


class BaselineCliTests(unittest.TestCase):
    def test_baseline_then_compare_offline(self):
        official_key = "sk-test-official-1234567890"
        relay_key = "sk-test-relay-1234567890"
        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = Path(tmp) / "baseline.json"
            report_path = Path(tmp) / "compare.json"
            md_path = Path(tmp) / "compare.md"

            def make_client(url, key, timeout, retries):
                return FakeServer(url, quick_suite_handler)

            env = {"OFFICIAL_API_KEY": official_key, "RELAY_API_KEY": relay_key}
            with mock.patch.dict(os.environ, env, clear=False), mock.patch(
                "relaydiff.cli.ChatClient", side_effect=make_client
            ):
                out = io.StringIO()
                err = io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = main(
                        [
                            "baseline",
                            "--preset",
                            "deepseek",
                            "--suite",
                            "quick",
                            "--trials",
                            "2",
                            "--baseline-out",
                            str(baseline_path),
                        ]
                    )
                self.assertEqual(code, 0, err.getvalue())
                self.assertTrue(baseline_path.exists())
                baseline_text = baseline_path.read_text(encoding="utf-8")
                self.assertNotIn(official_key, baseline_text)
                self.assertNotIn("key_masked", baseline_text)
                self.assertNotIn("sk-", baseline_text)
                baseline_doc = json.loads(baseline_text)
                self.assertEqual(baseline_doc["official"], {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-flash"})
                self.assertEqual(baseline_doc["suite"], "quick")
                self.assertEqual(baseline_doc["trials"], 2)
                self.assertEqual(set(baseline_doc["probes"]), {"basic_parity", "token_scaling", "tool_calling", "parallel_tool_calls"})
                self.assertNotIn("messages", json.dumps(baseline_doc["traces"]))

                out2 = io.StringIO()
                err2 = io.StringIO()
                with redirect_stdout(out2), redirect_stderr(err2):
                    code2 = main(
                        [
                            "compare",
                            "--baseline",
                            str(baseline_path),
                            "--relay-url",
                            "https://relay.example/v1",
                            "--relay-model",
                            "deepseek-v4.1-flash-1214",
                            "--json",
                            str(report_path),
                            "-o",
                            str(md_path),
                        ]
                    )
                self.assertEqual(code2, 0, err2.getvalue())
                report_text = report_path.read_text(encoding="utf-8")
                self.assertNotIn(relay_key, report_text)
                self.assertNotIn(official_key, report_text)
                report = json.loads(report_text)
                self.assertEqual(report["verdict"], "consistent")
                self.assertEqual(report["parity_score"], 100.0)
                self.assertEqual(report["official"]["model"], "deepseek-flash")
                self.assertEqual(report["official"]["baseline_generated_at"], baseline_doc["generated_at"])
                self.assertTrue(md_path.exists())
                self.assertIn("与官方行为一致", md_path.read_text(encoding="utf-8"))

    def test_baseline_failure_does_not_write_file(self):
        def broken_handler(payload):
            if payload.get("model") == "deepseek-flash" and payload["messages"][-1]["content"] == "Reply with exactly: pong":
                return make_resp("wrong", prompt=36, model="deepseek-flash")
            return quick_suite_handler(payload)

        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = Path(tmp) / "baseline.json"
            with mock.patch.dict(os.environ, {"OFFICIAL_API_KEY": "sk-test-official-1234567890"}, clear=False), mock.patch(
                "relaydiff.cli.ChatClient",
                side_effect=lambda url, key, timeout, retries: FakeServer(url, broken_handler),
            ):
                out = io.StringIO()
                err = io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = main(
                        [
                            "baseline",
                            "--preset",
                            "deepseek",
                            "--suite",
                            "quick",
                            "--trials",
                            "1",
                            "--baseline-out",
                            str(baseline_path),
                        ]
                    )
            self.assertEqual(code, 1)
            self.assertFalse(baseline_path.exists())
            self.assertIn("未写入基线文件", err.getvalue())

    def test_compare_rejects_bad_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{\"kind\": \"nope\"}", encoding="utf-8")
            with mock.patch.dict(os.environ, {"RELAY_API_KEY": "sk-test-relay-1234567890"}, clear=False):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main(
                            [
                                "compare",
                                "--baseline",
                                str(path),
                                "--relay-url",
                                "https://relay.example/v1",
                                "--relay-model",
                                "m",
                            ]
                        )


class FallbackRoundTripTests(unittest.TestCase):
    def test_chat_400_fallback_roundtrip(self):
        first = {
            "model": "m",
            "messages": [{"role": "user", "content": "json"}],
            "response_format": {"type": "json_schema"},
        }
        fallback = {
            "model": "m",
            "messages": [{"role": "user", "content": "json"}],
            "response_format": {"type": "json_object"},
        }

        def chat(payload):
            if payload == first:
                raise APIError(400, "json_schema not supported", retryable=False)
            self.assertEqual(payload, fallback)
            return APIResponse(body=make_resp('{"ok": true}'), latency_ms=3.0)

        def invoke(client):
            try:
                return client.chat(first)
            except APIError as err:
                if err.status_code == 400:
                    return client.chat(fallback)
                raise

        rec = RecordingClient(InnerClient(chat_fn=chat))
        rec.start_probe("structured_output")
        res = invoke(rec)
        traces = rec.export()
        self.assertEqual(
            [entry["kind"] for entry in traces["structured_output"]],
            ["chat_error", "chat"],
        )
        self.assertEqual(
            [entry["status_code"] for entry in traces["structured_output"] if entry["kind"] == "chat_error"],
            [400],
        )

        replay = ReplayClient(traces)
        replay.start_probe("structured_output")
        replayed = invoke(replay)
        self.assertEqual(replayed.body, res.body)

    def test_stream_400_fallback_roundtrip(self):
        first = {
            "model": "m",
            "messages": [],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        fallback = {"model": "m", "messages": [], "stream": True}
        stream = StreamResponse("hello", "", "stop", usage(12, 3), 3, 5.0)

        def chat_stream(payload):
            if payload == first:
                raise APIError(400, "stream_options not supported", retryable=False)
            self.assertEqual(payload, fallback)
            return stream

        def invoke(client):
            try:
                return client.chat_stream(first)
            except APIError as err:
                if err.status_code == 400:
                    return client.chat_stream(fallback)
                raise

        rec = RecordingClient(InnerClient(stream_fn=chat_stream))
        rec.start_probe("stream_consistency")
        res = invoke(rec)
        traces = rec.export()
        self.assertEqual(
            [entry["kind"] for entry in traces["stream_consistency"]],
            ["stream_error", "stream"],
        )

        replay = ReplayClient(traces)
        replay.start_probe("stream_consistency")
        replayed = invoke(replay)
        self.assertEqual(replayed.text, res.text)
        self.assertEqual(replayed.finish_reason, "stop")
        self.assertEqual(replayed.usage, usage(12, 3))
        self.assertEqual(replayed.chunks, 3)

    def test_replay_error_is_not_swallowed_by_later_fallback(self):
        first = {"model": "m", "messages": [{"role": "user", "content": "json"}], "response_format": {"type": "json_schema"}}
        fallback = {"model": "m", "messages": [{"role": "user", "content": "json"}], "response_format": {"type": "json_object"}}
        traces = {
            "structured_output": [
                {
                    "kind": "chat_error",
                    "request_fingerprint": request_fingerprint(first),
                    "status_code": 400,
                    "message": "unsupported",
                    "retryable": False,
                },
                {
                    "kind": "chat",
                    "request_fingerprint": request_fingerprint(fallback),
                    "status": 200,
                    "latency_ms": 1.0,
                    "body": make_resp('{"ok": true}'),
                },
            ]
        }
        replay = ReplayClient(traces)
        replay.start_probe("structured_output")
        with self.assertRaises(APIError) as ctx:
            replay.chat(first)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(replay.chat(fallback).body["choices"][0]["message"]["content"], '{"ok": true}')


class RunnerInitializationTests(unittest.TestCase):
    def test_broken_baseline_marks_probe_error_and_skips_relay(self):
        from relaydiff.probes import ProbeContext
        from relaydiff.runner import run_suite

        relay_calls = 0

        class RelayStub:
            base_url = "https://relay.example/v1"

            def chat(self, payload, timeout=None):
                nonlocal relay_calls
                relay_calls += 1
                raise AssertionError("relay should not be called when baseline init fails")

            def chat_stream(self, payload, timeout=None):
                nonlocal relay_calls
                relay_calls += 1
                raise AssertionError("relay should not be called when baseline init fails")

        ctx = ProbeContext(
            official=ReplayClient({"basic_parity": []}),
            relay=RelayStub(),
            official_model="deepseek-flash",
            relay_model="deepseek-v4.1-flash-1214",
            trials=1,
            long_context_tokens=[],
            timeout=30.0,
        )
        report = run_suite(ctx, suite="quick")
        self.assertTrue(report.results)
        for result in report.results:
            self.assertEqual(result.verdict, "baseline_error")
            self.assertEqual(result.official.status, "error")
            self.assertEqual(result.relay.status, "skipped")
            self.assertEqual(result.weight, 15.0 if result.name in (
                "basic_parity",
                "token_scaling",
                "structured_output",
            ) else 10.0 if result.name == "tool_calling" else 20.0)
        self.assertEqual(relay_calls, 0)


if __name__ == "__main__":
    unittest.main()
