import json
import unittest

from relaydiff.client import APIResponse, StreamResponse
from relaydiff.probes import (
    ProbeContext,
    models_match,
    probe_agent_loop,
    probe_basic,
    probe_long_context,
    probe_parallel_tool_calls,
    probe_stream_consistency,
    probe_structured_output,
    probe_token_scaling,
    probe_tool_calling,
)


def usage(prompt=10, completion=2, **extra):
    data = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    data.update(extra)
    return data


def make_resp(
    content="",
    *,
    prompt=10,
    completion=2,
    finish="stop",
    tool_calls=None,
    model="deepseek-flash",
    reasoning=None,
):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "id": "chatcmpl-test",
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": usage(prompt, completion),
    }


def tc(name, args, call_id="call_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


class FakeClient:
    def __init__(self, handler, base_url="https://fake.example/v1"):
        self.handler = handler
        self.base_url = base_url
        self.calls = []

    def chat(self, payload, timeout=None):
        self.calls.append(payload)
        result = self.handler(payload)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, APIResponse):
            return result
        return APIResponse(body=result, latency_ms=10.0)

    def chat_stream(self, payload, timeout=None):
        payload = {**payload, "stream": True}
        self.calls.append(payload)
        result = self.handler(payload)
        if isinstance(result, Exception):
            raise result
        return result


def prompt_of(payload):
    return payload["messages"][-1]["content"]


class BasicProbeTests(unittest.TestCase):
    def test_match(self):
        handler = lambda p: make_resp("pong", prompt=12)
        off = FakeClient(handler)
        rel = FakeClient(lambda p: make_resp("pong", prompt=12, model="deepseek-v4.1-flash-1214"))
        ctx = ProbeContext(off, rel, "deepseek-flash", "deepseek-v4.1-flash-1214")
        cmp = probe_basic(ctx)
        self.assertEqual(cmp.verdict, "match")
        self.assertEqual(cmp.official.status, "pass")
        self.assertEqual(cmp.relay.status, "pass")

    def test_prompt_token_mismatch(self):
        off = FakeClient(lambda p: make_resp("pong", prompt=12))
        rel = FakeClient(lambda p: make_resp("pong", prompt=15, model="deepseek-v4.1-flash-1214"))
        ctx = ProbeContext(off, rel, "deepseek-flash", "deepseek-v4.1-flash-1214")
        cmp = probe_basic(ctx)
        self.assertEqual(cmp.verdict, "mismatch")
        self.assertTrue(any(c["name"] == "prompt_tokens 一致" and not c["match"] for c in cmp.checks))

    def test_relay_error(self):
        from relaydiff.client import APIError

        off = FakeClient(lambda p: make_resp("pong", prompt=12))
        rel = FakeClient(lambda p: APIError(401, "Invalid token"))
        ctx = ProbeContext(off, rel, "deepseek-flash", "m2")
        cmp = probe_basic(ctx)
        self.assertEqual(cmp.verdict, "relay_error")


class TokenScalingTests(unittest.TestCase):
    def test_hidden_prompt_detected(self):
        def make_handler(offset=0):
            def handler(payload):
                text = prompt_of(payload)
                if "Reference text" in text:
                    return make_resp("ok", prompt=100 + offset)
                if "好的" in text:
                    return make_resp("好的", prompt=15 + offset)
                return make_resp("ok", prompt=10 + offset)
            return handler

        off = FakeClient(make_handler(0))
        rel_ok = FakeClient(make_handler(0))
        ctx = ProbeContext(off, rel_ok, "a", "b")
        self.assertEqual(probe_token_scaling(ctx).verdict, "match")

        off2 = FakeClient(make_handler(0))
        rel_hidden = FakeClient(make_handler(5))
        ctx2 = ProbeContext(off2, rel_hidden, "a", "b")
        cmp = probe_token_scaling(ctx2)
        self.assertEqual(cmp.verdict, "mismatch")
        diff_names = [c["name"] for c in cmp.checks if not c["match"]]
        self.assertIn("短英文 prompt_tokens 一致", diff_names)


class StructuredAndToolTests(unittest.TestCase):
    def test_structured_match(self):
        content = json.dumps({"ok": True, "nonce": "relay-diff"})
        handler = lambda p: make_resp(content, prompt=30)
        ctx = ProbeContext(FakeClient(handler), FakeClient(handler), "a", "b")
        self.assertEqual(probe_structured_output(ctx).verdict, "match")

    def test_structured_fallback_both(self):
        from relaydiff.client import APIError

        def handler(payload):
            if payload.get("response_format", {}).get("type") == "json_schema":
                raise APIError(400, "json_schema not supported")
            return make_resp(json.dumps({"ok": True, "nonce": "relay-diff"}), prompt=30)

        ctx = ProbeContext(FakeClient(handler), FakeClient(handler), "a", "b")
        cmp = probe_structured_output(ctx)
        self.assertEqual(cmp.verdict, "match")
        self.assertEqual(cmp.official.checks["mode"], "json_object_fallback")

    def test_tool_calling_match(self):
        handler = lambda p: make_resp(
            "",
            finish="tool_calls",
            prompt=40,
            tool_calls=[tc("get_weather", {"city": "Beijing", "unit": "celsius"})],
        )
        ctx = ProbeContext(FakeClient(handler), FakeClient(handler), "a", "b")
        self.assertEqual(probe_tool_calling(ctx).verdict, "match")


class ParallelToolTests(unittest.TestCase):
    @staticmethod
    def _handler(calls_for_trial):
        counter = {"n": 0}

        def handler(payload):
            idx = counter["n"]
            counter["n"] += 1
            count = calls_for_trial(idx)
            calls = [tc("get_weather", {"city": "Beijing"}, "call_w")]
            if count >= 2:
                calls.append(tc("get_time", {"city": "Beijing"}, "call_t"))
            return make_resp("", finish="tool_calls", prompt=363, tool_calls=calls)

        return handler

    def test_parallel_match(self):
        off = FakeClient(self._handler(lambda i: 2))
        rel = FakeClient(self._handler(lambda i: 2))
        ctx = ProbeContext(off, rel, "a", "b", trials=4)
        cmp = probe_parallel_tool_calls(ctx)
        self.assertEqual(cmp.verdict, "match")

    def test_parallel_rate_drop_is_mismatch(self):
        off = FakeClient(self._handler(lambda i: 2))
        rel = FakeClient(self._handler(lambda i: 2 if i < 3 else 1))
        ctx = ProbeContext(off, rel, "a", "b", trials=6)
        cmp = probe_parallel_tool_calls(ctx)
        self.assertEqual(cmp.verdict, "mismatch")

    def test_parallel_never_is_degraded(self):
        off = FakeClient(self._handler(lambda i: 2))
        rel = FakeClient(self._handler(lambda i: 1))
        ctx = ProbeContext(off, rel, "a", "b", trials=4)
        cmp = probe_parallel_tool_calls(ctx)
        self.assertEqual(cmp.verdict, "degraded")

    def test_parallel_token_pairing(self):
        def make(tokens_for_city):
            def handler(payload):
                city = next(
                    c for c in ("Beijing", "Shanghai", "Shenzhen", "Chengdu", "Hangzhou", "Wuhan")
                    if c in payload["messages"][-1]["content"]
                )
                return make_resp(
                    "",
                    finish="tool_calls",
                    prompt=tokens_for_city[city],
                    tool_calls=[
                        tc("get_weather", {"city": city}, "call_w"),
                        tc("get_time", {"city": city}, "call_t"),
                    ],
                )

            return handler

        off = FakeClient(
            make({"Beijing": 363, "Shanghai": 364, "Shenzhen": 365, "Chengdu": 366, "Hangzhou": 367, "Wuhan": 368})
        )
        rel = FakeClient(
            make({"Beijing": 363, "Shanghai": 364, "Shenzhen": 365, "Chengdu": 366, "Hangzhou": 367, "Wuhan": 368})
        )
        ctx = ProbeContext(off, rel, "a", "b", trials=6)
        self.assertEqual(probe_parallel_tool_calls(ctx).verdict, "match")

        swapped = FakeClient(
            make({"Beijing": 364, "Shanghai": 363, "Shenzhen": 365, "Chengdu": 366, "Hangzhou": 367, "Wuhan": 368})
        )
        ctx2 = ProbeContext(FakeClient(off.handler), swapped, "a", "b", trials=6)
        cmp = probe_parallel_tool_calls(ctx2)
        self.assertEqual(cmp.verdict, "mismatch")
        self.assertTrue(any("逐次 prompt_tokens" in c["name"] and not c["match"] for c in cmp.checks))


class ModelMatchTests(unittest.TestCase):
    def test_exact_and_provider_prefix(self):
        self.assertTrue(models_match("deepseek-flash", "deepseek-flash"))
        self.assertTrue(models_match("deepseek-flash", "deepseek/deepseek-flash"))
        self.assertTrue(models_match("deepseek_v4.1-flash", "deepseek-v4.1-flash"))

    def test_prefix_shortening_rejected(self):
        self.assertFalse(models_match("deepseek-v4.1-flash-1214", "deepseek-v4.1-flash"))
        self.assertFalse(models_match("deepseek-flash", "deepseek"))
        self.assertFalse(models_match("deepseek-flash", ""))


class AgentLoopTests(unittest.TestCase):
    def test_agent_loop_match(self):
        def handler(payload):
            if any(m.get("role") == "tool" for m in payload["messages"]):
                return make_resp("Temperature 12°C, local time 10:30.", prompt=50)
            return make_resp(
                "",
                finish="tool_calls",
                prompt=363,
                tool_calls=[
                    tc("get_weather", {"city": "Beijing"}, "call_w"),
                    tc("get_time", {"city": "Beijing"}, "call_t"),
                ],
            )

        ctx = ProbeContext(FakeClient(handler), FakeClient(handler), "a", "b", trials=2)
        cmp = probe_agent_loop(ctx)
        self.assertEqual(cmp.verdict, "match")
        self.assertEqual(cmp.official.status, "pass")


class StreamTests(unittest.TestCase):
    def test_stream_match(self):
        def handler(payload):
            if payload.get("stream"):
                return StreamResponse(
                    text="relay diff stream check",
                    reasoning="",
                    finish_reason="stop",
                    usage=usage(20, 5),
                    chunks=4,
                    latency_ms=8.0,
                )
            return make_resp("relay diff stream check", prompt=20, completion=5)

        ctx = ProbeContext(FakeClient(handler), FakeClient(handler), "a", "b")
        cmp = probe_stream_consistency(ctx)
        self.assertEqual(cmp.verdict, "match")

    def test_stream_options_fallback(self):
        from relaydiff.client import APIError

        def handler(payload):
            if payload.get("stream"):
                if "stream_options" in payload:
                    raise APIError(400, "stream_options unsupported")
                return StreamResponse("check", "", "stop", usage(20, 5), 2, 5.0)
            return make_resp("check", prompt=20, completion=5)

        ctx = ProbeContext(FakeClient(handler), FakeClient(handler), "a", "b")
        cmp = probe_stream_consistency(ctx)
        self.assertEqual(cmp.verdict, "match")
        self.assertFalse(cmp.official.checks["stream_options_supported"])

    def test_missing_finish_reason_is_difference(self):
        def official_handler(payload):
            if payload.get("stream"):
                return StreamResponse("check", "", "stop", usage(20, 5), 2, 5.0)
            return make_resp("check", prompt=20, completion=5)

        def relay_handler(payload):
            if payload.get("stream"):
                return StreamResponse("check", "", None, usage(20, 5), 2, 5.0)
            return make_resp("check", prompt=20, completion=5)

        ctx = ProbeContext(FakeClient(official_handler), FakeClient(relay_handler), "a", "b")
        cmp = probe_stream_consistency(ctx)
        self.assertEqual(cmp.official.status, "pass")
        self.assertEqual(cmp.relay.status, "fail")
        self.assertEqual(cmp.verdict, "degraded")


class LongContextTests(unittest.TestCase):
    def test_long_context_match(self):
        handler = lambda p: make_resp("QK7M2, VX9P4, RT3W8", prompt=500, completion=10)
        ctx = ProbeContext(
            FakeClient(handler), FakeClient(handler), "a", "b", long_context_tokens=[400]
        )
        cmp = probe_long_context(ctx)
        self.assertEqual(cmp.verdict, "match")
        self.assertEqual(cmp.official.checks["tiers"][0]["recall"], 3)


if __name__ == "__main__":
    unittest.main()
