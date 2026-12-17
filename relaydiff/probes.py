"""Behavioral probes shared by the official-vs-relay differential runner."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .client import APIError, APIResponse, StreamResponse
from .haystack import DEFAULT_NEEDLES, build_haystack, evaluate_recall, estimate_tokens
from .models import ProbeComparison, SideOutcome


@dataclass
class ProbeContext:
    official: Any
    relay: Any
    official_model: str
    relay_model: str
    trials: int = 6
    long_context_tokens: list[int] = field(default_factory=list)
    timeout: float | None = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def normalize_usage(raw_usage: Any) -> dict[str, int | None]:
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    pdetails = usage.get("prompt_tokens_details")
    cdetails = usage.get("completion_tokens_details")
    cached = pdetails.get("cached_tokens") if isinstance(pdetails, dict) else None
    if _int(cached) is None:
        cached = usage.get("prompt_cache_hit_tokens")
    reasoning = cdetails.get("reasoning_tokens") if isinstance(cdetails, dict) else None
    return {
        "prompt_tokens": _int(usage.get("prompt_tokens")),
        "completion_tokens": _int(usage.get("completion_tokens")),
        "total_tokens": _int(usage.get("total_tokens")),
        "reasoning_tokens": _int(reasoning),
        "cached_tokens": _int(cached),
    }


def extract_usage(resp: dict[str, Any]) -> dict[str, int | None]:
    return normalize_usage(resp.get("usage") if isinstance(resp, dict) else None)


def usage_arithmetic_ok(usage: dict[str, int | None]) -> bool:
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    return prompt is not None and completion is not None and total is not None and prompt + completion == total


def first_choice(resp: dict[str, Any]) -> dict[str, Any]:
    choices = resp.get("choices") if isinstance(resp, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return {}


def message_of(resp: dict[str, Any]) -> dict[str, Any]:
    message = first_choice(resp).get("message")
    return message if isinstance(message, dict) else {}


def content_of(resp: dict[str, Any]) -> str:
    content = message_of(resp).get("content")
    return content if isinstance(content, str) else ""


def finish_of(resp: dict[str, Any]) -> str | None:
    value = first_choice(resp).get("finish_reason")
    return value if isinstance(value, str) else None


def tool_calls_of(resp: dict[str, Any]) -> list[dict[str, Any]]:
    calls = message_of(resp).get("tool_calls")
    return [c for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []


def parse_tool_call(tc: dict[str, Any]) -> dict[str, Any]:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    raw_args = fn.get("arguments")
    parsed = None
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            parsed = None
    elif isinstance(raw_args, dict):
        parsed = raw_args
    if isinstance(raw_args, str):
        raw_text = raw_args
    elif raw_args is None:
        raw_text = ""
    else:
        raw_text = json.dumps(raw_args, ensure_ascii=False)
    return {
        "id": tc.get("id"),
        "name": fn.get("name"),
        "arguments_raw": raw_text[:300],
        "arguments_parsed": parsed,
    }


def normalize_text(value: str) -> str:
    text = str(value or "").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .。!！,，:：;；\n\t")


def models_match(requested: str, returned: str) -> bool:
    if not requested or not returned:
        return False
    a = str(requested).strip().lower().removeprefix("models/").replace(".", "-").replace("_", "-")
    b = str(returned).strip().lower().removeprefix("models/").replace(".", "-").replace("_", "-")
    if a == b:
        return True
    # Allow provider-prefixed names (e.g. "deepseek/deepseek-flash" vs "deepseek-flash"),
    # but require an exact match after normalization: no prefix shortening, so a
    # relay cannot claim "deepseek-v4.1-flash-1214" while returning "deepseek-v4.1-flash".
    a_short = a.split("/")[-1]
    b_short = b.split("/")[-1]
    return a_short == b_short


def _paired_tokens_match(official_values: list[Any], relay_values: list[Any]) -> bool:
    """Compare token counts position by position (trials/cities are paired in order)."""
    if not official_values or not relay_values or len(official_values) != len(relay_values):
        return False
    return all(
        a is not None and b is not None and a == b
        for a, b in zip(official_values, relay_values)
    )


def _safe(fn: Callable[[Any, str], SideOutcome], client: Any, model: str) -> SideOutcome:
    try:
        return fn(client, model)
    except Exception as exc:  # noqa: BLE001
        return SideOutcome(status="error", summary=f"请求失败: {exc}", error=str(exc))


def _add_check(
    checks: list[dict[str, Any]],
    name: str,
    official_value: Any,
    relay_value: Any,
    match: bool,
) -> None:
    checks.append(
        {
            "name": name,
            "official": official_value,
            "relay": relay_value,
            "match": bool(match),
        }
    )


def make_comparison(
    name: str,
    title: str,
    weight: float,
    official: SideOutcome,
    relay: SideOutcome,
    checks: list[dict[str, Any]],
    note: str = "",
) -> ProbeComparison:
    if official.status == "error":
        verdict = "baseline_error"
    elif relay.status == "error":
        verdict = "relay_error"
    elif official.status != "pass":
        verdict = "not_comparable"
        if not note:
            note = "官方基线未通过该探针，无法据此判断中转差异"
    elif relay.status != "pass":
        verdict = "degraded"
    else:
        failed = [c["name"] for c in checks if c.get("match") is False]
        if failed:
            verdict = "mismatch"
            suffix = "差异项: " + ", ".join(failed)
            note = f"{note}；{suffix}" if note else suffix
        else:
            verdict = "match"
    return ProbeComparison(
        name=name,
        title=title,
        weight=weight,
        official=official,
        relay=relay,
        verdict=verdict,
        note=note,
        checks=checks,
    )


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# Probe 1: basic_parity
# ---------------------------------------------------------------------------


def probe_basic(ctx: ProbeContext) -> ProbeComparison:
    name = "basic_parity"
    title = "基础响应与 Token 对齐"
    weight = 15.0
    prompt = "Reply with exactly: pong"

    def payload(model: str) -> dict[str, Any]:
        return {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 32,
        }

    def work(client: Any, model: str) -> SideOutcome:
        res: APIResponse = client.chat(payload(model), timeout=ctx.timeout)
        resp = res.body
        usage = extract_usage(resp)
        content = content_of(resp)
        calls = tool_calls_of(resp)
        response_model = resp.get("model")
        model_ok = models_match(model, str(response_model or ""))
        content_ok = "pong" in normalize_text(content)
        finish_ok = finish_of(resp) == "stop"
        usage_ok = usage_arithmetic_ok(usage)
        ok = bool(model_ok and content_ok and finish_ok and usage_ok and not calls)
        return SideOutcome(
            status="pass" if ok else "fail",
            summary="pong 正常" if ok else "基础响应异常",
            checks={
                "response_model": response_model,
                "model_match": model_ok,
                "content": content[:160],
                "content_ok": content_ok,
                "finish_reason": finish_of(resp),
                "finish_ok": finish_ok,
                "usage": usage,
                "usage_ok": usage_ok,
                "has_tool_calls": bool(calls),
            },
            metrics={"latency_ms": round(res.latency_ms, 1), "prompt_tokens": usage["prompt_tokens"]},
        )

    official = _safe(work, ctx.official, ctx.official_model)
    relay = _safe(work, ctx.relay, ctx.relay_model)

    checks: list[dict[str, Any]] = []
    if official.status != "error" and relay.status != "error":
        ou = official.checks.get("usage") or {}
        ru = relay.checks.get("usage") or {}
        _add_check(
            checks,
            "prompt_tokens 一致",
            ou.get("prompt_tokens"),
            ru.get("prompt_tokens"),
            ou.get("prompt_tokens") is not None and ou.get("prompt_tokens") == ru.get("prompt_tokens"),
        )
        _add_check(
            checks,
            "响应内容均包含 pong",
            official.checks.get("content_ok"),
            relay.checks.get("content_ok"),
            bool(official.checks.get("content_ok") and relay.checks.get("content_ok")),
        )
        _add_check(
            checks,
            "返回模型名与请求匹配",
            official.checks.get("model_match"),
            relay.checks.get("model_match"),
            bool(official.checks.get("model_match") and relay.checks.get("model_match")),
        )
    return make_comparison(name, title, weight, official, relay, checks)


# ---------------------------------------------------------------------------
# Probe 2: token_scaling
# ---------------------------------------------------------------------------

SCALING_SHORT = "Reply with exactly: ok"
SCALING_LONG = SCALING_SHORT + "\n\nReference text:" + (" apple" * 80)
SCALING_ZH = "请只回复：好的"


def probe_token_scaling(ctx: ProbeContext) -> ProbeComparison:
    name = "token_scaling"
    title = "Token 计数缩放与隐藏提示词"
    weight = 15.0
    cases = [
        ("short", SCALING_SHORT, 64, "ok"),
        ("long", SCALING_LONG, 64, "ok"),
        ("zh", SCALING_ZH, 64, "好的"),
    ]

    def work(client: Any, model: str) -> SideOutcome:
        calls: dict[str, Any] = {}
        all_ok = True
        for key, prompt, max_tokens, expected in cases:
            res: APIResponse = client.chat(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                },
                timeout=ctx.timeout,
            )
            usage = extract_usage(res.body)
            content = content_of(res.body)
            if key == "zh":
                content_ok = expected in content or "ok" in normalize_text(content)
            else:
                content_ok = expected in normalize_text(content)
            arith_ok = usage_arithmetic_ok(usage)
            calls[key] = {
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "reasoning_tokens": usage["reasoning_tokens"],
                "content": content[:80],
                "content_ok": content_ok,
                "arithmetic_ok": arith_ok,
                "latency_ms": round(res.latency_ms, 1),
            }
            all_ok = all_ok and content_ok and arith_ok and usage["prompt_tokens"] is not None

        short_pt = calls["short"]["prompt_tokens"]
        long_pt = calls["long"]["prompt_tokens"]
        delta = long_pt - short_pt if short_pt is not None and long_pt is not None else None
        delta_ok = delta is not None and 40 <= delta <= 140
        all_ok = all_ok and delta_ok
        return SideOutcome(
            status="pass" if all_ok else "fail",
            summary=f"prompt_tokens short={short_pt} long={long_pt} zh={calls['zh']['prompt_tokens']}",
            checks={**calls, "delta": delta, "delta_ok": delta_ok},
            metrics={"delta": delta},
        )

    official = _safe(work, ctx.official, ctx.official_model)
    relay = _safe(work, ctx.relay, ctx.relay_model)

    checks: list[dict[str, Any]] = []
    if official.status != "error" and relay.status != "error":
        for key, label in (("short", "短英文 prompt_tokens"), ("long", "加长 prompt_tokens"), ("zh", "中文 prompt_tokens")):
            oc = official.checks.get(key) or {}
            rc = relay.checks.get(key) or {}
            _add_check(
                checks,
                f"{label} 一致",
                oc.get("prompt_tokens"),
                rc.get("prompt_tokens"),
                oc.get("prompt_tokens") is not None and oc.get("prompt_tokens") == rc.get("prompt_tokens"),
            )
        od = official.checks.get("delta")
        rd = relay.checks.get("delta")
        tol = max(2, int(abs(od) * 0.05)) if isinstance(od, int) else 2
        _add_check(
            checks,
            "加长文本 token 增量一致",
            od,
            rd,
            isinstance(od, int) and isinstance(rd, int) and abs(od - rd) <= tol,
        )
    return make_comparison(name, title, weight, official, relay, checks)


# ---------------------------------------------------------------------------
# Probe 3: structured_output
# ---------------------------------------------------------------------------

STRUCTURED_SCHEMA = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "nonce": {"type": "string"},
    },
    "required": ["ok", "nonce"],
    "additionalProperties": False,
}
STRUCTURED_PROMPT = 'Return JSON matching the schema with ok=true and nonce="relay-diff".'


def _call_structured(client: Any, model: str, timeout: float | None) -> tuple[APIResponse, str]:
    base = {
        "model": model,
        "messages": [{"role": "user", "content": STRUCTURED_PROMPT}],
        "temperature": 0,
        "max_tokens": 128,
    }
    try:
        res = client.chat(
            {
                **base,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "relay_diff_probe",
                        "strict": True,
                        "schema": STRUCTURED_SCHEMA,
                    },
                },
            },
            timeout=timeout,
        )
        return res, "json_schema"
    except APIError as err:
        if err.status_code in (400, 404, 422):
            res = client.chat(
                {**base, "response_format": {"type": "json_object"}},
                timeout=timeout,
            )
            return res, "json_object_fallback"
        raise


def probe_structured_output(ctx: ProbeContext) -> ProbeComparison:
    name = "structured_output"
    title = "结构化输出 JSON"
    weight = 15.0

    def work(client: Any, model: str) -> SideOutcome:
        res, mode = _call_structured(client, model, ctx.timeout)
        content = content_of(res.body)
        parsed = None
        try:
            parsed = json.loads(content.strip())
        except (json.JSONDecodeError, TypeError):
            parsed = None
        json_ok = isinstance(parsed, dict)
        ok_field = json_ok and parsed.get("ok") is True
        nonce_field = json_ok and parsed.get("nonce") == "relay-diff"
        finish_ok = finish_of(res.body) == "stop"
        usage = extract_usage(res.body)
        ok = bool(json_ok and ok_field and nonce_field and finish_ok and usage_arithmetic_ok(usage))
        return SideOutcome(
            status="pass" if ok else "fail",
            summary=f"JSON 合规（{mode}）" if ok else f"结构化输出异常（{mode}）",
            checks={
                "mode": mode,
                "content": content[:200],
                "json_ok": json_ok,
                "ok_field": ok_field,
                "nonce_field": nonce_field,
                "finish_reason": finish_of(res.body),
                "finish_ok": finish_ok,
                "usage": usage,
            },
        )

    official = _safe(work, ctx.official, ctx.official_model)
    relay = _safe(work, ctx.relay, ctx.relay_model)

    checks: list[dict[str, Any]] = []
    if official.status != "error" and relay.status != "error":
        _add_check(
            checks,
            "response_format 模式一致",
            official.checks.get("mode"),
            relay.checks.get("mode"),
            official.checks.get("mode") == relay.checks.get("mode"),
        )
        _add_check(
            checks,
            "JSON 字段结果一致",
            {"ok": official.checks.get("ok_field"), "nonce": official.checks.get("nonce_field")},
            {"ok": relay.checks.get("ok_field"), "nonce": relay.checks.get("nonce_field")},
            bool(
                official.checks.get("ok_field")
                and relay.checks.get("ok_field")
                and official.checks.get("nonce_field")
                and relay.checks.get("nonce_field")
            ),
        )
        ou = official.checks.get("usage") or {}
        ru = relay.checks.get("usage") or {}
        _add_check(
            checks,
            "prompt_tokens 一致",
            ou.get("prompt_tokens"),
            ru.get("prompt_tokens"),
            ou.get("prompt_tokens") is not None and ou.get("prompt_tokens") == ru.get("prompt_tokens"),
        )
    return make_comparison(name, title, weight, official, relay, checks)


# ---------------------------------------------------------------------------
# Probe 4: single tool call
# ---------------------------------------------------------------------------

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
    },
}

PARALLEL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current local time for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]


def probe_tool_calling(ctx: ProbeContext) -> ProbeComparison:
    name = "tool_calling"
    title = "单工具调用"
    weight = 10.0
    prompt = "What is the weather in Beijing? Use the get_weather tool with city='Beijing' and unit='celsius'."

    def work(client: Any, model: str) -> SideOutcome:
        res: APIResponse = client.chat(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "tools": [WEATHER_TOOL],
                "tool_choice": "auto",
                "temperature": 0,
                "max_tokens": 256,
            },
            timeout=ctx.timeout,
        )
        parsed = [parse_tool_call(tc) for tc in tool_calls_of(res.body)]
        first = parsed[0] if parsed else {}
        args = first.get("arguments_parsed") if isinstance(first.get("arguments_parsed"), dict) else {}
        name_ok = first.get("name") == "get_weather"
        city_ok = "beijing" in str(args.get("city", "")).lower()
        unit_ok = str(args.get("unit", "")).lower() == "celsius"
        finish_ok = finish_of(res.body) == "tool_calls"
        usage = extract_usage(res.body)
        ok = bool(name_ok and city_ok and unit_ok and finish_ok and usage_arithmetic_ok(usage))
        return SideOutcome(
            status="pass" if ok else "fail",
            summary="get_weather(Beijing, celsius) 正常" if ok else "工具调用异常",
            checks={
                "tool_name": first.get("name"),
                "arguments": args,
                "arguments_raw": first.get("arguments_raw"),
                "name_ok": name_ok,
                "city_ok": city_ok,
                "unit_ok": unit_ok,
                "finish_reason": finish_of(res.body),
                "finish_ok": finish_ok,
                "usage": usage,
            },
        )

    official = _safe(work, ctx.official, ctx.official_model)
    relay = _safe(work, ctx.relay, ctx.relay_model)

    checks: list[dict[str, Any]] = []
    if official.status != "error" and relay.status != "error":
        _add_check(
            checks,
            "工具名与参数一致",
            {"name": official.checks.get("tool_name"), "args": official.checks.get("arguments")},
            {"name": relay.checks.get("tool_name"), "args": relay.checks.get("arguments")},
            official.checks.get("tool_name") == relay.checks.get("tool_name")
            and _canonical(official.checks.get("arguments")) == _canonical(relay.checks.get("arguments")),
        )
        ou = official.checks.get("usage") or {}
        ru = relay.checks.get("usage") or {}
        _add_check(
            checks,
            "prompt_tokens 一致",
            ou.get("prompt_tokens"),
            ru.get("prompt_tokens"),
            ou.get("prompt_tokens") is not None and ou.get("prompt_tokens") == ru.get("prompt_tokens"),
        )
    return make_comparison(name, title, weight, official, relay, checks)


# ---------------------------------------------------------------------------
# Probe 5: parallel tool calls (key differentiator for newer agentic models)
# ---------------------------------------------------------------------------

PARALLEL_CITIES = ["Beijing", "Shanghai", "Shenzhen", "Chengdu", "Hangzhou", "Wuhan", "Nanjing", "Xi'an"]


def _parallel_prompt(city: str) -> str:
    return (
        f"I need two independent lookups for {city}: the current weather and the current local time. "
        "Call both get_weather and get_time now in parallel in a single response."
    )


def probe_parallel_tool_calls(ctx: ProbeContext) -> ProbeComparison:
    name = "parallel_tool_calls"
    title = "并行工具调用"
    weight = 20.0
    n_trials = max(1, int(ctx.trials))

    def work(client: Any, model: str) -> SideOutcome:
        samples: list[dict[str, Any]] = []
        prompt_tokens: list[int] = []
        success = 0
        for i in range(n_trials):
            city = PARALLEL_CITIES[i % len(PARALLEL_CITIES)]
            res: APIResponse = client.chat(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": _parallel_prompt(city)}],
                    "tools": PARALLEL_TOOLS,
                    "tool_choice": "auto",
                    "temperature": 0,
                    "max_tokens": 512,
                },
                timeout=ctx.timeout,
            )
            parsed = [parse_tool_call(tc) for tc in tool_calls_of(res.body)]
            names = sorted(str(p.get("name")) for p in parsed if p.get("name"))
            two_calls = len(parsed) >= 2 and "get_weather" in names and "get_time" in names
            if two_calls:
                success += 1
            usage = extract_usage(res.body)
            if usage["prompt_tokens"] is not None:
                prompt_tokens.append(usage["prompt_tokens"])
            samples.append(
                {
                    "trial": i + 1,
                    "city": city,
                    "two_calls": two_calls,
                    "tool_calls": names,
                    "finish_reason": finish_of(res.body),
                    "prompt_tokens": usage["prompt_tokens"],
                    "latency_ms": round(res.latency_ms, 1),
                    "content_preview": content_of(res.body)[:80],
                }
            )
        rate = success / n_trials
        ok = rate >= 0.5
        return SideOutcome(
            status="pass" if ok else "fail",
            summary=f"{success}/{n_trials} 次单轮返回 2 个并行工具调用",
            checks={
                "trials": n_trials,
                "two_call_trials": success,
                "rate": round(rate, 3),
                "prompt_tokens": prompt_tokens,
                "samples": samples,
            },
            metrics={"rate": round(rate, 3)},
        )

    official = _safe(work, ctx.official, ctx.official_model)
    relay = _safe(work, ctx.relay, ctx.relay_model)

    checks: list[dict[str, Any]] = []
    if official.status != "error" and relay.status != "error":
        orate = float(official.checks.get("rate") or 0.0)
        rrate = float(relay.checks.get("rate") or 0.0)
        _add_check(
            checks,
            "并行调用率不低于官方（容差 34%）",
            orate,
            rrate,
            rrate >= orate - 0.34,
        )
        opts = official.checks.get("prompt_tokens") or []
        rpts = relay.checks.get("prompt_tokens") or []
        _add_check(
            checks,
            "逐次 prompt_tokens 一致",
            opts,
            rpts,
            _paired_tokens_match(opts, rpts),
        )
    note = f"抽样 {n_trials} 次，指令相同、城市轮换"
    return make_comparison(name, title, weight, official, relay, checks, note=note)


# ---------------------------------------------------------------------------
# Probe 6: agent loop with parallel tool calls
# ---------------------------------------------------------------------------


def probe_agent_loop(ctx: ProbeContext) -> ProbeComparison:
    name = "agent_loop"
    title = "Agent 多轮工具链路"
    weight = 10.0
    trials = max(1, min(2, int(ctx.trials)))
    cities = ["Beijing", "Chengdu"][:trials]

    def work(client: Any, model: str) -> SideOutcome:
        samples: list[dict[str, Any]] = []
        success = 0
        for city in cities:
            prompt = _parallel_prompt(city)
            payload1 = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "tools": PARALLEL_TOOLS,
                "tool_choice": "auto",
                "temperature": 0,
                "max_tokens": 512,
            }
            res1: APIResponse = client.chat(payload1, timeout=ctx.timeout)
            msg = message_of(res1.body)
            parsed = [parse_tool_call(tc) for tc in tool_calls_of(res1.body)]
            names = sorted(str(p.get("name")) for p in parsed if p.get("name"))
            first_parallel = len(parsed) >= 2 and "get_weather" in names and "get_time" in names
            usage1 = extract_usage(res1.body)
            answer = ""
            answer_ok = False
            step2_error: str | None = None
            if parsed:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": msg.get("tool_calls") or [],
                }
                if msg.get("reasoning_content"):
                    assistant_msg["reasoning_content"] = msg.get("reasoning_content")
                messages: list[dict[str, Any]] = [
                    {"role": "user", "content": prompt},
                    assistant_msg,
                ]
                for idx, call in enumerate(parsed):
                    if call.get("name") == "get_weather":
                        result = {"temperature_c": 12, "condition": "sunny"}
                    elif call.get("name") == "get_time":
                        result = {"local_time": "10:30"}
                    else:
                        result = {"ok": True}
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id") or f"call_{idx}",
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                messages.append(
                    {"role": "user", "content": "Now state the temperature in Celsius and the local time from the tool results."}
                )
                try:
                    res2: APIResponse = client.chat(
                        {
                            "model": model,
                            "messages": messages,
                            "temperature": 0,
                            "max_tokens": 256,
                        },
                        timeout=ctx.timeout,
                    )
                    answer = content_of(res2.body)
                    answer_ok = ("12" in answer) and ("10:30" in answer or "10.30" in answer)
                except Exception as exc:  # noqa: BLE001
                    step2_error = str(exc)
            ok = bool(first_parallel and answer_ok)
            if ok:
                success += 1
            samples.append(
                {
                    "city": city,
                    "first_parallel": first_parallel,
                    "tool_calls": names,
                    "step1_prompt_tokens": usage1["prompt_tokens"],
                    "step1_finish_reason": finish_of(res1.body),
                    "answer_preview": answer[:200],
                    "answer_ok": answer_ok,
                    "step2_error": step2_error,
                }
            )
        rate = success / len(cities)
        ok = rate >= 0.5
        return SideOutcome(
            status="pass" if ok else "fail",
            summary=f"{success}/{len(cities)} 次完成“并行调用 → 消费工具结果”",
            checks={"trials": len(cities), "success_trials": success, "rate": round(rate, 3), "samples": samples},
            metrics={"rate": round(rate, 3)},
        )

    official = _safe(work, ctx.official, ctx.official_model)
    relay = _safe(work, ctx.relay, ctx.relay_model)

    checks: list[dict[str, Any]] = []
    if official.status != "error" and relay.status != "error":
        opts = [s.get("step1_prompt_tokens") for s in (official.checks.get("samples") or [])]
        rpts = [s.get("step1_prompt_tokens") for s in (relay.checks.get("samples") or [])]
        _add_check(
            checks,
            "逐城市第一步 prompt_tokens 一致",
            opts,
            rpts,
            _paired_tokens_match(opts, rpts),
        )
    return make_comparison(name, title, weight, official, relay, checks)


# ---------------------------------------------------------------------------
# Probe 7: stream consistency
# ---------------------------------------------------------------------------


def probe_stream_consistency(ctx: ProbeContext) -> ProbeComparison:
    name = "stream_consistency"
    title = "流式/非流式一致性"
    weight = 10.0
    prompt = "Reply with exactly: relay diff stream check"
    base = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 96,
    }

    def work(client: Any, model: str) -> SideOutcome:
        payload = {"model": model, **base}
        non_stream: APIResponse = client.chat(payload, timeout=ctx.timeout)
        non_text = content_of(non_stream.body)
        non_finish = finish_of(non_stream.body)
        non_usage = extract_usage(non_stream.body)

        stream_options_supported = True
        try:
            stream: StreamResponse = client.chat_stream(
                {**payload, "stream_options": {"include_usage": True}},
                timeout=ctx.timeout,
            )
        except APIError as err:
            if err.status_code in (400, 422):
                stream_options_supported = False
                stream = client.chat_stream(payload, timeout=ctx.timeout)
            else:
                raise

        stream_usage = normalize_usage(stream.usage)
        text_match = normalize_text(non_text) == normalize_text(stream.text) and bool(non_text.strip())
        # Both sides must report a concrete finish_reason and they must agree; a
        # missing finish_reason on either side is a difference, not a wildcard.
        finish_match = (
            isinstance(non_finish, str)
            and bool(non_finish)
            and isinstance(stream.finish_reason, str)
            and bool(stream.finish_reason)
            and stream.finish_reason == non_finish
        )
        usage_match = (
            stream_usage.get("prompt_tokens") is not None
            and non_usage.get("prompt_tokens") is not None
            and abs(int(stream_usage["prompt_tokens"]) - int(non_usage["prompt_tokens"])) <= 1
        )
        ok = bool(text_match and finish_match and usage_match)
        return SideOutcome(
            status="pass" if ok else "fail",
            summary="流式文本/结束原因/usage 均一致" if ok else "流式一致性异常",
            checks={
                "non_stream_text": non_text[:200],
                "stream_text": stream.text[:200],
                "text_match": text_match,
                "non_stream_finish": non_finish,
                "stream_finish": stream.finish_reason,
                "finish_match": finish_match,
                "non_stream_usage": non_usage,
                "stream_usage": stream_usage,
                "usage_match": usage_match,
                "stream_chunks": stream.chunks,
                "stream_options_supported": stream_options_supported,
            },
        )

    official = _safe(work, ctx.official, ctx.official_model)
    relay = _safe(work, ctx.relay, ctx.relay_model)

    checks: list[dict[str, Any]] = []
    if official.status != "error" and relay.status != "error":
        on = official.checks.get("non_stream_usage") or {}
        rn = relay.checks.get("non_stream_usage") or {}
        _add_check(
            checks,
            "非流式 prompt_tokens 一致",
            on.get("prompt_tokens"),
            rn.get("prompt_tokens"),
            on.get("prompt_tokens") is not None and on.get("prompt_tokens") == rn.get("prompt_tokens"),
        )
        os_ = official.checks.get("stream_usage") or {}
        rs_ = relay.checks.get("stream_usage") or {}
        _add_check(
            checks,
            "流式 prompt_tokens 一致",
            os_.get("prompt_tokens"),
            rs_.get("prompt_tokens"),
            os_.get("prompt_tokens") is not None and os_.get("prompt_tokens") == rs_.get("prompt_tokens"),
        )
        _add_check(
            checks,
            "stream_options 支持一致",
            official.checks.get("stream_options_supported"),
            relay.checks.get("stream_options_supported"),
            official.checks.get("stream_options_supported")
            == relay.checks.get("stream_options_supported"),
        )
    return make_comparison(name, title, weight, official, relay, checks)


# ---------------------------------------------------------------------------
# Probe 8: long context needle-in-haystack (opt-in, expensive)
# ---------------------------------------------------------------------------


def probe_long_context(ctx: ProbeContext) -> ProbeComparison:
    name = "long_context"
    tiers = list(ctx.long_context_tokens) or [32000]
    tier_label = ", ".join(f"{t // 1000}k" if t % 1000 == 0 else str(t) for t in tiers)
    title = f"长上下文检索 ({tier_label})"
    weight = 20.0

    def work(client: Any, model: str) -> SideOutcome:
        tier_results: list[dict[str, Any]] = []
        all_ok = True
        for target in tiers:
            doc, question = build_haystack(target)
            # Respect the user's --timeout (fall back to 300s only if none was set).
            # Users running long_context should raise --timeout themselves.
            call_timeout = float(ctx.timeout) if ctx.timeout else 300.0
            res: APIResponse = client.chat(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": doc + "\n\n" + question}],
                    "temperature": 0,
                    "max_tokens": 512,
                },
                timeout=call_timeout,
            )
            answer = content_of(res.body)
            found = evaluate_recall(answer, DEFAULT_NEEDLES)
            usage = extract_usage(res.body)
            ok = len(found) == len(DEFAULT_NEEDLES)
            all_ok = all_ok and ok
            tier_results.append(
                {
                    "target_tokens": target,
                    "estimated_input_tokens": estimate_tokens(doc + " " + question),
                    "recall": len(found),
                    "needles_found": found,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "finish_reason": finish_of(res.body),
                    "latency_ms": round(res.latency_ms, 1),
                    "answer_preview": answer[:200],
                }
            )
        summary = "; ".join(f"{t['target_tokens']}→{t['recall']}/{len(DEFAULT_NEEDLES)}" for t in tier_results)
        return SideOutcome(
            status="pass" if all_ok else "fail",
            summary=f"needle 召回: {summary}",
            checks={"tiers": tier_results},
            metrics={"tiers": len(tier_results)},
        )

    official = _safe(work, ctx.official, ctx.official_model)
    relay = _safe(work, ctx.relay, ctx.relay_model)

    checks: list[dict[str, Any]] = []
    if official.status != "error" and relay.status != "error":
        otiers = official.checks.get("tiers") or []
        rtiers = relay.checks.get("tiers") or []
        for ot, rt in zip(otiers, rtiers):
            label = f"{ot.get('target_tokens')} tokens"
            _add_check(
                checks,
                f"{label} prompt_tokens 一致",
                ot.get("prompt_tokens"),
                rt.get("prompt_tokens"),
                ot.get("prompt_tokens") is not None and ot.get("prompt_tokens") == rt.get("prompt_tokens"),
            )
            _add_check(
                checks,
                f"{label} 召回不低于官方",
                ot.get("recall"),
                rt.get("recall"),
                isinstance(ot.get("recall"), int)
                and isinstance(rt.get("recall"), int)
                and rt["recall"] >= ot["recall"],
            )
    return make_comparison(
        name,
        title,
        weight,
        official,
        relay,
        checks,
        note="needle 位于约 10%/50%/90% 位置，token 数为近似估计",
    )


PROBES: dict[str, Callable[[ProbeContext], ProbeComparison]] = {
    "basic_parity": probe_basic,
    "token_scaling": probe_token_scaling,
    "structured_output": probe_structured_output,
    "tool_calling": probe_tool_calling,
    "parallel_tool_calls": probe_parallel_tool_calls,
    "agent_loop": probe_agent_loop,
    "stream_consistency": probe_stream_consistency,
    "long_context": probe_long_context,
}

PROBE_TITLES = {
    "basic_parity": "基础响应与 Token 对齐",
    "token_scaling": "Token 计数缩放与隐藏提示词",
    "structured_output": "结构化输出 JSON",
    "tool_calling": "单工具调用",
    "parallel_tool_calls": "并行工具调用",
    "agent_loop": "Agent 多轮工具链路",
    "stream_consistency": "流式/非流式一致性",
    "long_context": "长上下文检索",
}

PROBE_WEIGHTS = {
    "basic_parity": 15.0,
    "token_scaling": 15.0,
    "structured_output": 15.0,
    "tool_calling": 10.0,
    "parallel_tool_calls": 20.0,
    "agent_loop": 10.0,
    "stream_consistency": 10.0,
    "long_context": 20.0,
}

QUICK_SUITE = ["basic_parity", "token_scaling", "tool_calling", "parallel_tool_calls"]
STANDARD_SUITE = [
    "basic_parity",
    "token_scaling",
    "structured_output",
    "tool_calling",
    "parallel_tool_calls",
    "agent_loop",
    "stream_consistency",
]
FULL_SUITE = STANDARD_SUITE + ["long_context"]
