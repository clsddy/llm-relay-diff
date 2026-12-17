// Browser port of relaydiff/probes.py.
//
// Every payload built here must stay byte-identical (after canonical JSON) to
// the Python implementation, otherwise the fingerprint check against the
// recorded official baseline fails. `tests/web/probes.test.mjs` replays a
// baseline through both sides and compares the outcome with a report produced
// by the Python code.

export const DEFAULT_NEEDLES = ["QK7M2", "VX9P4", "RT3W8"];

const NUMBER_WORDS = {
  1: "one",
  2: "two",
  3: "three",
  4: "four",
  5: "five",
  6: "six",
  7: "seven",
  8: "eight",
  9: "nine",
  10: "ten",
};

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

function intOrNull(value) {
  return typeof value === "number" && Number.isInteger(value) ? value : null;
}

function round1(value) {
  return Math.round(Number(value) * 10) / 10;
}

export function normalizeUsage(rawUsage) {
  const usage = rawUsage && typeof rawUsage === "object" && !Array.isArray(rawUsage) ? rawUsage : {};
  const pdetails = usage.prompt_tokens_details;
  const cdetails = usage.completion_tokens_details;
  let cached = pdetails && typeof pdetails === "object" ? pdetails.cached_tokens : undefined;
  if (intOrNull(cached) === null) cached = usage.prompt_cache_hit_tokens;
  const reasoning = cdetails && typeof cdetails === "object" ? cdetails.reasoning_tokens : undefined;
  return {
    prompt_tokens: intOrNull(usage.prompt_tokens),
    completion_tokens: intOrNull(usage.completion_tokens),
    total_tokens: intOrNull(usage.total_tokens),
    reasoning_tokens: intOrNull(reasoning),
    cached_tokens: intOrNull(cached),
  };
}

function extractUsage(resp) {
  return normalizeUsage(resp && typeof resp === "object" ? resp.usage : null);
}

function usageArithmeticOk(usage) {
  const { prompt_tokens: prompt, completion_tokens: completion, total_tokens: total } = usage;
  return prompt !== null && completion !== null && total !== null && prompt + completion === total;
}

function firstChoice(resp) {
  const choices = resp && typeof resp === "object" ? resp.choices : null;
  if (Array.isArray(choices) && choices.length && choices[0] && typeof choices[0] === "object") {
    return choices[0];
  }
  return {};
}

function messageOf(resp) {
  const message = firstChoice(resp).message;
  return message && typeof message === "object" ? message : {};
}

function contentOf(resp) {
  const content = messageOf(resp).content;
  return typeof content === "string" ? content : "";
}

function finishOf(resp) {
  const value = firstChoice(resp).finish_reason;
  return typeof value === "string" ? value : null;
}

function toolCallsOf(resp) {
  const calls = messageOf(resp).tool_calls;
  return Array.isArray(calls) ? calls.filter((c) => c && typeof c === "object") : [];
}

function parseToolCall(tc) {
  const fn = tc && tc.function && typeof tc.function === "object" ? tc.function : {};
  const rawArgs = fn.arguments;
  let parsed = null;
  if (typeof rawArgs === "string") {
    try {
      parsed = JSON.parse(rawArgs);
    } catch {
      parsed = null;
    }
  } else if (rawArgs && typeof rawArgs === "object") {
    parsed = rawArgs;
  }
  let rawText;
  if (typeof rawArgs === "string") rawText = rawArgs;
  else if (rawArgs === null || rawArgs === undefined) rawText = "";
  else rawText = JSON.stringify(rawArgs);
  return {
    id: tc.id ?? null,
    name: fn.name ?? null,
    arguments_raw: rawText.slice(0, 300),
    arguments_parsed: parsed,
  };
}

export function normalizeText(value) {
  const text = String(value ?? "").toLowerCase().replace(/\s+/g, " ");
  return text.replace(/^[ .。!！,，:：;；\n\t]+|[ .。!！,，:：;；\n\t]+$/g, "");
}

function modelsMatch(requested, returned) {
  if (!requested || !returned) return false;
  const norm = (s) =>
    String(s)
      .trim()
      .toLowerCase()
      .replace(/^models\//, "")
      .replace(/\./g, "-")
      .replace(/_/g, "-");
  const a = norm(requested);
  const b = norm(returned);
  if (a === b) return true;
  // Provider-prefixed names are allowed, but only an exact match after
  // normalization: a relay cannot shorten "deepseek-v4.1-flash-1214".
  return a.split("/").at(-1) === b.split("/").at(-1);
}

function pairedTokensMatch(officialValues, relayValues) {
  if (
    !Array.isArray(officialValues) ||
    !Array.isArray(relayValues) ||
    officialValues.length === 0 ||
    officialValues.length !== relayValues.length
  ) {
    return false;
  }
  return officialValues.every(
    (a, i) => a !== null && a !== undefined && relayValues[i] !== null && relayValues[i] !== undefined && a === relayValues[i],
  );
}

function sideOutcome({ status = "pass", summary = "", error = null, checks = {}, metrics = {} } = {}) {
  return { status, summary, error, checks, metrics };
}

async function safe(fn, client, model) {
  try {
    return await fn(client, model);
  } catch (err) {
    const message = err && err.message ? err.message : String(err);
    return sideOutcome({ status: "error", summary: `请求失败: ${message}`, error: message });
  }
}

function addCheck(checks, name, officialValue, relayValue, match) {
  checks.push({ name, official: officialValue, relay: relayValue, match: Boolean(match) });
}

function isInt(value) {
  return typeof value === "number" && Number.isInteger(value);
}

function makeComparison(name, title, weight, official, relay, checks, note = "") {
  let verdict;
  if (official.status === "error") verdict = "baseline_error";
  else if (relay.status === "error") verdict = "relay_error";
  else if (official.status !== "pass") {
    verdict = "not_comparable";
    if (!note) note = "官方基线未通过该探针，无法据此判断中转差异";
  } else if (relay.status !== "pass") verdict = "degraded";
  else {
    const failed = checks.filter((c) => c.match === false).map((c) => c.name);
    if (failed.length) {
      verdict = "mismatch";
      const suffix = `差异项: ${failed.join(", ")}`;
      note = note ? `${note}；${suffix}` : suffix;
    } else {
      verdict = "match";
    }
  }
  return { name, title, weight, official, relay, verdict, note, checks };
}

// ---------------------------------------------------------------------------
// Haystack (browser port of relaydiff/haystack.py)
// ---------------------------------------------------------------------------

export function buildHaystack(targetTokens, needles = DEFAULT_NEEDLES) {
  const list = [...needles];
  if (!list.length) throw new Error("needles 不能为空");
  const target = Math.max(200, Math.trunc(targetTokens));
  const overhead = 20 * list.length + 40;
  const fillerCount = Math.max(120, target - overhead);
  let positions = [
    Math.trunc(fillerCount * 0.1),
    Math.trunc(fillerCount * 0.5),
    Math.trunc(fillerCount * 0.9),
  ];
  if (list.length !== 3) {
    const step = fillerCount / (list.length + 1);
    positions = list.map((_, i) => Math.trunc(step * (i + 1)));
  }

  const segments = [];
  let cursor = 0;
  list.forEach((code, i) => {
    const pos = positions[i];
    if (pos > cursor) segments.push(Array(pos - cursor).fill("apple").join(" "));
    segments.push(`Note: the secret code is ${code}.`);
    cursor = pos;
  });
  if (cursor < fillerCount) segments.push(Array(fillerCount - cursor).fill("apple").join(" "));

  const doc = `Reference document:\n${segments.join("\n")}`;
  const countWord = NUMBER_WORDS[list.length] ?? String(list.length);
  const question =
    `The reference document above contains ${countWord} secret codes in sentences starting with ` +
    "'Note: the secret code is'. List all codes in order, separated by commas, and nothing else.";
  return [doc, question];
}

export function evaluateRecall(text, needles = DEFAULT_NEEDLES) {
  if (!text) return [];
  const upper = String(text).toUpperCase();
  return [...needles].filter((needle) => upper.includes(needle.toUpperCase()));
}

function estimateTokens(text) {
  return String(text ?? "")
    .split(/\s+/)
    .filter(Boolean).length;
}

// ---------------------------------------------------------------------------
// Probe 1: basic_parity
// ---------------------------------------------------------------------------

async function probeBasic(ctx) {
  const name = "basic_parity";
  const title = "基础响应与 Token 对齐";
  const weight = 15.0;
  const prompt = "Reply with exactly: pong";
  const payload = (model) => ({
    model,
    messages: [{ role: "user", content: prompt }],
    temperature: 0,
    max_tokens: 32,
  });

  const work = async (client, model) => {
    const res = await client.chat(payload(model), ctx.timeout);
    const resp = res.body;
    const usage = extractUsage(resp);
    const content = contentOf(resp);
    const calls = toolCallsOf(resp);
    const responseModel = resp.model ?? null;
    const modelOk = modelsMatch(model, String(responseModel || ""));
    const contentOk = normalizeText(content).includes("pong");
    const finishOk = finishOf(resp) === "stop";
    const usageOk = usageArithmeticOk(usage);
    const ok = Boolean(modelOk && contentOk && finishOk && usageOk && calls.length === 0);
    return sideOutcome({
      status: ok ? "pass" : "fail",
      summary: ok ? "pong 正常" : "基础响应异常",
      checks: {
        response_model: responseModel,
        model_match: modelOk,
        content: content.slice(0, 160),
        content_ok: contentOk,
        finish_reason: finishOf(resp),
        finish_ok: finishOk,
        usage,
        usage_ok: usageOk,
        has_tool_calls: calls.length > 0,
      },
      metrics: { latency_ms: round1(res.latencyMs), prompt_tokens: usage.prompt_tokens },
    });
  };

  const official = await safe(work, ctx.official, ctx.officialModel);
  const relay = await safe(work, ctx.relay, ctx.relayModel);

  const checks = [];
  if (official.status !== "error" && relay.status !== "error") {
    const ou = official.checks.usage || {};
    const ru = relay.checks.usage || {};
    addCheck(checks, "prompt_tokens 一致", ou.prompt_tokens, ru.prompt_tokens, ou.prompt_tokens !== null && ou.prompt_tokens === ru.prompt_tokens);
    addCheck(checks, "响应内容均包含 pong", official.checks.content_ok, relay.checks.content_ok, Boolean(official.checks.content_ok && relay.checks.content_ok));
    addCheck(checks, "返回模型名与请求匹配", official.checks.model_match, relay.checks.model_match, Boolean(official.checks.model_match && relay.checks.model_match));
  }
  return makeComparison(name, title, weight, official, relay, checks);
}

// ---------------------------------------------------------------------------
// Probe 2: token_scaling
// ---------------------------------------------------------------------------

const SCALING_SHORT = "Reply with exactly: ok";
const SCALING_LONG = `${SCALING_SHORT}\n\nReference text:${" apple".repeat(80)}`;
const SCALING_ZH = "请只回复：好的";

async function probeTokenScaling(ctx) {
  const name = "token_scaling";
  const title = "Token 计数缩放与隐藏提示词";
  const weight = 15.0;
  const cases = [
    ["short", SCALING_SHORT, 64, "ok"],
    ["long", SCALING_LONG, 64, "ok"],
    ["zh", SCALING_ZH, 64, "好的"],
  ];

  const work = async (client, model) => {
    const calls = {};
    let allOk = true;
    for (const [key, prompt, maxTokens, expected] of cases) {
      const res = await client.chat(
        {
          model,
          messages: [{ role: "user", content: prompt }],
          temperature: 0,
          max_tokens: maxTokens,
        },
        ctx.timeout,
      );
      const usage = extractUsage(res.body);
      const content = contentOf(res.body);
      const contentOk =
        key === "zh" ? content.includes(expected) || normalizeText(content).includes("ok") : normalizeText(content).includes(expected);
      const arithOk = usageArithmeticOk(usage);
      calls[key] = {
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: usage.completion_tokens,
        reasoning_tokens: usage.reasoning_tokens,
        content: content.slice(0, 80),
        content_ok: contentOk,
        arithmetic_ok: arithOk,
        latency_ms: round1(res.latencyMs),
      };
      allOk = allOk && contentOk && arithOk && usage.prompt_tokens !== null;
    }

    const shortPt = calls.short.prompt_tokens;
    const longPt = calls.long.prompt_tokens;
    const delta = shortPt !== null && longPt !== null ? longPt - shortPt : null;
    const deltaOk = delta !== null && delta >= 40 && delta <= 140;
    allOk = allOk && deltaOk;
    return sideOutcome({
      status: allOk ? "pass" : "fail",
      summary: `prompt_tokens short=${shortPt} long=${longPt} zh=${calls.zh.prompt_tokens}`,
      checks: { ...calls, delta, delta_ok: deltaOk },
      metrics: { delta },
    });
  };

  const official = await safe(work, ctx.official, ctx.officialModel);
  const relay = await safe(work, ctx.relay, ctx.relayModel);

  const checks = [];
  if (official.status !== "error" && relay.status !== "error") {
    for (const [key, label] of [
      ["short", "短英文 prompt_tokens"],
      ["long", "加长 prompt_tokens"],
      ["zh", "中文 prompt_tokens"],
    ]) {
      const oc = official.checks[key] || {};
      const rc = relay.checks[key] || {};
      addCheck(checks, `${label} 一致`, oc.prompt_tokens, rc.prompt_tokens, oc.prompt_tokens !== null && oc.prompt_tokens === rc.prompt_tokens);
    }
    const od = official.checks.delta;
    const rd = relay.checks.delta;
    const tol = isInt(od) ? Math.max(2, Math.trunc(Math.abs(od) * 0.05)) : 2;
    addCheck(checks, "加长文本 token 增量一致", od, rd, isInt(od) && isInt(rd) && Math.abs(od - rd) <= tol);
  }
  return makeComparison(name, title, weight, official, relay, checks);
}

// ---------------------------------------------------------------------------
// Probe 3: structured_output
// ---------------------------------------------------------------------------

const STRUCTURED_SCHEMA = {
  type: "object",
  properties: {
    ok: { type: "boolean" },
    nonce: { type: "string" },
  },
  required: ["ok", "nonce"],
  additionalProperties: false,
};
const STRUCTURED_PROMPT = 'Return JSON matching the schema with ok=true and nonce="relay-diff".';

async function callStructured(client, model, timeout) {
  const base = {
    model,
    messages: [{ role: "user", content: STRUCTURED_PROMPT }],
    temperature: 0,
    max_tokens: 128,
  };
  try {
    const res = await client.chat(
      {
        ...base,
        response_format: {
          type: "json_schema",
          json_schema: { name: "relay_diff_probe", strict: true, schema: STRUCTURED_SCHEMA },
        },
      },
      timeout,
    );
    return [res, "json_schema"];
  } catch (err) {
    if (err && [400, 404, 422].includes(err.statusCode)) {
      const res = await client.chat({ ...base, response_format: { type: "json_object" } }, timeout);
      return [res, "json_object_fallback"];
    }
    throw err;
  }
}

async function probeStructuredOutput(ctx) {
  const name = "structured_output";
  const title = "结构化输出 JSON";
  const weight = 15.0;

  const work = async (client, model) => {
    const [res, mode] = await callStructured(client, model, ctx.timeout);
    const content = contentOf(res.body);
    let parsed = null;
    try {
      parsed = JSON.parse(content.trim());
    } catch {
      parsed = null;
    }
    const jsonOk = parsed !== null && typeof parsed === "object" && !Array.isArray(parsed);
    const okField = jsonOk && parsed.ok === true;
    const nonceField = jsonOk && parsed.nonce === "relay-diff";
    const finishOk = finishOf(res.body) === "stop";
    const usage = extractUsage(res.body);
    const ok = Boolean(jsonOk && okField && nonceField && finishOk && usageArithmeticOk(usage));
    return sideOutcome({
      status: ok ? "pass" : "fail",
      summary: ok ? `JSON 合规（${mode}）` : `结构化输出异常（${mode}）`,
      checks: {
        mode,
        content: content.slice(0, 200),
        json_ok: jsonOk,
        ok_field: okField,
        nonce_field: nonceField,
        finish_reason: finishOf(res.body),
        finish_ok: finishOk,
        usage,
      },
    });
  };

  const official = await safe(work, ctx.official, ctx.officialModel);
  const relay = await safe(work, ctx.relay, ctx.relayModel);

  const checks = [];
  if (official.status !== "error" && relay.status !== "error") {
    addCheck(checks, "response_format 模式一致", official.checks.mode, relay.checks.mode, official.checks.mode === relay.checks.mode);
    addCheck(
      checks,
      "JSON 字段结果一致",
      { ok: official.checks.ok_field, nonce: official.checks.nonce_field },
      { ok: relay.checks.ok_field, nonce: relay.checks.nonce_field },
      Boolean(official.checks.ok_field && relay.checks.ok_field && official.checks.nonce_field && relay.checks.nonce_field),
    );
    const ou = official.checks.usage || {};
    const ru = relay.checks.usage || {};
    addCheck(checks, "prompt_tokens 一致", ou.prompt_tokens, ru.prompt_tokens, ou.prompt_tokens !== null && ou.prompt_tokens === ru.prompt_tokens);
  }
  return makeComparison(name, title, weight, official, relay, checks);
}

// ---------------------------------------------------------------------------
// Probe 4: single tool call
// ---------------------------------------------------------------------------

const WEATHER_TOOL = {
  type: "function",
  function: {
    name: "get_weather",
    description: "Get current weather for a city.",
    parameters: {
      type: "object",
      properties: {
        city: { type: "string" },
        unit: { type: "string", enum: ["celsius", "fahrenheit"] },
      },
      required: ["city", "unit"],
      additionalProperties: false,
    },
  },
};

const PARALLEL_TOOLS = [
  {
    type: "function",
    function: {
      name: "get_weather",
      description: "Get current weather for a city.",
      parameters: {
        type: "object",
        properties: { city: { type: "string" } },
        required: ["city"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "get_time",
      description: "Get the current local time for a city.",
      parameters: {
        type: "object",
        properties: { city: { type: "string" } },
        required: ["city"],
      },
    },
  },
];

async function probeToolCalling(ctx) {
  const name = "tool_calling";
  const title = "单工具调用";
  const weight = 10.0;
  const prompt = "What is the weather in Beijing? Use the get_weather tool with city='Beijing' and unit='celsius'.";

  const work = async (client, model) => {
    const res = await client.chat(
      {
        model,
        messages: [{ role: "user", content: prompt }],
        tools: [WEATHER_TOOL],
        tool_choice: "auto",
        temperature: 0,
        max_tokens: 256,
      },
      ctx.timeout,
    );
    const parsed = toolCallsOf(res.body).map(parseToolCall);
    const first = parsed[0] || {};
    const args = first.arguments_parsed && typeof first.arguments_parsed === "object" && !Array.isArray(first.arguments_parsed) ? first.arguments_parsed : {};
    const nameOk = first.name === "get_weather";
    const cityOk = String(args.city ?? "").toLowerCase().includes("beijing");
    const unitOk = String(args.unit ?? "").toLowerCase() === "celsius";
    const finishOk = finishOf(res.body) === "tool_calls";
    const usage = extractUsage(res.body);
    const ok = Boolean(nameOk && cityOk && unitOk && finishOk && usageArithmeticOk(usage));
    return sideOutcome({
      status: ok ? "pass" : "fail",
      summary: ok ? "get_weather(Beijing, celsius) 正常" : "工具调用异常",
      checks: {
        tool_name: first.name ?? null,
        arguments: args,
        arguments_raw: first.arguments_raw ?? null,
        name_ok: nameOk,
        city_ok: cityOk,
        unit_ok: unitOk,
        finish_reason: finishOf(res.body),
        finish_ok: finishOk,
        usage,
      },
    });
  };

  const official = await safe(work, ctx.official, ctx.officialModel);
  const relay = await safe(work, ctx.relay, ctx.relayModel);

  const checks = [];
  if (official.status !== "error" && relay.status !== "error") {
    addCheck(
      checks,
      "工具名与参数一致",
      { name: official.checks.tool_name, args: official.checks.arguments },
      { name: relay.checks.tool_name, args: relay.checks.arguments },
      official.checks.tool_name === relay.checks.tool_name &&
        canonicalEqual(official.checks.arguments, relay.checks.arguments),
    );
    const ou = official.checks.usage || {};
    const ru = relay.checks.usage || {};
    addCheck(checks, "prompt_tokens 一致", ou.prompt_tokens, ru.prompt_tokens, ou.prompt_tokens !== null && ou.prompt_tokens === ru.prompt_tokens);
  }
  return makeComparison(name, title, weight, official, relay, checks);
}

function canonicalEqual(a, b) {
  return JSON.stringify(sortKeys(a)) === JSON.stringify(sortKeys(b));
}

function sortKeys(value) {
  if (Array.isArray(value)) return value.map(sortKeys);
  if (value && typeof value === "object") {
    const out = {};
    for (const key of Object.keys(value).sort()) out[key] = sortKeys(value[key]);
    return out;
  }
  return value;
}

// ---------------------------------------------------------------------------
// Probe 5: parallel tool calls
// ---------------------------------------------------------------------------

const PARALLEL_CITIES = ["Beijing", "Shanghai", "Shenzhen", "Chengdu", "Hangzhou", "Wuhan", "Nanjing", "Xi'an"];

function parallelPrompt(city) {
  return (
    `I need two independent lookups for ${city}: the current weather and the current local time. ` +
    "Call both get_weather and get_time now in parallel in a single response."
  );
}

async function probeParallelToolCalls(ctx) {
  const name = "parallel_tool_calls";
  const title = "并行工具调用";
  const weight = 20.0;
  const nTrials = Math.max(1, Math.trunc(ctx.trials));

  const work = async (client, model) => {
    const samples = [];
    const promptTokens = [];
    let success = 0;
    for (let i = 0; i < nTrials; i += 1) {
      const city = PARALLEL_CITIES[i % PARALLEL_CITIES.length];
      const res = await client.chat(
        {
          model,
          messages: [{ role: "user", content: parallelPrompt(city) }],
          tools: PARALLEL_TOOLS,
          tool_choice: "auto",
          temperature: 0,
          max_tokens: 512,
        },
        ctx.timeout,
      );
      const parsed = toolCallsOf(res.body).map(parseToolCall);
      const names = parsed
        .map((p) => p.name)
        .filter((n) => n)
        .map(String)
        .sort();
      const twoCalls = parsed.length >= 2 && names.includes("get_weather") && names.includes("get_time");
      if (twoCalls) success += 1;
      const usage = extractUsage(res.body);
      if (usage.prompt_tokens !== null) promptTokens.push(usage.prompt_tokens);
      samples.push({
        trial: i + 1,
        city,
        two_calls: twoCalls,
        tool_calls: names,
        finish_reason: finishOf(res.body),
        prompt_tokens: usage.prompt_tokens,
        latency_ms: round1(res.latencyMs),
        content_preview: contentOf(res.body).slice(0, 80),
      });
    }
    const rate = success / nTrials;
    const ok = rate >= 0.5;
    return sideOutcome({
      status: ok ? "pass" : "fail",
      summary: `${success}/${nTrials} 次单轮返回 2 个并行工具调用`,
      checks: { trials: nTrials, two_call_trials: success, rate: Math.round(rate * 1000) / 1000, prompt_tokens: promptTokens, samples },
      metrics: { rate: Math.round(rate * 1000) / 1000 },
    });
  };

  const official = await safe(work, ctx.official, ctx.officialModel);
  const relay = await safe(work, ctx.relay, ctx.relayModel);

  const checks = [];
  if (official.status !== "error" && relay.status !== "error") {
    const orate = Number(official.checks.rate || 0);
    const rrate = Number(relay.checks.rate || 0);
    addCheck(checks, "并行调用率不低于官方（容差 34%）", orate, rrate, rrate >= orate - 0.34);
    const opts = official.checks.prompt_tokens || [];
    const rpts = relay.checks.prompt_tokens || [];
    addCheck(checks, "逐次 prompt_tokens 一致", opts, rpts, pairedTokensMatch(opts, rpts));
  }
  const note = `抽样 ${nTrials} 次，指令相同、城市轮换`;
  return makeComparison(name, title, weight, official, relay, checks, note);
}

// ---------------------------------------------------------------------------
// Probe 6: agent loop with parallel tool calls
// ---------------------------------------------------------------------------

async function probeAgentLoop(ctx) {
  const name = "agent_loop";
  const title = "Agent 多轮工具链路";
  const weight = 10.0;
  const trials = Math.max(1, Math.min(2, Math.trunc(ctx.trials)));
  const cities = ["Beijing", "Chengdu"].slice(0, trials);

  const work = async (client, model) => {
    const samples = [];
    let success = 0;
    for (const city of cities) {
      const prompt = parallelPrompt(city);
      const payload1 = {
        model,
        messages: [{ role: "user", content: prompt }],
        tools: PARALLEL_TOOLS,
        tool_choice: "auto",
        temperature: 0,
        max_tokens: 512,
      };
      const res1 = await client.chat(payload1, ctx.timeout);
      const msg = messageOf(res1.body);
      const parsed = toolCallsOf(res1.body).map(parseToolCall);
      const names = parsed
        .map((p) => p.name)
        .filter((n) => n)
        .map(String)
        .sort();
      const firstParallel = parsed.length >= 2 && names.includes("get_weather") && names.includes("get_time");
      const usage1 = extractUsage(res1.body);
      let answer = "";
      let answerOk = false;
      let step2Error = null;
      if (parsed.length) {
        const assistantMsg = {
          role: "assistant",
          content: msg.content || "",
          tool_calls: msg.tool_calls || [],
        };
        if (msg.reasoning_content) assistantMsg.reasoning_content = msg.reasoning_content;
        const messages = [{ role: "user", content: prompt }, assistantMsg];
        parsed.forEach((call, idx) => {
          let result;
          if (call.name === "get_weather") result = '{"temperature_c": 12, "condition": "sunny"}';
          else if (call.name === "get_time") result = '{"local_time": "10:30"}';
          else result = '{"ok": true}';
          messages.push({
            role: "tool",
            tool_call_id: call.id || `call_${idx}`,
            content: result,
          });
        });
        messages.push({ role: "user", content: "Now state the temperature in Celsius and the local time from the tool results." });
        try {
          const res2 = await client.chat({ model, messages, temperature: 0, max_tokens: 256 }, ctx.timeout);
          answer = contentOf(res2.body);
          answerOk = answer.includes("12") && (answer.includes("10:30") || answer.includes("10.30"));
        } catch (err) {
          step2Error = err && err.message ? err.message : String(err);
        }
      }
      const ok = Boolean(firstParallel && answerOk);
      if (ok) success += 1;
      samples.push({
        city,
        first_parallel: firstParallel,
        tool_calls: names,
        step1_prompt_tokens: usage1.prompt_tokens,
        step1_finish_reason: finishOf(res1.body),
        answer_preview: answer.slice(0, 200),
        answer_ok: answerOk,
        step2_error: step2Error,
      });
    }
    const rate = success / cities.length;
    const ok = rate >= 0.5;
    return sideOutcome({
      status: ok ? "pass" : "fail",
      summary: `${success}/${cities.length} 次完成“并行调用 → 消费工具结果”`,
      checks: { trials: cities.length, success_trials: success, rate: Math.round(rate * 1000) / 1000, samples },
      metrics: { rate: Math.round(rate * 1000) / 1000 },
    });
  };

  const official = await safe(work, ctx.official, ctx.officialModel);
  const relay = await safe(work, ctx.relay, ctx.relayModel);

  const checks = [];
  if (official.status !== "error" && relay.status !== "error") {
    const opts = (official.checks.samples || []).map((s) => s.step1_prompt_tokens);
    const rpts = (relay.checks.samples || []).map((s) => s.step1_prompt_tokens);
    addCheck(checks, "逐城市第一步 prompt_tokens 一致", opts, rpts, pairedTokensMatch(opts, rpts));
  }
  return makeComparison(name, title, weight, official, relay, checks);
}

// ---------------------------------------------------------------------------
// Probe 7: stream consistency
// ---------------------------------------------------------------------------

async function probeStreamConsistency(ctx) {
  const name = "stream_consistency";
  const title = "流式/非流式一致性";
  const weight = 10.0;
  const prompt = "Reply with exactly: relay diff stream check";
  const base = {
    messages: [{ role: "user", content: prompt }],
    temperature: 0,
    max_tokens: 96,
  };

  const work = async (client, model) => {
    const payload = { model, ...base };
    const nonStream = await client.chat(payload, ctx.timeout);
    const nonText = contentOf(nonStream.body);
    const nonFinish = finishOf(nonStream.body);
    const nonUsage = extractUsage(nonStream.body);

    let streamOptionsSupported = true;
    let stream;
    try {
      stream = await client.chatStream({ ...payload, stream_options: { include_usage: true } }, ctx.timeout);
    } catch (err) {
      if (err && [400, 422].includes(err.statusCode)) {
        streamOptionsSupported = false;
        stream = await client.chatStream(payload, ctx.timeout);
      } else {
        throw err;
      }
    }

    const streamUsage = normalizeUsage(stream.usage);
    const textMatch = normalizeText(nonText) === normalizeText(stream.text) && Boolean(nonText.trim());
    const finishMatch =
      typeof nonFinish === "string" &&
      Boolean(nonFinish) &&
      typeof stream.finishReason === "string" &&
      Boolean(stream.finishReason) &&
      stream.finishReason === nonFinish;
    const usageMatch =
      streamUsage.prompt_tokens !== null &&
      nonUsage.prompt_tokens !== null &&
      Math.abs(streamUsage.prompt_tokens - nonUsage.prompt_tokens) <= 1;
    const ok = Boolean(textMatch && finishMatch && usageMatch);
    return sideOutcome({
      status: ok ? "pass" : "fail",
      summary: ok ? "流式文本/结束原因/usage 均一致" : "流式一致性异常",
      checks: {
        non_stream_text: nonText.slice(0, 200),
        stream_text: stream.text.slice(0, 200),
        text_match: textMatch,
        non_stream_finish: nonFinish,
        stream_finish: stream.finishReason,
        finish_match: finishMatch,
        non_stream_usage: nonUsage,
        stream_usage: streamUsage,
        usage_match: usageMatch,
        stream_chunks: stream.chunks,
        stream_options_supported: streamOptionsSupported,
      },
    });
  };

  const official = await safe(work, ctx.official, ctx.officialModel);
  const relay = await safe(work, ctx.relay, ctx.relayModel);

  const checks = [];
  if (official.status !== "error" && relay.status !== "error") {
    const on = official.checks.non_stream_usage || {};
    const rn = relay.checks.non_stream_usage || {};
    addCheck(checks, "非流式 prompt_tokens 一致", on.prompt_tokens, rn.prompt_tokens, on.prompt_tokens !== null && on.prompt_tokens === rn.prompt_tokens);
    const os = official.checks.stream_usage || {};
    const rs = relay.checks.stream_usage || {};
    addCheck(checks, "流式 prompt_tokens 一致", os.prompt_tokens, rs.prompt_tokens, os.prompt_tokens !== null && os.prompt_tokens === rs.prompt_tokens);
    addCheck(
      checks,
      "stream_options 支持一致",
      official.checks.stream_options_supported,
      relay.checks.stream_options_supported,
      official.checks.stream_options_supported === relay.checks.stream_options_supported,
    );
  }
  return makeComparison(name, title, weight, official, relay, checks);
}

// ---------------------------------------------------------------------------
// Probe 8: long context needle in a haystack
// ---------------------------------------------------------------------------

async function probeLongContext(ctx) {
  const name = "long_context";
  const tiers = ctx.longContextTokens.length ? [...ctx.longContextTokens] : [32000];
  const tierLabel = tiers.map((t) => (t % 1000 === 0 ? `${t / 1000}k` : String(t))).join(", ");
  const title = `长上下文检索 (${tierLabel})`;
  const weight = 20.0;

  const work = async (client, model) => {
    const tierResults = [];
    let allOk = true;
    for (const target of tiers) {
      const [doc, question] = buildHaystack(target);
      const callTimeout = ctx.timeout ? Number(ctx.timeout) : 300;
      const res = await client.chat(
        {
          model,
          messages: [{ role: "user", content: `${doc}\n\n${question}` }],
          temperature: 0,
          max_tokens: 512,
        },
        callTimeout,
      );
      const answer = contentOf(res.body);
      const found = evaluateRecall(answer, DEFAULT_NEEDLES);
      const usage = extractUsage(res.body);
      const ok = found.length === DEFAULT_NEEDLES.length;
      allOk = allOk && ok;
      tierResults.push({
        target_tokens: target,
        estimated_input_tokens: estimateTokens(`${doc} ${question}`),
        recall: found.length,
        needles_found: found,
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: usage.completion_tokens,
        finish_reason: finishOf(res.body),
        latency_ms: round1(res.latencyMs),
        answer_preview: answer.slice(0, 200),
      });
    }
    const summary = tierResults.map((t) => `${t.target_tokens}→${t.recall}/${DEFAULT_NEEDLES.length}`).join("; ");
    return sideOutcome({
      status: allOk ? "pass" : "fail",
      summary: `needle 召回: ${summary}`,
      checks: { tiers: tierResults },
      metrics: { tiers: tierResults.length },
    });
  };

  const official = await safe(work, ctx.official, ctx.officialModel);
  const relay = await safe(work, ctx.relay, ctx.relayModel);

  const checks = [];
  if (official.status !== "error" && relay.status !== "error") {
    const otiers = official.checks.tiers || [];
    const rtiers = relay.checks.tiers || [];
    otiers.forEach((ot, i) => {
      const rt = rtiers[i] || {};
      const label = `${ot.target_tokens} tokens`;
      addCheck(checks, `${label} prompt_tokens 一致`, ot.prompt_tokens, rt.prompt_tokens, ot.prompt_tokens !== null && ot.prompt_tokens === rt.prompt_tokens);
      addCheck(
        checks,
        `${label} 召回不低于官方`,
        ot.recall,
        rt.recall,
        isInt(ot.recall) && isInt(rt.recall) && rt.recall >= ot.recall,
      );
    });
  }
  return makeComparison(name, title, weight, official, relay, checks, "needle 位于约 10%/50%/90% 位置，token 数为近似估计");
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

export const PROBES = {
  basic_parity: probeBasic,
  token_scaling: probeTokenScaling,
  structured_output: probeStructuredOutput,
  tool_calling: probeToolCalling,
  parallel_tool_calls: probeParallelToolCalls,
  agent_loop: probeAgentLoop,
  stream_consistency: probeStreamConsistency,
  long_context: probeLongContext,
};

export const PROBE_TITLES = {
  basic_parity: "基础响应与 Token 对齐",
  token_scaling: "Token 计数缩放与隐藏提示词",
  structured_output: "结构化输出 JSON",
  tool_calling: "单工具调用",
  parallel_tool_calls: "并行工具调用",
  agent_loop: "Agent 多轮工具链路",
  stream_consistency: "流式/非流式一致性",
  long_context: "长上下文检索",
};

export const PROBE_WEIGHTS = {
  basic_parity: 15.0,
  token_scaling: 15.0,
  structured_output: 15.0,
  tool_calling: 10.0,
  parallel_tool_calls: 20.0,
  agent_loop: 10.0,
  stream_consistency: 10.0,
  long_context: 20.0,
};

export const STANDARD_SUITE = [
  "basic_parity",
  "token_scaling",
  "structured_output",
  "tool_calling",
  "parallel_tool_calls",
  "agent_loop",
  "stream_consistency",
];

export const FULL_SUITE = [...STANDARD_SUITE, "long_context"];
