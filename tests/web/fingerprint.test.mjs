import test from "node:test";
import assert from "node:assert/strict";

import { canonicalJson, requestFingerprint } from "../../web/js/fingerprint.js";
import { ApiError, ReplayClient } from "../../web/js/client.js";

// Expected values generated with the Python implementation:
//   request_fingerprint(payload)
const PYTHON_CASES = [
  {
    payload: { model: "m", messages: [{ role: "user", content: "hi" }], temperature: 0, max_tokens: 32 },
    canonical: '{"max_tokens":32,"messages":[{"content":"hi","role":"user"}],"model":"m","temperature":0}',
    fingerprint: "9678dddf2033ef34",
  },
  {
    payload: { b: true, a: [null, "中文\n", 3], c: { z: 1, y: [] } },
    canonical: '{"a":[null,"中文\\n",3],"b":true,"c":{"y":[],"z":1}}',
    fingerprint: "7ad75306b7f6e018",
  },
  {
    payload: {
      messages: [{ role: "tool", tool_call_id: "call_1", content: '{"temperature_c": 12, "condition": "sunny"}' }],
    },
    canonical:
      '{"messages":[{"content":"{\\"temperature_c\\": 12, \\"condition\\": \\"sunny\\"}","role":"tool","tool_call_id":"call_1"}]}',
    fingerprint: "41266a5b06c08289",
  },
];

test("canonical JSON and fingerprints match the Python implementation", async () => {
  for (const { payload, canonical, fingerprint } of PYTHON_CASES) {
    assert.equal(canonicalJson(payload), canonical);
    assert.equal(await requestFingerprint(payload), fingerprint);
  }
});

test("replay rejects a payload whose fingerprint differs", async () => {
  const payload = { model: "m", messages: [] };
  const replay = new ReplayClient({
    basic_parity: [
      {
        kind: "chat",
        request_fingerprint: "0000000000000000",
        body: { choices: [] },
      },
    ],
  });
  replay.begin("basic_parity");
  await assert.rejects(() => replay.chat(payload), (err) => err instanceof ApiError && err.message.includes("指纹"));
});

test("replay serves a recorded 400 then the fallback response in order", async () => {
  const first = { model: "m", response_format: { type: "json_schema" } };
  const fallback = { model: "m", response_format: { type: "json_object" } };
  const { requestFingerprint } = await import("../../web/js/fingerprint.js");
  const traces = {
    structured_output: [
      {
        kind: "chat_error",
        request_fingerprint: await requestFingerprint(first),
        status_code: 400,
        message: "json_schema not supported",
        retryable: false,
      },
      {
        kind: "chat",
        request_fingerprint: await requestFingerprint(fallback),
        status: 200,
        latency_ms: 1.0,
        body: { choices: [{ message: { content: '{"ok": true}' } }] },
      },
    ],
  };
  const replay = new ReplayClient(traces);
  replay.begin("structured_output");
  await assert.rejects(() => replay.chat(first), (err) => err.statusCode === 400);
  const res = await replay.chat(fallback);
  assert.equal(res.body.choices[0].message.content, '{"ok": true}');
});

test("replay reports an exhausted trace", async () => {
  const payload = { model: "m", messages: [] };
  const { requestFingerprint } = await import("../../web/js/fingerprint.js");
  const replay = new ReplayClient({
    basic_parity: [
      { kind: "chat", request_fingerprint: await requestFingerprint(payload), body: {} },
    ],
  });
  replay.begin("basic_parity");
  await replay.chat(payload);
  await assert.rejects(() => replay.chat(payload), (err) => err instanceof ApiError && err.message.includes("用完"));
});

test("replay reports a missing probe", () => {
  const replay = new ReplayClient({ basic_parity: [] });
  assert.throws(() => replay.begin("basic_parity"), (err) => err instanceof ApiError);
  assert.throws(() => replay.begin("token_scaling"), (err) => err instanceof ApiError);
});
