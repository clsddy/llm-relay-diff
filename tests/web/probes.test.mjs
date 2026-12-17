import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { ReplayClient } from "../../web/js/client.js";
import { runProbes } from "../../web/js/runner.js";

const BASELINE_URL = new URL("../../baselines/deepseek-flash/standard-32k.json", import.meta.url);
const EXPECTED_URL = new URL("./fixtures/expected_report.json", import.meta.url);

function loadJson(url) {
  return JSON.parse(readFileSync(url, "utf8"));
}

test("JS replay of the repo baseline reproduces the Python report", async () => {
  const baseline = loadJson(BASELINE_URL);
  const expected = loadJson(EXPECTED_URL);
  const model = baseline.official.model;

  const ctx = {
    official: new ReplayClient(baseline.traces),
    relay: new ReplayClient(baseline.traces),
    officialModel: model,
    relayModel: model,
    trials: baseline.trials,
    longContextTokens: baseline.long_context_tokens || [],
    timeout: baseline.timeout ?? 180,
  };

  const report = await runProbes(baseline.probes, ctx);

  assert.equal(report.verdict, expected.verdict);
  assert.equal(report.parityScore, expected.parity_score);
  assert.equal(report.results.length, expected.results.length);

  for (let i = 0; i < expected.results.length; i += 1) {
    const got = report.results[i];
    const want = expected.results[i];
    assert.equal(got.name, want.name);
    assert.equal(got.weight, want.weight);
    assert.equal(got.verdict, want.verdict, `${want.name} verdict`);
    assert.equal(got.note, want.note, `${want.name} note`);
    assert.deepEqual(got.checks, want.checks, `${want.name} comparison checks`);
    assert.equal(got.official.status, want.official.status, `${want.name} official status`);
    assert.equal(got.official.summary, want.official.summary, `${want.name} official summary`);
    assert.equal(got.relay.status, want.relay.status, `${want.name} relay status`);
    assert.equal(got.relay.summary, want.relay.summary, `${want.name} relay summary`);
  }
});
