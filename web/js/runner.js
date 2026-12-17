// Browser port of relaydiff/runner.py: run probes and aggregate the report.

import { PROBES, PROBE_TITLES, PROBE_WEIGHTS } from "./probes.js";

export const VERDICT_LABELS = {
  consistent: "与官方行为一致",
  mismatch: "行为不一致",
  degraded: "存在退化项",
  incomplete: "证据不完整",
};

function sideOutcome(status, summary, error = null) {
  return { status, summary, error, checks: {}, metrics: {} };
}

export async function runProbes(names, ctx, onProgress) {
  const results = [];
  const total = names.length;

  for (let index = 0; index < total; index += 1) {
    const name = names[index];
    if (onProgress) onProgress(index + 1, total, name);
    const probe = PROBES[name];
    const weight = PROBE_WEIGHTS[name] ?? 10.0;
    const title = PROBE_TITLES[name] ?? name;

    let preError = null;
    for (const [side, client] of [
      ["official", ctx.official],
      ["relay", ctx.relay],
    ]) {
      if (client && typeof client.begin === "function") {
        try {
          client.begin(name);
        } catch (err) {
          preError = { side, err };
          break;
        }
      }
    }
    if (preError) {
      const { side, err } = preError;
      const message = err && err.message ? err.message : String(err);
      let official;
      let relay;
      let verdict;
      let note;
      if (side === "official") {
        official = sideOutcome("error", `基线/探针初始化失败: ${message}`, message);
        relay = sideOutcome("skipped", "未执行");
        verdict = "baseline_error";
        note = `官方/基线侧初始化失败，未调用中转: ${message}`;
      } else {
        official = sideOutcome("skipped", "未执行");
        relay = sideOutcome("error", `中转初始化失败: ${message}`, message);
        verdict = "relay_error";
        note = `中转侧初始化失败: ${message}`;
      }
      results.push({ name, title, weight, official, relay, verdict, note, checks: [] });
      continue;
    }

    try {
      results.push(await probe(ctx));
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      results.push({
        name,
        title,
        weight,
        official: sideOutcome("error", `探针异常: ${message}`, message),
        relay: sideOutcome("skipped", "未执行"),
        verdict: "probe_error",
        note: `探针内部异常: ${message}`,
        checks: [],
      });
    }
  }

  const comparable = results.filter((r) => ["match", "mismatch", "degraded"].includes(r.verdict));
  const matchWeight = comparable.filter((r) => r.verdict === "match").reduce((sum, r) => sum + r.weight, 0);
  const totalWeight = comparable.reduce((sum, r) => sum + r.weight, 0);
  const parityScore = totalWeight > 0 ? Math.round((100.0 * matchWeight * 10) / totalWeight) / 10 : null;

  let verdict;
  if (results.some((r) => r.verdict === "degraded")) verdict = "degraded";
  else if (results.some((r) => r.verdict === "mismatch")) verdict = "mismatch";
  else if (results.some((r) => ["baseline_error", "relay_error", "not_comparable", "probe_error"].includes(r.verdict))) verdict = "incomplete";
  else if (comparable.length && comparable.every((r) => r.verdict === "match")) verdict = "consistent";
  else verdict = "incomplete";

  return {
    results,
    parityScore,
    verdict,
    verdictLabel: VERDICT_LABELS[verdict] ?? verdict,
    comparable: comparable.length,
    total: results.length,
  };
}
