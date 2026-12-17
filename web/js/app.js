// UI wiring for the static GitHub Pages build.
//
// Everything runs in the browser: the relay is called directly with fetch,
// the official side is replayed from the committed baseline file, and the API
// key lives only in this module's memory.

import { LiveClient, ReplayClient } from "./client.js";
import { PROBE_TITLES, PROBE_WEIGHTS, STANDARD_SUITE } from "./probes.js";
import { runProbes, VERDICT_LABELS } from "./runner.js";

const $ = (id) => document.getElementById(id);
const inWebSubdir = /\/web(\/|$)/.test(location.pathname);
const ROOT = inWebSubdir ? "../" : "";
const DEFAULT_BASELINE = "baselines/deepseek-flash/standard-32k.json";

const PROBE_VERDICT_LABELS = {
  match: "一致",
  mismatch: "不一致",
  degraded: "退化",
  baseline_error: "基线错误",
  relay_error: "中转错误",
  probe_error: "探针异常",
  not_comparable: "不可比",
};

const state = {
  baseline: null,
  baselinePath: null,
  key: "",
  lastRun: null,
};

// ---------------------------------------------------------------------------
// Small DOM / text helpers
// ---------------------------------------------------------------------------

function sanitize(text) {
  return String(text ?? "")
    .replace(/\u001b\[[0-9;]*[A-Za-z]/g, "")
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, " ");
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else if (value !== undefined && value !== null) node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function formatValue(value) {
  let text;
  if (typeof value === "string") text = value;
  else {
    try {
      text = JSON.stringify(value);
    } catch {
      text = String(value);
    }
  }
  text = sanitize(text);
  return text.length > 260 ? `${text.slice(0, 260)}…` : text;
}

function setStatus(text) {
  $("status").textContent = sanitize(text);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

// ---------------------------------------------------------------------------
// Baseline loading
// ---------------------------------------------------------------------------

function baselineLabel(item) {
  const parts = [];
  if (item.model) parts.push(item.model);
  if (item.suite) parts.push(item.suite);
  if (Array.isArray(item.long_context_tokens) && item.long_context_tokens.length) {
    parts.push(`${item.long_context_tokens.join("/")} tokens`);
  }
  if (item.generated_at) parts.push(String(item.generated_at).slice(0, 10));
  return parts.length ? parts.join(" · ") : item.path;
}

async function loadBaselineIndex() {
  let items = null;
  try {
    const res = await fetch(`${ROOT}baselines/index.json`, { cache: "no-store" });
    if (res.ok) items = await res.json();
  } catch {
    items = null;
  }
  if (!Array.isArray(items) || !items.length) {
    items = [{ path: DEFAULT_BASELINE }];
  }
  const select = $("baseline-select");
  select.replaceChildren();
  for (const item of items) {
    if (!item || typeof item.path !== "string") continue;
    select.append(el("option", { value: item.path, text: baselineLabel(item) }));
  }
  await loadBaseline(select.value);
}

async function loadBaseline(path) {
  $("baseline-info").textContent = `加载 ${path} …`;
  try {
    const res = await fetch(`${ROOT}${path}`, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.kind !== "llm-relay-diff-baseline") throw new Error("不是 llm-relay-diff 基线文件");
    if (data.schema_version !== 1) throw new Error(`不支持的基线版本 ${data.schema_version}`);
    if (!data.official || !data.official.model) throw new Error("基线缺少 official.model");
    if (!data.traces || typeof data.traces !== "object") throw new Error("基线缺少 traces");
    state.baseline = data;
    state.baselinePath = path;
    renderBaselineInfo();
    renderProbeList();
  } catch (err) {
    state.baseline = null;
    $("baseline-info").textContent = `基线加载失败: ${sanitize(err.message || err)}`;
    $("probe-list").replaceChildren();
  }
}

function renderBaselineInfo() {
  const b = state.baseline;
  if (!b) return;
  const tokens = Array.isArray(b.long_context_tokens) && b.long_context_tokens.length ? b.long_context_tokens.join("/") : "无";
  $("baseline-info").textContent =
    `${b.official.base_url || ""} · ${b.official.model} · suite=${b.suite} · trials=${b.trials} · ` +
    `长上下文档位=${tokens} · 录制于 ${b.generated_at || "未知"} · 工具版本 ${b.tool_version || "未知"}`;
}

function renderProbeList() {
  const b = state.baseline;
  const container = $("probe-list");
  container.replaceChildren();
  if (!b) return;
  const names = Array.isArray(b.probes) && b.probes.length ? b.probes : Object.keys(b.traces);
  for (const name of names) {
    if (!PROBE_TITLES[name]) continue;
    const checked = STANDARD_SUITE.includes(name);
    const input = el("input", {
      type: "checkbox",
      value: name,
      checked: checked ? "" : null,
      onchange: updateLongContextWarning,
    });
    if (!checked) input.checked = false;
    const meta =
      name === "long_context"
        ? `权重 ${PROBE_WEIGHTS[name]} · 档位 ${(b.long_context_tokens || []).join("/") || "32k"} · 费用较高`
        : `权重 ${PROBE_WEIGHTS[name]}`;
    container.append(
      el(
        "label",
        { class: "probe-item" },
        input,
        el("span", {}, PROBE_TITLES[name], el("span", { class: "meta", text: meta })),
      ),
    );
  }
  const trials = $("trials");
  trials.max = String(b.trials);
  trials.value = String(b.trials);
  updateLongContextWarning();
}

function updateLongContextWarning() {
  const checked = [...document.querySelectorAll("#probe-list input:checked")].some((i) => i.value === "long_context");
  $("long-context-warning").classList.toggle("hidden", !checked);
}

// ---------------------------------------------------------------------------
// Running the comparison
// ---------------------------------------------------------------------------

function validateRelayUrl(url) {
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    throw new Error("Base URL 不是合法地址");
  }
  if (parsed.protocol === "https:") return;
  if (parsed.protocol === "http:" && ["localhost", "127.0.0.1", "[::1]"].includes(parsed.hostname)) return;
  throw new Error("页面是 HTTPS，只能请求 https:// 端点（本机调试时允许 http://localhost）");
}

function selectedProbes() {
  return [...document.querySelectorAll("#probe-list input:checked")].map((i) => i.value);
}

async function runComparison() {
  const baseline = state.baseline;
  if (!baseline) {
    setStatus("请先加载官方基线");
    return;
  }
  const names = selectedProbes();
  if (!names.length) {
    setStatus("至少选择一个探针");
    return;
  }
  const url = $("relay-url").value.trim();
  const model = $("relay-model").value.trim();
  try {
    validateRelayUrl(url);
  } catch (err) {
    setStatus(err.message);
    return;
  }
  if (!model) {
    setStatus("请填写模型名");
    return;
  }
  if (!state.key) {
    setStatus("请填写 API Key（只保存在本页内存）");
    return;
  }
  if (names.includes("long_context") && !(baseline.long_context_tokens || []).length) {
    setStatus("该基线没有长上下文记录，无法比较长上下文探针");
    return;
  }

  const timeout = clamp(Number($("timeout").value) || 300, 5, 600);
  const trials = clamp(Number($("trials").value) || 1, 1, Number(baseline.trials) || 1);
  const ctx = {
    official: new ReplayClient(baseline.traces),
    relay: new LiveClient(url, state.key, { timeout }),
    officialModel: baseline.official.model,
    relayModel: model,
    trials,
    longContextTokens: baseline.long_context_tokens || [],
    timeout,
  };

  const runButton = $("run");
  runButton.disabled = true;
  $("download").disabled = true;
  try {
    const report = await runProbes(names, ctx, (index, total, name) => {
      setStatus(`[${index}/${total}] ${PROBE_TITLES[name] || name} …`);
    });
    state.lastRun = { report, relay: { base_url: url, model }, trials, timeout, names };
    renderReport(report, state.lastRun);
    $("download").disabled = false;
    setStatus(`完成：${report.verdictLabel}`);
  } catch (err) {
    setStatus(`运行失败: ${err.message || err}`);
  } finally {
    runButton.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function badge(text, kind) {
  return el("span", { class: `badge ${kind}`, text });
}

function renderSides(result, run) {
  const row = el("div", { class: "sides" });
  row.append(
    el(
      "div",
      { class: "side" },
      el("strong", { text: "官方基线" }),
      ` · ${result.official.status} · ${sanitize(result.official.summary)}`,
      result.official.error ? el("div", { text: sanitize(result.official.error) }) : null,
    ),
    el(
      "div",
      { class: "side" },
      el("strong", { text: `中转 ${run.relay.model}` }),
      ` · ${result.relay.status} · ${sanitize(result.relay.summary)}`,
      result.relay.error ? el("div", { text: sanitize(result.relay.error) }) : null,
    ),
  );
  return row;
}

function renderChecks(checks) {
  if (!checks.length) return null;
  const tbody = el("tbody");
  for (const check of checks) {
    tbody.append(
      el(
        "tr",
        { class: check.match ? "good" : "bad" },
        el("td", { text: sanitize(check.name) }),
        el("td", { class: "value", text: formatValue(check.official) }),
        el("td", { class: "value", text: formatValue(check.relay) }),
        el("td", { class: "result", text: check.match ? "一致" : "不一致" }),
      ),
    );
  }
  return el(
    "table",
    { class: "checks" },
    el("thead", {}, el("tr", {}, el("th", { text: "检查项" }), el("th", { text: "官方" }), el("th", { text: "中转" }), el("th", { text: "结果" }))),
    tbody,
  );
}

function renderReport(report, run) {
  const container = $("report");
  container.replaceChildren();
  container.append(
    el(
      "div",
      { class: "summary" },
      badge(report.verdictLabel, report.verdict),
      el("span", {
        class: "score",
        text: `一致率 ${report.parityScore ?? "—"}% · 可比项 ${report.comparable}/${report.total} · 抽样 ${run.trials} 次`,
      }),
    ),
  );
  for (const result of report.results) {
    container.append(
      el(
        "article",
        { class: "probe-card" },
        el("h3", {}, result.title, badge(PROBE_VERDICT_LABELS[result.verdict] || result.verdict, result.verdict)),
        renderSides(result, run),
        result.note ? el("p", { class: "note", text: sanitize(result.note) }) : null,
        renderChecks(result.checks),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Report download
// ---------------------------------------------------------------------------

function downloadReport() {
  const run = state.lastRun;
  const baseline = state.baseline;
  if (!run || !baseline) return;
  const report = run.report;
  const data = {
    generated_at: new Date().toISOString(),
    tool_version: "web",
    official: {
      base_url: baseline.official.base_url,
      model: baseline.official.model,
      baseline_generated_at: baseline.generated_at,
      baseline_tool_version: baseline.tool_version,
      baseline_file: state.baselinePath,
    },
    relay: { base_url: run.relay.base_url, model: run.relay.model },
    suite: "web-custom",
    trials: run.trials,
    probes: run.names,
    results: report.results,
    parity_score: report.parityScore,
    verdict: report.verdict,
    verdict_label: report.verdictLabel,
    comparable: report.comparable,
    total: report.total,
  };
  const blob = new Blob([`${JSON.stringify(data, null, 2)}\n`], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = el("a", { href: url, download: `relay-diff-web-${Date.now()}.json` });
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

function bindEvents() {
  $("relay-key").addEventListener("input", (event) => {
    state.key = event.target.value;
  });
  $("clear-key").addEventListener("click", () => {
    state.key = "";
    $("relay-key").value = "";
  });
  $("baseline-select").addEventListener("change", (event) => loadBaseline(event.target.value));
  $("run").addEventListener("click", runComparison);
  $("download").addEventListener("click", downloadReport);
}

bindEvents();
loadBaselineIndex();
