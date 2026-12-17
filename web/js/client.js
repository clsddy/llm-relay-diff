// OpenAI-compatible clients for the browser:
//   LiveClient   - talks to a relay endpoint with fetch (key stays in memory)
//   ReplayClient - replays the official responses recorded in a baseline file

import { requestFingerprint } from "./fingerprint.js";

export const RETRYABLE_STATUS = new Set([408, 409, 425, 429, 500, 502, 503, 504]);

export class ApiError extends Error {
  constructor(statusCode, detail, retryable = false) {
    super((statusCode ? `HTTP ${statusCode}: ` : "") + detail);
    this.name = "ApiError";
    this.statusCode = statusCode;
    this.detail = detail;
    this.retryable = Boolean(retryable);
  }
}

export function normalizeEndpoint(baseUrl) {
  const url = String(baseUrl || "").trim().replace(/\/+$/, "");
  if (!url) throw new Error("base URL 不能为空");
  if (url.endsWith("/chat/completions")) return url;
  if (url.endsWith("/v1")) return `${url}/chat/completions`;
  return `${url}/v1/chat/completions`;
}

function errorText(raw) {
  const text = String(raw || "").replace(/\s+/g, " ").trim();
  if (text) {
    try {
      const parsed = JSON.parse(text);
      const err = parsed && parsed.error;
      if (err) {
        const msg = typeof err === "string" ? err : err.message || JSON.stringify(err);
        return `${text.slice(0, 600)} (${String(msg).slice(0, 300)})`;
      }
    } catch {
      // keep the raw text
    }
    return text.slice(0, 600);
  }
  return "(empty error body)";
}

function timeoutSignal(ms) {
  if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
    return AbortSignal.timeout(ms);
  }
  // Older browsers: abort manually.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  controller.signal.addEventListener("abort", () => clearTimeout(timer), { once: true });
  return controller.signal;
}

export class LiveClient {
  constructor(baseUrl, apiKey, { timeout = 180, fetchImpl } = {}) {
    this.baseUrl = String(baseUrl || "").replace(/\/+$/, "");
    this.endpoint = normalizeEndpoint(baseUrl);
    this.apiKey = apiKey;
    this.timeout = timeout;
    this.fetchImpl = fetchImpl || globalThis.fetch.bind(globalThis);
  }

  _headers(accept) {
    return {
      Authorization: `Bearer ${this.apiKey}`,
      "Content-Type": "application/json",
      Accept: accept,
    };
  }

  async _post(payload, timeout, accept) {
    const ms = Math.max(1, Number(timeout ?? this.timeout) * 1000);
    let res;
    try {
      res = await this.fetchImpl(this.endpoint, {
        method: "POST",
        headers: this._headers(accept),
        body: JSON.stringify(payload),
        redirect: "error",
        signal: timeoutSignal(ms),
      });
    } catch (err) {
      if (err && (err.name === "AbortError" || err.name === "TimeoutError")) {
        throw new ApiError(0, "请求超时", true);
      }
      const reason = err && err.message ? err.message : String(err);
      throw new ApiError(
        0,
        `浏览器请求失败（常见原因：端点未允许 CORS、混合内容或网络不可达）: ${reason}`,
        false,
      );
    }
    if (!res.ok) {
      const raw = await res.text().catch(() => "");
      throw new ApiError(res.status, errorText(raw), RETRYABLE_STATUS.has(res.status));
    }
    return res;
  }

  async chat(payload, timeout) {
    const t0 = performance.now();
    const res = await this._post(payload, timeout, "application/json");
    const raw = await res.text();
    let data;
    try {
      data = JSON.parse(raw);
    } catch {
      throw new ApiError(res.status, `响应不是合法 JSON: ${JSON.stringify(raw.slice(0, 200))}`);
    }
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      throw new ApiError(res.status, "响应 JSON 不是对象");
    }
    if (data.error) {
      throw new ApiError(res.status, `响应包含 error: ${JSON.stringify(data.error).slice(0, 300)}`);
    }
    return { body: data, latencyMs: performance.now() - t0, status: res.status };
  }

  async chatStream(payload, timeout) {
    const bodyPayload = { ...payload, stream: true };
    const t0 = performance.now();
    const res = await this._post(bodyPayload, timeout, "text/event-stream");
    const contentType = res.headers.get("content-type") || "";
    if (contentType && !contentType.toLowerCase().includes("text/event-stream")) {
      const raw = await res.text().catch(() => "");
      let parsedError = null;
      try {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && parsed.error) {
          parsedError = String(typeof parsed.error === "string" ? parsed.error : JSON.stringify(parsed.error)).slice(0, 300);
        }
      } catch {
        parsedError = null;
      }
      if (parsedError) throw new ApiError(res.status, `流式请求返回 error: ${parsedError}`);
      throw new ApiError(
        res.status,
        `流式请求返回了非 SSE 响应 (Content-Type: ${contentType}): ${JSON.stringify(raw.replace(/\s+/g, " ").slice(0, 300))}`,
      );
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    const textParts = [];
    const reasoningParts = [];
    let finishReason = null;
    let usage = null;
    let chunks = 0;
    let buffer = "";

    const handleLine = (rawLine) => {
      const line = rawLine.trim();
      if (!line || line.startsWith(":")) return false;
      if (!line.startsWith("data:")) return false;
      const dataStr = line.slice(5).trim();
      if (dataStr === "[DONE]") return true;
      let chunk;
      try {
        chunk = JSON.parse(dataStr);
      } catch {
        return false;
      }
      if (!chunk || typeof chunk !== "object") return false;
      chunks += 1;
      if (chunk.usage && typeof chunk.usage === "object") usage = chunk.usage;
      if (chunk.error) {
        throw new ApiError(200, `流式响应包含 error: ${JSON.stringify(chunk.error).slice(0, 300)}`);
      }
      for (const choice of chunk.choices || []) {
        if (!choice || typeof choice !== "object") continue;
        if (choice.finish_reason !== null && choice.finish_reason !== undefined) {
          finishReason = choice.finish_reason;
        }
        const delta = choice.delta;
        if (!delta || typeof delta !== "object") continue;
        if (typeof delta.content === "string") textParts.push(delta.content);
        if (typeof delta.reasoning_content === "string") reasoningParts.push(delta.reasoning_content);
      }
      return false;
    };

    const result = () => ({
      text: textParts.join(""),
      reasoning: reasoningParts.join(""),
      finishReason,
      usage,
      chunks,
      latencyMs: performance.now() - t0,
    });

    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let index;
        while ((index = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, index);
          buffer = buffer.slice(index + 1);
          if (handleLine(line)) {
            await reader.cancel().catch(() => {});
            return result();
          }
        }
      }
      buffer += decoder.decode();
      if (buffer) handleLine(buffer);
    } catch (err) {
      if (err instanceof ApiError) throw err;
      if (err && (err.name === "AbortError" || err.name === "TimeoutError")) {
        throw new ApiError(0, "流式读取超时/中断", true);
      }
      throw new ApiError(0, `流式读取失败: ${err && err.message ? err.message : err}`, true);
    }
    return result();
  }
}

export class ReplayClient {
  constructor(traces) {
    this.traces = traces;
    this.baseUrl = "(baseline)";
    this._probe = null;
    this._index = 0;
  }

  begin(name) {
    const entries = this.traces ? this.traces[name] : undefined;
    if (!Array.isArray(entries) || entries.length === 0) {
      throw new ApiError(0, `基线文件缺少探针 ${name} 的响应记录`, false);
    }
    this._probe = name;
    this._index = 0;
  }

  async _next(payload, expectedKinds) {
    if (this._probe === null) throw new ApiError(0, "ReplayClient.begin() 未调用", false);
    const entries = this.traces[this._probe] || [];
    if (this._index >= entries.length) {
      throw new ApiError(
        0,
        `基线中 ${this._probe} 的响应记录已用完（探针与基线不兼容，请重新生成基线）`,
        false,
      );
    }
    const entry = entries[this._index];
    this._index += 1;
    if (!entry || typeof entry !== "object") {
      throw new ApiError(0, `基线 ${this._probe} 的记录格式非法`, false);
    }
    const fingerprint = await requestFingerprint(payload);
    if (entry.request_fingerprint !== fingerprint) {
      throw new ApiError(
        0,
        `基线 ${this._probe} 的请求指纹不匹配（探针已变化，请重新生成基线）`,
        false,
      );
    }
    if (!expectedKinds.includes(entry.kind)) {
      throw new ApiError(
        0,
        `基线 ${this._probe} 的记录类型不匹配: 期望 ${expectedKinds.join("/")}，实际 ${entry.kind}`,
        false,
      );
    }
    if (entry.kind === "chat_error" || entry.kind === "stream_error") {
      throw new ApiError(
        Number(entry.status_code) || 0,
        String(entry.message || ""),
        Boolean(entry.retryable),
      );
    }
    return entry;
  }

  async chat(payload) {
    const entry = await this._next(payload, ["chat", "chat_error"]);
    return {
      body: entry.body || {},
      latencyMs: Number(entry.latency_ms) || 0,
      status: Number(entry.status) || 200,
    };
  }

  async chatStream(payload) {
    const entry = await this._next(payload, ["stream", "stream_error"]);
    return {
      text: String(entry.text || ""),
      reasoning: String(entry.reasoning || ""),
      finishReason: entry.finish_reason ?? null,
      usage: entry.usage && typeof entry.usage === "object" ? entry.usage : null,
      chunks: Number(entry.chunks) || 0,
      latencyMs: Number(entry.latency_ms) || 0,
    };
  }
}
