// Python-compatible request fingerprints.
//
// The Python side hashes `json.dumps(payload, ensure_ascii=False, sort_keys=True,
// separators=(",", ":"))` with SHA-256 and keeps the first 16 hex chars. Keeping
// this identical lets the browser validate a request against the recorded
// official baseline before trusting a comparison.

function canonical(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "null";
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (typeof value === "object") {
    // Build the string manually: sorting into a plain object would let JS
    // reorder integer-like keys, which Python's sort_keys does not.
    const keys = Object.keys(value).sort();
    return `{${keys.map((key) => `${JSON.stringify(key)}:${canonical(value[key])}`).join(",")}}`;
  }
  return "null";
}

export function canonicalJson(value) {
  return canonical(value);
}

export async function sha256Hex(text) {
  const data = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function requestFingerprint(payload) {
  return (await sha256Hex(canonicalJson(payload))).slice(0, 16);
}
