"""Terminal and Markdown renderers for a redacted report dictionary."""

from __future__ import annotations

import json
import re
from typing import Any

# Strip ANSI escape sequences (CSI, OSC including OSC 52 clipboard writes, etc.) and
# other control characters that a malicious relay could embed in model output to
# tamper with the terminal. Tab/newline/CR are normalized to spaces separately.
_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[@-Z\\-_])")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

PROBE_STATUS_LABELS = {
    "match": "一致",
    "mismatch": "不一致",
    "degraded": "退化",
    "baseline_error": "官方基线异常",
    "relay_error": "中转异常",
    "not_comparable": "不可比",
    "probe_error": "探针异常",
}


def sanitize_text(value: Any) -> str:
    """Remove terminal escape sequences and control characters from untrusted text."""
    text = str(value)
    text = _ESCAPE_RE.sub("", text)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return _CONTROL_RE.sub("", text)


def _short(value: Any, limit: int = 120) -> str:
    if isinstance(value, str):
        text = value
    elif value is None or isinstance(value, (bool, int, float)):
        text = str(value)
    else:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    text = sanitize_text(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _md_cell(value: Any, limit: int = 140) -> str:
    return _short(value, limit).replace("|", "\\|")


def render_terminal(data: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"LLM Relay Diff · 官方 vs 中转 (v{data.get('tool_version', '?')})")
    lines.append(
        f"官方: {_short(data['official'].get('base_url'), 200)} | "
        f"{_short(data['official'].get('model'), 120)} | key: {data['official'].get('key_masked', '?')}"
    )
    lines.append(
        f"中转: {_short(data['relay'].get('base_url'), 200)} | "
        f"{_short(data['relay'].get('model'), 120)} | key: {data['relay'].get('key_masked', '?')}"
    )
    score = "N/A" if data.get("parity_score") is None else f"{data['parity_score']:.0f}%"
    lines.append(
        f"套件: {data.get('suite')} | 并行抽样: {data.get('trials')} 次 | 时间: {data.get('generated_at')}"
    )
    lines.append(
        f"结论: {data.get('verdict_label')} | 一致率: {score} | 可比项: {data.get('comparable')}/{data.get('total')}"
    )
    lines.append("")
    for result in data.get("results", []):
        verdict = result.get("verdict", "")
        label = PROBE_STATUS_LABELS.get(verdict, verdict)
        lines.append(
            f"[{label}] {_short(result.get('title'), 120)} (权重 {float(result.get('weight') or 0):.0f})"
        )
        if result.get("note"):
            lines.append(f"    说明: {_short(result['note'], 300)}")
        lines.append(f"    官方: {_short(result['official'].get('summary', ''), 300)}")
        lines.append(f"    中转: {_short(result['relay'].get('summary', ''), 300)}")
        for check in result.get("checks") or []:
            mark = "OK  " if check.get("match") else "DIFF"
            lines.append(
                f"    - [{mark}] {check.get('name')}: 官方={_short(check.get('official'))} | 中转={_short(check.get('relay'))}"
            )
    lines.append("")
    lines.append("提示: 行为差分只能证明“这次抽样里行为与官方一致”，不是模型权重或版本的密码学证明。")
    return "\n".join(lines)


def render_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# LLM 中转站行为差分报告")
    lines.append("")
    score = "N/A" if data.get("parity_score") is None else f"{data['parity_score']:.1f}%"
    lines.append(f"> 结论：**{data.get('verdict_label')}** · 一致率 `{score}` · 可比项 `{data.get('comparable')}/{data.get('total')}`")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 生成时间 (UTC) | {data.get('generated_at')} |")
    lines.append(f"| 工具版本 | {data.get('tool_version')} |")
    lines.append(f"| 套件 | {data.get('suite')} |")
    lines.append(f"| 并行工具抽样次数 | {data.get('trials')} |")
    lines.append(
        f"| 官方端点 | `{_short(data['official'].get('base_url'), 200)}` · "
        f"`{_short(data['official'].get('model'), 120)}` · key `{data['official'].get('key_masked', '?')}` |"
    )
    lines.append(
        f"| 中转端点 | `{_short(data['relay'].get('base_url'), 200)}` · "
        f"`{_short(data['relay'].get('model'), 120)}` · key `{data['relay'].get('key_masked', '?')}` |"
    )
    lines.append("")
    lines.append("## 检测项总览")
    lines.append("")
    lines.append("| 检测项 | 权重 | 结论 | 官方 | 中转 | 说明 |")
    lines.append("|---|---:|---|---|---|---|")
    for result in data.get("results", []):
        verdict = result.get("verdict", "")
        label = PROBE_STATUS_LABELS.get(verdict, verdict)
        lines.append(
            "| {title} | {weight:.0f} | {label} | {off} | {rel} | {note} |".format(
                title=_md_cell(result.get("title"), 60),
                weight=float(result.get("weight") or 0),
                label=label,
                off=_md_cell(result["official"].get("summary", ""), 80),
                rel=_md_cell(result["relay"].get("summary", ""), 80),
                note=_md_cell(result.get("note", ""), 100),
            )
        )
    lines.append("")
    lines.append("## 详细证据")
    for result in data.get("results", []):
        verdict = result.get("verdict", "")
        label = PROBE_STATUS_LABELS.get(verdict, verdict)
        lines.append("")
        lines.append(
            f"### {_short(result.get('title'), 120)} (`{_short(result.get('name'), 60)}`)"
        )
        lines.append("")
        lines.append(f"- 结论：**{label}**")
        lines.append(f"- 官方：{_short(result['official'].get('summary', ''), 300)}")
        lines.append(f"- 中转：{_short(result['relay'].get('summary', ''), 300)}")
        if result.get("note"):
            lines.append(f"- 说明：{_short(result['note'], 300)}")
        checks = result.get("checks") or []
        if checks:
            lines.append("")
            lines.append("| 检查项 | 官方 | 中转 | 结果 |")
            lines.append("|---|---|---|---|")
            for check in checks:
                mark = "一致" if check.get("match") else "差异"
                lines.append(
                    f"| {_md_cell(check.get('name'), 80)} | {_md_cell(check.get('official'))} | "
                    f"{_md_cell(check.get('relay'))} | {mark} |"
                )
    lines.append("")
    lines.append("## 说明与限制")
    lines.append("")
    lines.append("- 本报告是**行为级差分**：它检查中转站与官方 API 在相同请求下的响应、token 统计、工具调用和流式行为是否一致。")
    lines.append("- 它不是模型权重的密码学证明；中转站可能只对探针请求路由到真模型。建议在不同时间多次运行，并结合真实业务流量观察。")
    lines.append("- 同一厂商不同版本的差异如果没体现在这些探针上，本工具无法区分；并行工具调用等探针只是行为信号，不是版本号的绝对证明。")
    lines.append("- 长上下文探针会产生较高 token 费用，默认关闭；只有显式开启时才会发送长文档。")
    lines.append("- 报告中的 key 只保留掩码；完整 JSON 证据里也不会写入原始 key。")
    lines.append("")
    return "\n".join(lines)
