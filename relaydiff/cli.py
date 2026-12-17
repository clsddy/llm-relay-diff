"""Command line entrypoint for llm-relay-diff."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import __version__
from .baseline import (
    DisabledClient,
    RecordingClient,
    ReplayClient,
    build_baseline_file,
    load_baseline_file,
)
from .client import ChatClient
from .models import mask_key, redact_data
from .probes import PROBE_TITLES, ProbeContext
from .report import render_markdown, render_terminal
from .runner import run_suite

PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {
        "official_url": "https://api.deepseek.com/v1",
        "official_model": "deepseek-flash",
    },
}

DEFAULT_LONG_CONTEXT_TOKENS = [32000]


def _add_official_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", choices=sorted(PRESETS), help="官方端预设（目前支持 deepseek）")
    p.add_argument("--official-url", help="官方 API base URL，例如 https://api.deepseek.com/v1")
    p.add_argument("--official-model", help="官方模型名，例如 deepseek-flash")
    p.add_argument("--official-key-env", default="OFFICIAL_API_KEY", help="官方 key 环境变量名（默认 OFFICIAL_API_KEY）")
    p.add_argument("--official-key-file", help="从文件读取官方 key（优先于环境变量，避免命令行暴露 key）")
    p.add_argument(
        "--suite",
        choices=["quick", "standard", "full"],
        default="standard",
        help="探针套件：quick / standard / full（默认 standard；full 默认开启 32k 长上下文）",
    )
    p.add_argument(
        "--trials",
        type=int,
        default=6,
        help="并行工具调用抽样次数，1-50（默认 6；每次抽样都会产生一次付费请求）",
    )
    p.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="允许用明文 http:// 发送 key（默认只允许 https；仅在本机调试时使用）",
    )
    p.add_argument("--timeout", type=float, default=180.0, help="单次请求超时秒数（默认 180）")
    p.add_argument("--retries", type=int, default=1, help="可重试错误的重试次数（默认 1）")
    p.add_argument(
        "--long-context-tokens",
        default="",
        help="开启长上下文探针并指定近似 token 档位，例如 32000 或 32000,100000（会产生额外费用）",
    )


def _add_relay_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--relay-url", required=True, help="中转站 base URL")
    p.add_argument("--relay-model", required=True, help="中转站模型名")
    p.add_argument("--relay-key-env", default="RELAY_API_KEY", help="中转 key 环境变量名（默认 RELAY_API_KEY）")
    p.add_argument("--relay-key-file", help="从文件读取中转 key（优先于环境变量）")


def _add_report_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--output", "-o", help="写入 Markdown 报告路径")
    p.add_argument("--json", dest="json_output", help="写入 JSON 报告路径")
    p.add_argument("--fail-on-mismatch", action="store_true", help="结论为 mismatch/degraded 时以退出码 2 结束")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relay-diff",
        description="官方 API 与中转站同参数行为差分检测工具（OpenAI Chat Completions 兼容协议）",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="运行官方 vs 中转差分检测（实时调用两端）")
    _add_official_args(run)
    _add_relay_args(run)
    _add_report_args(run)

    baseline = sub.add_parser(
        "baseline", help="只调用官方 API，录制可提交到仓库的官方基线 JSON"
    )
    _add_official_args(baseline)
    baseline.add_argument(
        "--baseline-out",
        default="",
        help="基线 JSON 输出路径（默认 baselines/<模型>/<suite>[-<档位>].json）",
    )

    compare = sub.add_parser(
        "compare", help="只调用中转 API，与仓库里已保存的官方基线文件做对比"
    )
    compare.add_argument(
        "--baseline",
        required=True,
        help="官方基线 JSON 路径，例如 baselines/deepseek-flash/standard-32k.json",
    )
    _add_relay_args(compare)
    compare.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="允许用明文 http:// 发送 key（默认只允许 https；仅在本机调试时使用）",
    )
    compare.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="单次请求超时秒数（默认沿用基线文件记录的 timeout）",
    )
    compare.add_argument(
        "--retries",
        type=int,
        default=None,
        help="可重试错误的重试次数（默认沿用基线文件记录）",
    )
    _add_report_args(compare)

    probes = sub.add_parser("probes", help="列出可用探针")
    probes.set_defaults(command="probes")
    return parser


def _parse_tokens(raw: str) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for part in raw.split(","):
        token = part.strip().lower().replace("_", "")
        if not token:
            continue
        multiplier = 1
        if token.endswith("k"):
            multiplier = 1000
            token = token[:-1]
        try:
            value = int(float(token) * multiplier)
        except ValueError as exc:
            raise SystemExit(f"--long-context-tokens 无法解析: {part!r}") from exc
        if value < 200:
            raise SystemExit("--long-context-tokens 每档至少 200")
        out.append(value)
    return out


def _validate_url(url: str, label: str, allow_insecure: bool = False) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise SystemExit(f"{label} 不是合法的 http(s) 地址: {url!r}")
    if parsed.scheme == "http" and not allow_insecure:
        raise SystemExit(
            f"{label} 使用了明文 http，会以明文发送 API key；请改用 https，"
            "或确认只是本机调试后加 --allow-insecure-http"
        )
    return url


def _resolve_key(file_path: str | None, env_name: str, label: str) -> str:
    if file_path:
        try:
            key = Path(file_path).read_text(encoding="utf-8-sig").strip()
        except OSError as exc:
            raise SystemExit(f"无法读取{label} key 文件: {exc}") from exc
    else:
        key = os.environ.get(env_name, "").strip()
    if not key:
        raise SystemExit(f"缺少{label} key：请设置环境变量 {env_name}，或使用对应的 --key-file 参数")
    return key


def _write_text(path: str, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _resolve_official(args: argparse.Namespace) -> tuple[str, str, int, list[int]]:
    preset = PRESETS.get(args.preset or "", {})
    official_url = args.official_url or preset.get("official_url")
    official_model = args.official_model or preset.get("official_model")
    if not official_url:
        raise SystemExit("缺少 --official-url（或使用 --preset deepseek）")
    if not official_model:
        raise SystemExit("缺少 --official-model（或使用 --preset deepseek）")
    _validate_url(official_url, "--official-url", bool(args.allow_insecure_http))
    if args.timeout <= 0:
        raise SystemExit("--timeout 必须大于 0")
    if not 1 <= int(args.trials) <= 50:
        raise SystemExit("--trials 必须在 1 到 50 之间")
    trials = int(args.trials)
    tokens = _parse_tokens(args.long_context_tokens)
    if args.suite == "full" and not tokens:
        tokens = list(DEFAULT_LONG_CONTEXT_TOKENS)
    return official_url, official_model, trials, tokens


def _warn_long_context(tokens: list[int], endpoints: str = "两端") -> None:
    if not tokens:
        return
    print(
        f"注意: 长上下文探针会向{endpoints}发送长文本（约 "
        + ", ".join(str(t) for t in tokens)
        + " tokens/次，使用 --timeout 超时），可能产生明显费用。",
        file=sys.stderr,
    )


def _progress(index: int, total: int, name: str) -> None:
    print(
        f"[{index}/{total}] {PROBE_TITLES.get(name, name)} ({name}) ...",
        file=sys.stderr,
        flush=True,
    )


def _emit_report(args: argparse.Namespace, data: dict[str, Any]) -> int:
    print()
    print(render_terminal(data))

    output = getattr(args, "output", "")
    json_output = getattr(args, "json_output", "")
    if output:
        _write_text(output, render_markdown(data))
        print(f"\nMarkdown 报告已写入: {Path(output).resolve()}", file=sys.stderr)
    if json_output:
        _write_text(json_output, json.dumps(data, ensure_ascii=False, indent=2))
        print(f"JSON 报告已写入: {Path(json_output).resolve()}", file=sys.stderr)

    if getattr(args, "fail_on_mismatch", False) and data.get("verdict") in ("mismatch", "degraded"):
        return 2
    return 0


def _safe_path_part(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-.")
    return cleaned or "model"


def _default_baseline_path(model: str, suite: str, tokens: list[int]) -> str:
    suffix = ""
    if tokens:
        labels = [f"{t // 1000}k" if t % 1000 == 0 else str(t) for t in tokens]
        suffix = "-" + "-".join(labels)
    return str(Path("baselines") / _safe_path_part(model) / f"{suite}{suffix}.json")


def _cmd_probes() -> int:
    for name, title in PROBE_TITLES.items():
        print(f"{name:20s} {title}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    official_url, official_model, trials, tokens = _resolve_official(args)
    _validate_url(args.relay_url, "--relay-url", bool(args.allow_insecure_http))
    _warn_long_context(tokens)

    official_key = _resolve_key(args.official_key_file, args.official_key_env, "官方")
    relay_key = _resolve_key(args.relay_key_file, args.relay_key_env, "中转")

    official_client = ChatClient(
        official_url, official_key, timeout=args.timeout, retries=args.retries
    )
    relay_client = ChatClient(
        args.relay_url, relay_key, timeout=args.timeout, retries=args.retries
    )
    ctx = ProbeContext(
        official=official_client,
        relay=relay_client,
        official_model=official_model,
        relay_model=args.relay_model,
        trials=trials,
        long_context_tokens=tokens,
        timeout=args.timeout,
    )
    report = run_suite(
        ctx,
        suite=args.suite,
        progress=_progress,
        official_meta={
            "base_url": official_url,
            "model": official_model,
            "key_masked": mask_key(official_key),
        },
        relay_meta={
            "base_url": args.relay_url,
            "model": args.relay_model,
            "key_masked": mask_key(relay_key),
        },
    )
    data: dict[str, Any] = asdict(report)
    data = redact_data(data, [official_key, relay_key])
    return _emit_report(args, data)


def _cmd_baseline(args: argparse.Namespace) -> int:
    official_url, official_model, trials, tokens = _resolve_official(args)
    _warn_long_context(tokens, "官方端点")
    official_key = _resolve_key(args.official_key_file, args.official_key_env, "官方")

    inner = ChatClient(official_url, official_key, timeout=args.timeout, retries=args.retries)
    recorder = RecordingClient(inner)
    ctx = ProbeContext(
        official=recorder,
        relay=DisabledClient(),
        official_model=official_model,
        relay_model="(baseline)",
        trials=trials,
        long_context_tokens=tokens,
        timeout=args.timeout,
    )
    report = run_suite(
        ctx,
        suite=args.suite,
        progress=_progress,
        official_meta={
            "base_url": official_url,
            "model": official_model,
            "key_masked": "(redacted)",
        },
        relay_meta={"base_url": "(baseline-mode)", "model": "(none)", "key_masked": "(none)"},
    )

    failed = [r for r in report.results if r.official.status != "pass"]
    if failed:
        print("官方基线录制失败，以下探针未通过，未写入基线文件：", file=sys.stderr)
        for item in failed:
            print(f"  - {item.name}: {item.official.summary}", file=sys.stderr)
        return 1

    traces = recorder.export()
    expected_probes = [r.name for r in report.results]
    missing = [name for name in expected_probes if not traces.get(name)]
    if missing:
        print(f"官方基线录制不完整，缺少响应记录: {', '.join(missing)}", file=sys.stderr)
        return 1

    # Deliberately omit any key material (even a partial mask) from public baselines.
    document = build_baseline_file(
        traces=traces,
        official_meta={
            "base_url": official_url,
            "model": official_model,
        },
        suite=args.suite,
        trials=trials,
        long_context_tokens=tokens,
        timeout=args.timeout,
        retries=args.retries,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        tool_version=__version__,
    )
    document = redact_data(document, [official_key])

    out = args.baseline_out or _default_baseline_path(official_model, args.suite, tokens)
    _write_text(out, json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    count = sum(len(v) for v in traces.values())
    print(f"官方基线已写入: {Path(out).resolve()}")
    print(f"探针: {', '.join(document['probes'])} | 响应记录: {count} 条")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        baseline = load_baseline_file(args.baseline)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    _validate_url(args.relay_url, "--relay-url", bool(args.allow_insecure_http))
    try:
        timeout = float(
            args.timeout
            if args.timeout is not None
            else (baseline.get("timeout") if baseline.get("timeout") is not None else 180.0)
        )
        retries = int(
            args.retries
            if args.retries is not None
            else (baseline.get("retries") if baseline.get("retries") is not None else 1)
        )
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"基线文件中的 timeout/retries 非法: {exc}") from exc
    if args.timeout is not None and args.timeout <= 0:
        raise SystemExit("--timeout 必须大于 0")
    if not 0 <= retries <= 10:
        raise SystemExit("重试次数必须在 0 到 10 之间")

    tokens = list(baseline.get("long_context_tokens") or [])
    suite = str(baseline["suite"])
    trials = int(baseline["trials"])
    baseline_tool_version = baseline.get("tool_version")
    print(
        f"使用基线: {Path(args.baseline).resolve()} | suite={suite} | trials={trials} | "
        f"long_context_tokens={tokens or '无'} | timeout={timeout:g}s | retries={retries}",
        file=sys.stderr,
    )
    if baseline_tool_version and baseline_tool_version != __version__:
        print(
            f"警告: 基线由 relay-diff {baseline_tool_version} 生成，当前版本是 {__version__}；"
            "如果请求指纹不匹配，请重新生成基线。",
            file=sys.stderr,
        )
    _warn_long_context(tokens, "中转端点")

    relay_key = _resolve_key(args.relay_key_file, args.relay_key_env, "中转")
    relay_client = ChatClient(args.relay_url, relay_key, timeout=timeout, retries=retries)

    official = baseline["official"]
    official_model = str(official.get("model") or "")
    replay = ReplayClient(baseline["traces"])
    ctx = ProbeContext(
        official=replay,
        relay=relay_client,
        official_model=official_model,
        relay_model=args.relay_model,
        trials=trials,
        long_context_tokens=tokens,
        timeout=timeout,
    )
    report = run_suite(
        ctx,
        suite=suite,
        progress=_progress,
        official_meta={
            "base_url": official.get("base_url", ""),
            "model": official_model,
            "key_masked": "(redacted)",
            "baseline_generated_at": baseline.get("generated_at"),
            "baseline_tool_version": baseline_tool_version,
            "baseline_file": str(Path(args.baseline).resolve()),
        },
        relay_meta={
            "base_url": args.relay_url,
            "model": args.relay_model,
            "key_masked": mask_key(relay_key),
        },
    )
    data: dict[str, Any] = asdict(report)
    data = redact_data(data, [relay_key])
    return _emit_report(args, data)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "probes":
        return _cmd_probes()
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "baseline":
        return _cmd_baseline(args)
    if args.command == "compare":
        return _cmd_compare(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
