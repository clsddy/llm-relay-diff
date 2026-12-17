"""Command line entrypoint for llm-relay-diff."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import __version__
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relay-diff",
        description="官方 API 与中转站同参数行为差分检测工具（OpenAI Chat Completions 兼容协议）",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="运行官方 vs 中转差分检测")
    run.add_argument("--preset", choices=sorted(PRESETS), help="官方端预设（目前支持 deepseek）")
    run.add_argument("--official-url", help="官方 API base URL，例如 https://api.deepseek.com/v1")
    run.add_argument("--official-model", help="官方模型名，例如 deepseek-flash")
    run.add_argument("--relay-url", required=True, help="中转站 base URL")
    run.add_argument("--relay-model", required=True, help="中转站模型名")
    run.add_argument("--official-key-env", default="OFFICIAL_API_KEY", help="官方 key 环境变量名（默认 OFFICIAL_API_KEY）")
    run.add_argument("--relay-key-env", default="RELAY_API_KEY", help="中转 key 环境变量名（默认 RELAY_API_KEY）")
    run.add_argument("--official-key-file", help="从文件读取官方 key（优先于环境变量，避免命令行暴露 key）")
    run.add_argument("--relay-key-file", help="从文件读取中转 key（优先于环境变量）")
    run.add_argument(
        "--suite",
        choices=["quick", "standard", "full"],
        default="standard",
        help="探针套件：quick / standard / full（默认 standard；full 默认开启 32k 长上下文）",
    )
    run.add_argument(
        "--trials",
        type=int,
        default=6,
        help="并行工具调用抽样次数，1-50（默认 6；每次抽样都会产生一次付费请求）",
    )
    run.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="允许用明文 http:// 发送 key（默认只允许 https；仅在本机调试时使用）",
    )
    run.add_argument("--timeout", type=float, default=180.0, help="单次请求超时秒数（默认 180）")
    run.add_argument("--retries", type=int, default=1, help="可重试错误的重试次数（默认 1）")
    run.add_argument(
        "--long-context-tokens",
        default="",
        help="开启长上下文探针并指定近似 token 档位，例如 32000 或 32000,100000（会产生额外费用）",
    )
    run.add_argument("--output", "-o", help="写入 Markdown 报告路径")
    run.add_argument("--json", dest="json_output", help="写入 JSON 报告路径")
    run.add_argument("--fail-on-mismatch", action="store_true", help="结论为 mismatch/degraded 时以退出码 2 结束")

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


def _cmd_probes() -> int:
    for name, title in PROBE_TITLES.items():
        print(f"{name:20s} {title}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    preset = PRESETS.get(args.preset or "", {})
    official_url = args.official_url or preset.get("official_url")
    official_model = args.official_model or preset.get("official_model")
    if not official_url:
        raise SystemExit("缺少 --official-url（或使用 --preset deepseek）")
    if not official_model:
        raise SystemExit("缺少 --official-model（或使用 --preset deepseek）")
    allow_insecure = bool(args.allow_insecure_http)
    _validate_url(official_url, "--official-url", allow_insecure)
    _validate_url(args.relay_url, "--relay-url", allow_insecure)

    if not 1 <= int(args.trials) <= 50:
        raise SystemExit("--trials 必须在 1 到 50 之间")
    trials = int(args.trials)
    tokens = _parse_tokens(args.long_context_tokens)
    if args.suite == "full" and not tokens:
        tokens = list(DEFAULT_LONG_CONTEXT_TOKENS)
    if tokens:
        print(
            "注意: 长上下文探针会向两个端点发送长文本（约 "
            + ", ".join(str(t) for t in tokens)
            + " tokens/次，使用 --timeout 超时），可能产生明显费用。",
            file=sys.stderr,
        )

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

    def progress(index: int, total: int, name: str) -> None:
        print(
            f"[{index}/{total}] {PROBE_TITLES.get(name, name)} ({name}) ...",
            file=sys.stderr,
            flush=True,
        )

    report = run_suite(
        ctx,
        suite=args.suite,
        progress=progress,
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

    print()
    print(render_terminal(data))

    if args.output:
        _write_text(args.output, render_markdown(data))
        print(f"\nMarkdown 报告已写入: {Path(args.output).resolve()}", file=sys.stderr)
    if args.json_output:
        _write_text(args.json_output, json.dumps(data, ensure_ascii=False, indent=2))
        print(f"JSON 报告已写入: {Path(args.json_output).resolve()}", file=sys.stderr)

    if args.fail_on_mismatch and data.get("verdict") in ("mismatch", "degraded"):
        return 2
    return 0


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
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
