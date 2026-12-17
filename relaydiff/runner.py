"""Run probe suites and aggregate a differential run report."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from . import __version__
from .models import ProbeComparison, RunReport, SideOutcome
from .probes import (
    FULL_SUITE,
    PROBE_TITLES,
    PROBE_WEIGHTS,
    PROBES,
    QUICK_SUITE,
    STANDARD_SUITE,
    ProbeContext,
)

SUITE_PROBES: dict[str, list[str]] = {
    "quick": QUICK_SUITE,
    "standard": STANDARD_SUITE,
    "full": FULL_SUITE,
}

VERDICT_LABELS = {
    "consistent": "与官方行为一致",
    "mismatch": "行为不一致",
    "degraded": "存在退化项",
    "incomplete": "证据不完整",
}


def select_probes(suite: str, include_long_context: bool) -> list[str]:
    names = list(SUITE_PROBES.get(suite, STANDARD_SUITE))
    if not include_long_context and "long_context" in names:
        names.remove("long_context")
    if include_long_context and "long_context" not in names:
        names.append("long_context")
    return names


def run_suite(
    ctx: ProbeContext,
    suite: str = "standard",
    progress: Callable[[int, int, str], None] | None = None,
    official_meta: dict[str, Any] | None = None,
    relay_meta: dict[str, Any] | None = None,
) -> RunReport:
    include_long_context = bool(ctx.long_context_tokens)
    names = select_probes(suite, include_long_context)
    results: list[ProbeComparison] = []
    total_probes = len(names)

    for idx, name in enumerate(names, start=1):
        if progress:
            progress(idx, total_probes, name)
        fn = PROBES[name]
        weight = PROBE_WEIGHTS.get(name, 10.0)
        title = PROBE_TITLES.get(name, name)

        # Recording/Replay clients need to know which probe is about to run. Keep
        # initialization failures separate from probe-body failures so a broken
        # baseline is never confused with a normal probe error or relay pass.
        pre_error: tuple[str, Exception] | None = None
        for side, client in (("official", ctx.official), ("relay", ctx.relay)):
            starter = getattr(client, "start_probe", None)
            if callable(starter):
                try:
                    starter(name)
                except Exception as exc:  # noqa: BLE001
                    pre_error = (side, exc)
                    break
        if pre_error is not None:
            side, exc = pre_error
            if side == "official":
                official = SideOutcome(
                    status="error",
                    summary=f"基线/探针初始化失败: {exc}",
                    error=str(exc),
                )
                relay = SideOutcome(status="skipped", summary="未执行")
                verdict = "baseline_error"
                note = f"官方/基线侧初始化失败，未调用中转: {exc}"
            else:
                official = SideOutcome(status="skipped", summary="未执行")
                relay = SideOutcome(
                    status="error", summary=f"中转初始化失败: {exc}", error=str(exc)
                )
                verdict = "relay_error"
                note = f"中转侧初始化失败: {exc}"
            results.append(
                ProbeComparison(
                    name=name,
                    title=title,
                    weight=weight,
                    official=official,
                    relay=relay,
                    verdict=verdict,
                    note=note,
                    checks=[],
                )
            )
            continue

        try:
            comparison = fn(ctx)
        except Exception as exc:  # noqa: BLE001
            comparison = ProbeComparison(
                name=name,
                title=title,
                weight=weight,
                official=SideOutcome(status="error", summary=f"探针异常: {exc}", error=str(exc)),
                relay=SideOutcome(status="skipped", summary="未执行"),
                verdict="probe_error",
                note=f"探针内部异常: {exc}",
                checks=[],
            )
        results.append(comparison)

    comparable = [r for r in results if r.verdict in ("match", "mismatch", "degraded")]
    match_weight = sum(r.weight for r in comparable if r.verdict == "match")
    total_weight = sum(r.weight for r in comparable)
    parity_score = round(100.0 * match_weight / total_weight, 1) if total_weight > 0 else None

    if any(r.verdict == "degraded" for r in results):
        verdict = "degraded"
    elif any(r.verdict == "mismatch" for r in results):
        verdict = "mismatch"
    elif any(
        r.verdict in ("baseline_error", "relay_error", "not_comparable", "probe_error")
        for r in results
    ):
        verdict = "incomplete"
    elif comparable and all(r.verdict == "match" for r in comparable):
        verdict = "consistent"
    else:
        verdict = "incomplete"

    official = {
        "base_url": getattr(ctx.official, "base_url", "(unknown)"),
        "model": ctx.official_model,
        "key_masked": "(redacted)",
    }
    relay = {
        "base_url": getattr(ctx.relay, "base_url", "(unknown)"),
        "model": ctx.relay_model,
        "key_masked": "(redacted)",
    }
    if official_meta:
        official.update(official_meta)
    if relay_meta:
        relay.update(relay_meta)

    return RunReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        tool_version=__version__,
        official=official,
        relay=relay,
        suite=suite,
        trials=ctx.trials,
        results=results,
        parity_score=parity_score,
        verdict=verdict,
        verdict_label=VERDICT_LABELS.get(verdict, verdict),
        comparable=len(comparable),
        total=len(results),
    )
