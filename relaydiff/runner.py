"""Run probe suites and aggregate a differential run report."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from . import __version__
from .models import ProbeComparison, RunReport, SideOutcome
from .probes import (
    FULL_SUITE,
    PROBE_TITLES,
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
        try:
            # Recording/Replay clients need to know which probe is about to run.
            for client in (ctx.official, ctx.relay):
                starter = getattr(client, "start_probe", None)
                if callable(starter):
                    starter(name)
            comparison = fn(ctx)
        except Exception as exc:  # noqa: BLE001
            comparison = ProbeComparison(
                name=name,
                title=PROBE_TITLES.get(name, name),
                weight=10.0,
                official=SideOutcome(status="error", summary=f"探针异常: {exc}", error=str(exc)),
                relay=SideOutcome(status="pass", summary="未执行"),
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
