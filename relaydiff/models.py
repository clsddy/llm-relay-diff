from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SideOutcome:
    """Result of running one probe against one endpoint."""

    status: str = "pass"  # pass | fail | error
    summary: str = ""
    error: str | None = None
    checks: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeComparison:
    name: str
    title: str
    weight: float
    official: SideOutcome
    relay: SideOutcome
    verdict: str
    note: str = ""
    checks: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunReport:
    generated_at: str
    tool_version: str
    official: dict[str, Any]
    relay: dict[str, Any]
    suite: str
    trials: int
    results: list[ProbeComparison]
    parity_score: float | None
    verdict: str
    verdict_label: str
    comparable: int
    total: int


def mask_key(key: str | None) -> str:
    if not key:
        return "(none)"
    if len(key) <= 8:
        return "***"
    return f"{key[:3]}…{key[-4:]}"


def redact_text(text: str, secrets: list[str] | tuple[str, ...]) -> str:
    out = str(text)
    for secret in secrets:
        if secret:
            out = out.replace(secret, "***")
    return out


def redact_data(value: Any, secrets: list[str] | tuple[str, ...]) -> Any:
    """Recursively replace API keys in every string of a report structure."""
    if isinstance(value, str):
        return redact_text(value, secrets)
    if isinstance(value, list):
        return [redact_data(v, secrets) for v in value]
    if isinstance(value, tuple):
        return [redact_data(v, secrets) for v in value]
    if isinstance(value, dict):
        return {k: redact_data(v, secrets) for k, v in value.items()}
    return value
