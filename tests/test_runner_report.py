import json
import unittest
from dataclasses import asdict

from relaydiff.models import (
    ProbeComparison,
    RunReport,
    SideOutcome,
    mask_key,
    redact_data,
)
from relaydiff.probes import ProbeContext
from relaydiff.report import render_markdown, render_terminal
from relaydiff.runner import run_suite, select_probes


class FakeClient:
    def __init__(self, base_url):
        self.base_url = base_url


class RunnerTests(unittest.TestCase):
    def test_select_probes(self):
        self.assertEqual(
            select_probes("quick", False),
            ["basic_parity", "token_scaling", "tool_calling", "parallel_tool_calls"],
        )
        standard = select_probes("standard", False)
        self.assertNotIn("long_context", standard)
        self.assertIn("parallel_tool_calls", standard)
        with_long = select_probes("standard", True)
        self.assertIn("long_context", with_long)

    def test_run_suite_scoring_with_patched_probes(self):
        from relaydiff import runner
        from relaydiff.probes import QUICK_SUITE

        original = {name: runner.PROBES[name] for name in QUICK_SUITE}

        def fake_match(ctx):
            return ProbeComparison(
                name="basic_parity",
                title="基础",
                weight=15.0,
                official=SideOutcome(status="pass", summary="ok"),
                relay=SideOutcome(status="pass", summary="ok"),
                verdict="match",
                checks=[{"name": "x", "official": 1, "relay": 1, "match": True}],
            )

        def fake_mismatch(ctx):
            return ProbeComparison(
                name="token_scaling",
                title="token",
                weight=15.0,
                official=SideOutcome(status="pass", summary="ok"),
                relay=SideOutcome(status="pass", summary="bad"),
                verdict="mismatch",
                checks=[{"name": "x", "official": 1, "relay": 2, "match": False}],
            )

        try:
            for name in QUICK_SUITE:
                if name == "basic_parity":
                    runner.PROBES[name] = fake_match
                else:
                    runner.PROBES[name] = fake_mismatch
            ctx = ProbeContext(FakeClient("https://a/v1"), FakeClient("https://b/v1"), "a", "b", trials=2)
            report = run_suite(ctx, suite="quick")
        finally:
            runner.PROBES.update(original)

        self.assertEqual(report.verdict, "mismatch")
        self.assertEqual(report.comparable, 4)
        self.assertEqual(report.total, 4)
        self.assertEqual(report.parity_score, 25.0)

    def test_run_suite_probe_exception_becomes_probe_error(self):
        from relaydiff import runner
        from relaydiff.probes import QUICK_SUITE

        original = {name: runner.PROBES[name] for name in QUICK_SUITE}

        def boom(ctx):
            raise RuntimeError("unexpected boom")

        try:
            for name in QUICK_SUITE:
                runner.PROBES[name] = boom
            ctx = ProbeContext(FakeClient("https://a/v1"), FakeClient("https://b/v1"), "a", "b", trials=1)
            report = run_suite(ctx, suite="quick")
        finally:
            runner.PROBES.update(original)

        self.assertEqual(len(report.results), 4)
        self.assertTrue(all(r.verdict == "probe_error" for r in report.results))
        self.assertEqual(report.verdict, "incomplete")
        self.assertEqual(report.comparable, 0)
        self.assertIsNone(report.parity_score)


class ReportTests(unittest.TestCase):
    def _report_data(self):
        comparison = ProbeComparison(
            name="basic_parity",
            title="基础响应与 Token 对齐",
            weight=15.0,
            official=SideOutcome(status="pass", summary="pong 正常", checks={"card": "4111111111111111"}),
            relay=SideOutcome(status="pass", summary="pong 正常"),
            verdict="match",
            checks=[{"name": "prompt_tokens 一致", "official": 12, "relay": 12, "match": True}],
        )
        report = RunReport(
            generated_at="2026-12-17T00:00:00+00:00",
            tool_version="0.1.0",
            official={"base_url": "https://api.deepseek.com/v1", "model": "deepseek-flash", "key_masked": mask_key("sk-official-secret-1234")},
            relay={"base_url": "https://relay.example/v1", "model": "deepseek-v4.1-flash-1214", "key_masked": mask_key("sk-relay-secret-9876")},
            suite="quick",
            trials=4,
            results=[comparison],
            parity_score=100.0,
            verdict="consistent",
            verdict_label="与官方行为一致",
            comparable=1,
            total=1,
        )
        data = asdict(report)
        return redact_data(data, ["sk-official-secret-1234", "sk-relay-secret-9876"])

    def test_redaction_and_masking(self):
        data = self._report_data()
        text = json.dumps(data, ensure_ascii=False)
        self.assertNotIn("sk-official-secret-1234", text)
        self.assertNotIn("sk-relay-secret-9876", text)
        self.assertEqual(mask_key("sk-1234567890"), "sk-…90")
        self.assertEqual(mask_key("sk-12345678"), "***")
        self.assertEqual(mask_key("short"), "***")
        self.assertEqual(mask_key(None), "(none)")

    def test_redaction_covers_urls_and_query_strings(self):
        raw = "sk-very-secret-token-123456"
        payload = {
            "relay": {"base_url": f"https://relay.example/v1?api_key={raw}", "model": "m"},
            "error": f"failed calling https://api.example/v1?key={raw}",
            "nested": [{"content": f"echo {raw}"}],
        }
        redacted = redact_data(payload, [raw])
        text = json.dumps(redacted, ensure_ascii=False)
        self.assertNotIn(raw, text)
        self.assertIn("***", redacted["error"])

    def test_renderers(self):
        data = self._report_data()
        md = render_markdown(data)
        self.assertIn("LLM 中转站行为差分报告", md)
        self.assertIn("与官方行为一致", md)
        self.assertIn("基础响应与 Token 对齐", md)
        self.assertNotIn("sk-official-secret-1234", md)
        term = render_terminal(data)
        self.assertIn("LLM Relay Diff", term)
        self.assertIn("与官方行为一致", term)
        self.assertNotIn("sk-relay-secret-9876", term)

    def test_renderers_strip_terminal_escape_sequences(self):
        from relaydiff.report import sanitize_text

        evil = "\x1b]52;c;ZXZpbA==\x07\x1b[31mred\x1b[0m\x00prompt"
        cleaned = sanitize_text(evil)
        self.assertNotIn("\x1b", cleaned)
        self.assertNotIn("\x07", cleaned)
        self.assertNotIn("\x00", cleaned)
        self.assertIn("red", cleaned)
        self.assertIn("prompt", cleaned)

        data = self._report_data()
        data["results"][0]["official"]["summary"] = evil
        data["results"][0]["note"] = evil
        data["results"][0]["checks"][0]["official"] = evil
        md = render_markdown(data)
        term = render_terminal(data)
        for out in (md, term):
            self.assertNotIn("\x1b", out)
            self.assertNotIn("\x07", out)
            self.assertIn("red", out)


if __name__ == "__main__":
    unittest.main()
