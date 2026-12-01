"""Tests for the Astryx Neutral HTML report generator (gemini_usage.report)."""

from __future__ import annotations

import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from gemini_usage import pricing, report, usage


class TestReport(unittest.TestCase):
    def test_build_html_renders_charts_kpis_and_tables(self) -> None:
        files = [
            usage.FileRecords(
                path="/tmp/session-1.jsonl",
                mtime=100.0,
                records=[
                    usage.MessageRecord(
                        msg_id="m1",
                        timestamp="2026-11-30T10:00:00Z",
                        model="gemini-4-carbon",
                        input_tokens=1_000_000,
                        cached_tokens=500_000,
                        output_tokens=100_000,
                        thoughts_tokens=50_000,
                    ),
                    usage.MessageRecord(
                        msg_id="m2",
                        timestamp="2026-12-01T10:00:00Z",
                        model="gemini-4-neon",
                        input_tokens=1_000_000,
                        cached_tokens=200_000,
                        output_tokens=200_000,
                        thoughts_tokens=100_000,
                    ),
                ],
            )
        ]
        summary = usage.aggregate_records(
            files, pricing.BUNDLED_PRICES, local_tz=dt.timezone.utc
        )
        data = usage.to_report_dict(
            summary,
            pricing.BUNDLED_PRICES,
            pricing.BUNDLED_PRICE_SOURCE,
            generated="2026-12-01T12:00:00",
        )
        html_out = report.build_html(data)
        self.assertIn("<!DOCTYPE html>", html_out)
        self.assertIn("Gemini CLI usage", html_out)
        self.assertIn("Daily estimated cost", html_out)
        self.assertIn("Daily tokens", html_out)
        self.assertIn('<svg class="bar-chart"', html_out)
        self.assertIn("gemini-4-carbon", html_out)
        self.assertIn("gemini-4-neon", html_out)
        self.assertIn("2026-12-01", html_out)
        self.assertIn("2026-11-30", html_out)
        self.assertIn("usage-data", html_out)

    def test_unknown_model_renders_no_price_never_zero_in_report(self) -> None:
        files = [
            usage.FileRecords(
                path="/tmp/session-u.jsonl",
                mtime=100.0,
                records=[
                    usage.MessageRecord(
                        msg_id="u1",
                        timestamp="2026-12-01T10:00:00Z",
                        model="gemini-mystery-99",
                        input_tokens=500_000,
                        cached_tokens=0,
                        output_tokens=100_000,
                        thoughts_tokens=0,
                    )
                ],
            )
        ]
        summary = usage.aggregate_records(
            files, pricing.BUNDLED_PRICES, local_tz=dt.timezone.utc
        )
        data = usage.to_report_dict(
            summary,
            pricing.BUNDLED_PRICES,
            pricing.BUNDLED_PRICE_SOURCE,
            generated="2026-12-01T12:00:00",
        )
        html_out = report.build_html(data)
        self.assertIn("gemini-mystery-99", html_out)
        self.assertIn("no price", html_out)
        # Ensure the model row displays "no price" rather than "$0.00"
        idx = html_out.index("gemini-mystery-99")
        row_end = html_out.index("</tr>", idx)
        model_row = html_out[idx:row_end]
        self.assertIn("no price", model_row)
        self.assertNotIn("$0.00", model_row)

    def test_write_report_writes_html_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "gemini-usage.html"
            summary = usage.UsageSummary(days={}, models={}, file_count=0)
            data = usage.to_report_dict(
                summary,
                pricing.BUNDLED_PRICES,
                pricing.BUNDLED_PRICE_SOURCE,
                generated="2026-12-01T12:00:00",
            )
            written = report.write_report(data, out_path)
            self.assertEqual(written, out_path)
            self.assertTrue(out_path.is_file())
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", content)
            self.assertIn("No usage data recorded.", content)

    def test_build_html_renders_per_source_breakdown(self) -> None:
        files = [
            usage.FileRecords(
                path="/tmp/session-gem.jsonl",
                mtime=100.0,
                source=usage.SOURCE_GEMINI_CLI,
                records=[
                    usage.MessageRecord(
                        msg_id="g1",
                        timestamp="2026-12-01T10:00:00Z",
                        model="gemini-4-neon",
                        input_tokens=1_000_000,
                        cached_tokens=200_000,
                        output_tokens=100_000,
                        thoughts_tokens=50_000,
                        source=usage.SOURCE_GEMINI_CLI,
                    )
                ],
            ),
            usage.FileRecords(
                path="/tmp/pi-s1.jsonl",
                mtime=110.0,
                source=usage.SOURCE_PI,
                records=[
                    usage.MessageRecord(
                        msg_id="p1",
                        timestamp="2026-12-01T11:00:00Z",
                        model="gemini-4-neon",
                        input_tokens=3930,
                        cached_tokens=1805,
                        output_tokens=44,
                        thoughts_tokens=88,
                        source=usage.SOURCE_PI,
                    )
                ],
            ),
        ]
        summary = usage.aggregate_records(
            files, pricing.BUNDLED_PRICES, local_tz=dt.timezone.utc
        )
        data = usage.to_report_dict(
            summary,
            pricing.BUNDLED_PRICES,
            pricing.BUNDLED_PRICE_SOURCE,
            generated="2026-12-01T12:00:00",
        )
        self.assertIn("sources", data)
        self.assertEqual(set(data["sources"].keys()), {usage.SOURCE_GEMINI_CLI, usage.SOURCE_PI})

        html_out = report.build_html(data)
        self.assertIn("By source", html_out)
        self.assertIn("Gemini CLI", html_out)
        self.assertIn("<code>pi</code>", html_out)
        self.assertIn("Daily estimated cost by source", html_out)


if __name__ == "__main__":
    unittest.main()
