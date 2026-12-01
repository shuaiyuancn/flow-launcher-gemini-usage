"""Tests for Flow Launcher query handling and result formatting."""

from __future__ import annotations

import datetime as dt
import sys
import unittest
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from gemini_usage import pricing, queries, usage


def _sample_summary() -> usage.UsageSummary:
    # Today = 2026-12-01 (UTC)
    # Build records across today, last 7 days, earlier in month, and previous month
    records = [
        # Today: 2026-12-01 (2 sessions, 2 models)
        usage.FileRecords(
            path="/home/u/.gemini/tmp/p1/chats/session-a.jsonl",
            mtime=100.0,
            records=[
                usage.MessageRecord(
                    msg_id="m1",
                    timestamp="2026-12-01T10:00:00Z",
                    model="gemini-4-neon",
                    input_tokens=1_000_000,
                    cached_tokens=200_000,
                    output_tokens=100_000,
                    thoughts_tokens=50_000,
                ),
            ],
        ),
        usage.FileRecords(
            path="/home/u/.gemini/tmp/p2/chats/session-b.jsonl",
            mtime=110.0,
            records=[
                usage.MessageRecord(
                    msg_id="m2",
                    timestamp="2026-12-01T11:00:00Z",
                    model="gemini-4-carbon",
                    input_tokens=500_000,
                    cached_tokens=0,
                    output_tokens=100_000,
                    thoughts_tokens=0,
                ),
            ],
        ),
        # 3 days ago: 2026-11-28 (inside last 7 days, outside Dec month)
        usage.FileRecords(
            path="/home/u/.gemini/tmp/p1/chats/session-c.jsonl",
            mtime=90.0,
            records=[
                usage.MessageRecord(
                    msg_id="m3",
                    timestamp="2026-11-28T09:00:00Z",
                    model="gemini-4-carbon",
                    input_tokens=2_000_000,
                    cached_tokens=1_000_000,
                    output_tokens=200_000,
                    thoughts_tokens=0,
                ),
            ],
        ),
        # 20 days ago: 2026-11-11 (All time only)
        usage.FileRecords(
            path="/home/u/.gemini/tmp/p1/chats/session-d.jsonl",
            mtime=80.0,
            records=[
                usage.MessageRecord(
                    msg_id="m4",
                    timestamp="2026-11-11T09:00:00Z",
                    model="gemini-3.8-flash",
                    input_tokens=4_000_000,
                    cached_tokens=0,
                    output_tokens=500_000,
                    thoughts_tokens=100_000,
                ),
            ],
        ),
    ]
    return usage.aggregate_records(records, pricing.BUNDLED_PRICES, local_tz=dt.timezone.utc)


class TestQueries(unittest.TestCase):
    def _assert_valid_flow_item(self, item: dict) -> None:
        self.assertIn("Title", item)
        self.assertIn("SubTitle", item)
        self.assertEqual(item.get("IcoPath"), queries.ICO_PATH)
        self.assertIn("JsonRPCAction", item)
        self.assertIn("method", item["JsonRPCAction"])
        self.assertIn("parameters", item["JsonRPCAction"])
        self.assertIn("Preview", item)
        self.assertIn("Description", item["Preview"])

    def test_default_query_returns_four_windows_plus_open_report(self) -> None:
        summary = _sample_summary()
        rows = queries.build_query_results(
            "", summary, today=dt.date(2026, 12, 1)
        )
        self.assertEqual(len(rows), 5)
        for item in rows:
            self._assert_valid_flow_item(item)

        self.assertTrue(rows[0]["Title"].startswith("Today"))
        self.assertIn("est.", rows[0]["Title"])
        self.assertIn("tokens", rows[0]["SubTitle"])
        self.assertIn("2 calls", rows[0]["SubTitle"])
        self.assertIn("2 sessions", rows[0]["SubTitle"])
        self.assertEqual(rows[0]["JsonRPCAction"]["method"], "copy")
        self.assertTrue(rows[0]["JsonRPCAction"]["parameters"][0])
        # Preview breakdown includes uncached, cached, output, thinking, per-model, busiest day
        desc = rows[0]["Preview"]["Description"]
        self.assertIn("Uncached input", desc)
        self.assertIn("Cached", desc)
        self.assertIn("Output", desc)
        self.assertIn("Thinking", desc)
        self.assertIn("gemini-4-neon", desc)
        self.assertIn("gemini-4-carbon", desc)
        self.assertIn("Busiest day", desc)

        self.assertTrue(rows[1]["Title"].startswith("Last 7 days"))
        self.assertTrue(rows[2]["Title"].startswith("This month"))
        self.assertTrue(rows[3]["Title"].startswith("All time"))
        self.assertEqual(rows[4]["Title"], "Open full report")
        self.assertEqual(rows[4]["JsonRPCAction"]["method"], "open_report")

    def test_week_and_month_aliases(self) -> None:
        summary = _sample_summary()
        default_rows = queries.build_query_results(
            "", summary, today=dt.date(2026, 12, 1)
        )
        week_rows = queries.build_query_results(
            "week", summary, today=dt.date(2026, 12, 1)
        )
        month_rows = queries.build_query_results(
            "month", summary, today=dt.date(2026, 12, 1)
        )
        self.assertEqual(len(week_rows), 1)
        self.assertEqual(week_rows[0]["Title"], default_rows[1]["Title"])
        self.assertEqual(week_rows[0]["SubTitle"], default_rows[1]["SubTitle"])

        self.assertEqual(len(month_rows), 1)
        self.assertEqual(month_rows[0]["Title"], default_rows[2]["Title"])
        self.assertEqual(month_rows[0]["SubTitle"], default_rows[2]["SubTitle"])

    def test_models_query_and_unknown_model_no_price(self) -> None:
        files = [
            usage.FileRecords(
                path="/tmp/session-1.jsonl",
                mtime=10.0,
                records=[
                    usage.MessageRecord(
                        msg_id="k1",
                        timestamp="2026-12-01T10:00:00Z",
                        model="gemini-4-neon",
                        input_tokens=1_000_000,
                        cached_tokens=0,
                        output_tokens=100_000,
                        thoughts_tokens=0,
                    ),
                    usage.MessageRecord(
                        msg_id="u1",
                        timestamp="2026-12-01T10:05:00Z",
                        model="gemini-mystery-99",
                        input_tokens=2_000_000,
                        cached_tokens=0,
                        output_tokens=500_000,
                        thoughts_tokens=0,
                    ),
                ],
            )
        ]
        summary = usage.aggregate_records(files, pricing.BUNDLED_PRICES, local_tz=dt.timezone.utc)
        rows = queries.build_query_results("models", summary, today=dt.date(2026, 12, 1))
        self.assertEqual(len(rows), 2)
        by_model = {r["Title"].split(" ")[0]: r for r in rows}
        self.assertIn("gemini-4-neon", by_model)
        self.assertIn("$4.50 est.", by_model["gemini-4-neon"]["Title"])

        self.assertIn("gemini-mystery-99", by_model)
        unknown_row = by_model["gemini-mystery-99"]
        self.assertIn("no price", unknown_row["Title"])
        self.assertNotIn("$0", unknown_row["Title"])
        self.assertIn("2.5M tokens", unknown_row["SubTitle"])
        self.assertIn("1 call", unknown_row["SubTitle"])

    def test_day_with_only_unknown_model_shows_no_price_never_zero(self) -> None:
        files = [
            usage.FileRecords(
                path="/tmp/session-1.jsonl",
                mtime=10.0,
                records=[
                    usage.MessageRecord(
                        msg_id="u1",
                        timestamp="2026-12-01T10:05:00Z",
                        model="gemini-mystery-99",
                        input_tokens=500_000,
                        cached_tokens=0,
                        output_tokens=100_000,
                        thoughts_tokens=0,
                    ),
                ],
            )
        ]
        summary = usage.aggregate_records(files, pricing.BUNDLED_PRICES, local_tz=dt.timezone.utc)
        rows = queries.build_query_results("2026-12-01", summary, today=dt.date(2026, 12, 1))
        self.assertEqual(len(rows), 1)
        self.assertIn("no price", rows[0]["Title"])
        self.assertNotIn("$0", rows[0]["Title"])
        self.assertIn("600.0K tokens", rows[0]["SubTitle"])

    def test_days_query_newest_first_limit_31(self) -> None:
        # Create 35 distinct days
        base_date = dt.date(2026, 10, 25)
        recs = []
        for i in range(35):
            day = base_date + dt.timedelta(days=i)
            recs.append(
                usage.MessageRecord(
                    msg_id=f"d{i}",
                    timestamp=f"{day.isoformat()}T12:00:00Z",
                    model="gemini-4-neon",
                    input_tokens=100_000,
                    cached_tokens=0,
                    output_tokens=10_000,
                    thoughts_tokens=0,
                )
            )
        summary = usage.aggregate_records(
            [usage.FileRecords(path="/tmp/s.jsonl", mtime=1.0, records=recs)],
            pricing.BUNDLED_PRICES,
            local_tz=dt.timezone.utc,
        )
        rows = queries.build_query_results("days", summary, today=dt.date(2026, 12, 1))
        self.assertEqual(len(rows), 31)
        dates = [r["Title"].split(" ")[0] for r in rows]
        self.assertEqual(dates, sorted(dates, reverse=True))
        self.assertEqual(dates[0], (base_date + dt.timedelta(days=34)).isoformat())

    def test_specific_date_query(self) -> None:
        summary = _sample_summary()
        rows = queries.build_query_results(
            "2026-11-28", summary, today=dt.date(2026, 12, 1)
        )
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["Title"].startswith("2026-11-28"))
        # 2026-11-28 carbon: 1M uncached * 2.00 + 1M cached * 0.10 + 0.2M out * 10.00 = 4.10
        self.assertIn("$4.10 est.", rows[0]["Title"])

        empty_day = queries.build_query_results(
            "2026-11-29", summary, today=dt.date(2026, 12, 1)
        )
        self.assertEqual(len(empty_day), 1)
        self.assertIn("2026-11-29", empty_day[0]["Title"])
        self.assertIn("0 calls", empty_day[0]["SubTitle"])

    def test_report_query_returns_only_open_report_row(self) -> None:
        summary = _sample_summary()
        rows = queries.build_query_results("report", summary, today=dt.date(2026, 12, 1))
        self.assertEqual(len(rows), 1)
        self._assert_valid_flow_item(rows[0])
        self.assertEqual(rows[0]["JsonRPCAction"]["method"], "open_report")

    def test_no_logs_found_returns_friendly_row_with_search_pattern(self) -> None:
        empty = usage.UsageSummary(days={}, models={}, file_count=0)
        for q in ("", "models", "days", "week", "month", "2026-12-01"):
            with self.subTest(query=q):
                rows = queries.build_query_results(q, empty, today=dt.date(2026, 12, 1))
                self.assertEqual(len(rows), 1)
                self._assert_valid_flow_item(rows[0])
                combined = rows[0]["Title"] + " " + rows[0]["SubTitle"] + " " + rows[0]["Preview"]["Description"]
                self.assertIn("~/.gemini/tmp/*/chats/session-*.jsonl", combined)

    def test_refresh_result_formatting(self) -> None:
        summary = _sample_summary()
        ok_pricing = pricing.PricingResult(
            prices=pricing.BUNDLED_PRICES,
            source="https://aistudio.google.com/docs/pricing (refreshed)",
            refreshed=True,
        )
        rows = queries.build_refresh_results(summary, ok_pricing)
        self.assertGreaterEqual(len(rows), 1)
        for item in rows:
            self._assert_valid_flow_item(item)
        self.assertIn("Refreshed", rows[0]["Title"])

        err_pricing = pricing.PricingResult(
            prices=pricing.BUNDLED_PRICES,
            source=pricing.BUNDLED_PRICE_SOURCE,
            refreshed=False,
            error="fetch failed: timeout",
        )
        rows_err = queries.build_refresh_results(summary, err_pricing)
        self.assertIn("cache", rows_err[0]["Title"].lower())
        self.assertIn("timeout", rows_err[0]["Preview"]["Description"].lower())

    def test_sources_query_and_preview_source_split(self) -> None:
        files = [
            usage.FileRecords(
                path="/home/u/.gemini/tmp/p1/chats/session-a.jsonl",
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
                    ),
                ],
            ),
            usage.FileRecords(
                path="/home/u/.pi/agent/sessions/--demo--/s1.jsonl",
                mtime=110.0,
                source=usage.SOURCE_PI,
                records=[
                    usage.MessageRecord(
                        msg_id="resp-pi-1",
                        timestamp="2026-12-01T11:00:00Z",
                        model="gemini-4-neon",
                        input_tokens=500_000,
                        cached_tokens=100_000,
                        output_tokens=40_000,
                        thoughts_tokens=10_000,
                        source=usage.SOURCE_PI,
                    ),
                ],
            ),
        ]
        summary = usage.aggregate_records(files, pricing.BUNDLED_PRICES, local_tz=dt.timezone.utc)

        # `gem sources` returns one row per source with tokens, calls, and estimated cost
        src_rows = queries.build_query_results("sources", summary, today=dt.date(2026, 12, 1))
        self.assertEqual(len(src_rows), 2)
        for item in src_rows:
            self._assert_valid_flow_item(item)
            self.assertIn("est.", item["Title"])
            self.assertIn("tokens", item["SubTitle"])
            self.assertIn("call", item["SubTitle"])

        titles = [r["Title"] for r in src_rows]
        self.assertTrue(any("Gemini CLI" in t for t in titles))
        self.assertTrue(any(t.startswith("pi ") for t in titles))

        # Default stats rows still return 5 rows and preview text shows per-source split
        default_rows = queries.build_query_results("", summary, today=dt.date(2026, 12, 1))
        self.assertEqual(len(default_rows), 5)
        today_preview = default_rows[0]["Preview"]["Description"]
        self.assertIn("By source:", today_preview)
        self.assertIn("Gemini CLI", today_preview)
        self.assertIn("pi:", today_preview)

        # Model row preview also shows per-source split
        model_rows = queries.build_query_results("models", summary, today=dt.date(2026, 12, 1))
        self.assertEqual(len(model_rows), 1)
        self.assertIn("By source:", model_rows[0]["Preview"]["Description"])
        self.assertIn("Gemini CLI", model_rows[0]["Preview"]["Description"])
        self.assertIn("pi:", model_rows[0]["Preview"]["Description"])

    def test_sources_query_when_no_logs_returns_friendly_row(self) -> None:
        empty = usage.UsageSummary(days={}, models={}, file_count=0)
        rows = queries.build_query_results("sources", empty, today=dt.date(2026, 12, 1))
        self.assertEqual(len(rows), 1)
        self._assert_valid_flow_item(rows[0])
        combined = rows[0]["Title"] + " " + rows[0]["SubTitle"] + " " + rows[0]["Preview"]["Description"]
        self.assertIn("~/.pi/agent/sessions/*/*.jsonl", combined)


if __name__ == "__main__":
    unittest.main()
