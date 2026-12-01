"""Tests for JSONL log parsing, local-day aggregation, cost maths, and caching."""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from gemini_usage import cache, pricing, usage


def _write_jsonl(path: Path, lines: list[str | dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = [
        line if isinstance(line, str) else json.dumps(line)
        for line in lines
    ]
    nl = chr(10)
    path.write_text(nl.join(rendered) + nl, encoding="utf-8")


class TestParsing(unittest.TestCase):
    def test_parse_skips_malformed_nondict_non_gemini_missing_tokens_and_prefilters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "session-1.jsonl"
            _write_jsonl(
                p,
                [
                    "not valid json at all {broken",
                    '{"type":"gemini","id":"bad-json","tokens":{',
                    "[1, 2, 3]",
                    '"just a string with tokens"',
                    "42",
                    "null",
                    # Line without substring "tokens" must be skipped before json parsing
                    '{"type":"gemini","id":"no-tok-sub","timestamp":"2026-12-01T10:00:00Z","model":"gemini-4-neon"}',
                    # Has "tokens" substring in text, but tokens field missing
                    '{"type":"gemini","id":"missing-tok","timestamp":"2026-12-01T10:00:00Z","model":"gemini-4-neon","text":"has tokens word"}',
                    # tokens is not a dict
                    '{"type":"gemini","id":"bad-tok","timestamp":"2026-12-01T10:00:00Z","model":"gemini-4-neon","tokens":123}',
                    # type != gemini
                    {
                        "type": "user",
                        "id": "u1",
                        "timestamp": "2026-12-01T10:00:00Z",
                        "model": "gemini-4-neon",
                        "tokens": {"input": 100, "output": 10, "cached": 0, "thoughts": 0},
                    },
                    # Valid record
                    {
                        "type": "gemini",
                        "id": "g1",
                        "timestamp": "2026-12-01T10:01:00Z",
                        "model": "gemini-4-neon",
                        "tokens": {
                            "input": 1000,
                            "output": 200,
                            "cached": 300,
                            "thoughts": 50,
                            "tool": 0,
                            "total": 1250,
                        },
                    },
                ],
            )
            records = usage.parse_session_file(p)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertEqual(rec.msg_id, "g1")
            self.assertEqual(rec.model, "gemini-4-neon")
            self.assertEqual(rec.input_tokens, 1000)
            self.assertEqual(rec.cached_tokens, 300)
            self.assertEqual(rec.output_tokens, 200)
            self.assertEqual(rec.thoughts_tokens, 50)

    def test_parse_prefilter_does_not_parse_json_without_tokens_substring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "session-prefilter.jsonl"
            # Malformed JSON without "tokens" plus one valid record
            _write_jsonl(
                p,
                [
                    '{"type":"user","content":"huge payload without the key word"}',
                    "completely broken {{{{ line",
                    {
                        "type": "gemini",
                        "id": "ok1",
                        "timestamp": "2026-12-01T10:00:00Z",
                        "model": "gemini-4-neon",
                        "tokens": {"input": 10, "output": 5, "cached": 0, "thoughts": 0},
                    },
                ],
            )
            json_loads_calls = 0
            real_loads = json.loads

            def counting_loads(s, *args, **kwargs):
                nonlocal json_loads_calls
                json_loads_calls += 1
                return real_loads(s, *args, **kwargs)

            records = usage.parse_session_file(p, json_loads=counting_loads)
            self.assertEqual(len(records), 1)
            self.assertEqual(json_loads_calls, 1)

    def test_dedupe_by_id_within_file_last_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "session-dup.jsonl"
            _write_jsonl(
                p,
                [
                    {
                        "type": "gemini",
                        "id": "m1",
                        "timestamp": "2026-12-01T10:00:00Z",
                        "model": "gemini-4-neon",
                        "tokens": {"input": 100, "output": 10, "cached": 0, "thoughts": 0},
                    },
                    {
                        "type": "gemini",
                        "id": "m2",
                        "timestamp": "2026-12-01T10:00:05Z",
                        "model": "gemini-4-neon",
                        "tokens": {"input": 500, "output": 50, "cached": 100, "thoughts": 20},
                    },
                    # Re-appended m1 with updated tokens: last must win!
                    {
                        "type": "gemini",
                        "id": "m1",
                        "timestamp": "2026-12-01T10:00:10Z",
                        "model": "gemini-4-neon",
                        "tokens": {"input": 999, "output": 99, "cached": 111, "thoughts": 33},
                    },
                ],
            )
            records = usage.parse_session_file(p)
            self.assertEqual(len(records), 2)
            by_id = {r.msg_id: r for r in records}
            self.assertEqual(by_id["m1"].input_tokens, 999)
            self.assertEqual(by_id["m1"].output_tokens, 99)
            self.assertEqual(by_id["m1"].cached_tokens, 111)
            self.assertEqual(by_id["m1"].thoughts_tokens, 33)
            self.assertEqual(by_id["m2"].input_tokens, 500)


class TestAggregationAndTimezone(unittest.TestCase):
    def test_local_day_bucketing_and_date_aware_pricing_boundaries(self) -> None:
        # 2026-11-30T23:30:00Z:
        #   - In UTC+02:00 -> local date is 2026-12-01 (gemini-4-carbon new price: 4/20/0.20)
        #   - In UTC-05:00 -> local date is 2026-11-30 (gemini-4-carbon old price: 2/10/0.10)
        # 2026-12-31T23:30:00Z:
        #   - In UTC+02:00 -> local date is 2027-01-01 (gemini-3.8-flash new price: 1.50/7.50/0.15)
        #   - In UTC-05:00 -> local date is 2026-12-31 (gemini-3.8-flash old price: 0.75/3.75/0.075)
        rec_carbon = usage.MessageRecord(
            msg_id="c1",
            timestamp="2026-11-30T23:30:00Z",
            model="gemini-4-carbon",
            input_tokens=1_000_000,
            cached_tokens=500_000,
            output_tokens=100_000,
            thoughts_tokens=100_000,
        )
        rec_flash = usage.MessageRecord(
            msg_id="f1",
            timestamp="2026-12-31T23:30:00Z",
            model="gemini-3.8-flash",
            input_tokens=1_000_000,
            cached_tokens=0,
            output_tokens=1_000_000,
            thoughts_tokens=0,
        )
        files = [
            usage.FileRecords(path="/tmp/session-a.jsonl", mtime=100.0, records=[rec_carbon, rec_flash])
        ]

        tz_plus2 = dt.timezone(dt.timedelta(hours=2))
        agg_plus2 = usage.aggregate_records(files, pricing.BUNDLED_PRICES, local_tz=tz_plus2)
        self.assertEqual(sorted(agg_plus2.days.keys()), ["2026-12-01", "2027-01-01"])
        # carbon on 2026-12-01: uncached 0.5M * 4.00 = 2.00; cached 0.5M * 0.20 = 0.10; out+thoughts 0.2M * 20.00 = 4.00 -> 6.10
        c_day = agg_plus2.days["2026-12-01"].models["gemini-4-carbon"]
        self.assertAlmostEqual(c_day.cost_input or 0.0, 2.00, places=6)
        self.assertAlmostEqual(c_day.cost_cached or 0.0, 0.10, places=6)
        self.assertAlmostEqual(c_day.cost_output or 0.0, 4.00, places=6)
        # flash on 2027-01-01: 1M * 1.50 + 1M * 7.50 = 9.00
        f_day = agg_plus2.days["2027-01-01"].models["gemini-3.8-flash"]
        self.assertAlmostEqual((f_day.cost_input or 0.0) + (f_day.cost_output or 0.0), 9.00, places=6)

        tz_minus5 = dt.timezone(dt.timedelta(hours=-5))
        agg_minus5 = usage.aggregate_records(files, pricing.BUNDLED_PRICES, local_tz=tz_minus5)
        self.assertEqual(sorted(agg_minus5.days.keys()), ["2026-11-30", "2026-12-31"])
        # carbon on 2026-11-30: uncached 0.5M * 2.00 = 1.00; cached 0.5M * 0.10 = 0.05; out+thoughts 0.2M * 10.00 = 2.00 -> 3.05
        c_day_old = agg_minus5.days["2026-11-30"].models["gemini-4-carbon"]
        self.assertAlmostEqual(c_day_old.cost_input or 0.0, 1.00, places=6)
        self.assertAlmostEqual(c_day_old.cost_cached or 0.0, 0.05, places=6)
        self.assertAlmostEqual(c_day_old.cost_output or 0.0, 2.00, places=6)
        # flash on 2026-12-31: 1M * 0.75 + 1M * 3.75 = 4.50
        f_day_old = agg_minus5.days["2026-12-31"].models["gemini-3.8-flash"]
        self.assertAlmostEqual((f_day_old.cost_input or 0.0) + (f_day_old.cost_output or 0.0), 4.50, places=6)

    def test_cross_file_duplicate_message_id_deduplicated_latest_wins(self) -> None:
        r_old = usage.MessageRecord(
            msg_id="shared-id",
            timestamp="2026-12-01T10:00:00Z",
            model="gemini-4-neon",
            input_tokens=1000,
            cached_tokens=0,
            output_tokens=100,
            thoughts_tokens=0,
        )
        r_new = usage.MessageRecord(
            msg_id="shared-id",
            timestamp="2026-12-01T10:05:00Z",
            model="gemini-4-neon",
            input_tokens=2000,
            cached_tokens=500,
            output_tokens=250,
            thoughts_tokens=50,
        )
        files = [
            usage.FileRecords(path="/tmp/p1/chats/session-1.jsonl", mtime=100.0, records=[r_old]),
            usage.FileRecords(path="/tmp/p2/chats/session-2.jsonl", mtime=200.0, records=[r_new]),
        ]
        agg = usage.aggregate_records(files, pricing.BUNDLED_PRICES, local_tz=dt.timezone.utc)
        day = agg.days["2026-12-01"]
        m = day.models["gemini-4-neon"]
        self.assertEqual(m.calls, 1)
        self.assertEqual(m.input_tokens, 2000)
        self.assertEqual(m.cached_tokens, 500)
        self.assertEqual(m.output_tokens, 250)
        self.assertEqual(m.thoughts_tokens, 50)
        self.assertEqual(day.sessions, 1)

    def test_unknown_model_counts_tokens_and_marks_unpriced(self) -> None:
        rec = usage.MessageRecord(
            msg_id="u1",
            timestamp="2026-12-01T12:00:00Z",
            model="gemini-mystery-x",
            input_tokens=500_000,
            cached_tokens=100_000,
            output_tokens=50_000,
            thoughts_tokens=25_000,
        )
        files = [usage.FileRecords(path="/tmp/session-u.jsonl", mtime=10.0, records=[rec])]
        agg = usage.aggregate_records(files, pricing.BUNDLED_PRICES, local_tz=dt.timezone.utc)
        m = agg.days["2026-12-01"].models["gemini-mystery-x"]
        self.assertEqual(m.calls, 1)
        self.assertEqual(m.input_tokens, 500_000)
        self.assertEqual(m.total_tokens, 575_000)
        self.assertFalse(m.has_price)
        self.assertIsNone(m.cost_total)


class TestUsageCache(unittest.TestCase):
    def test_cache_keyed_by_path_size_mtime_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            data_dir = root / "data"
            chats = home / ".gemini" / "tmp" / "proj1" / "chats"
            f1 = chats / "session-1.jsonl"
            f2 = chats / "session-2.jsonl"

            _write_jsonl(
                f1,
                [
                    {
                        "type": "gemini",
                        "id": "dup1",
                        "timestamp": "2026-12-01T08:00:00Z",
                        "model": "gemini-4-neon",
                        "tokens": {"input": 100, "output": 10, "cached": 0, "thoughts": 0},
                    },
                    {
                        "type": "gemini",
                        "id": "dup1",
                        "timestamp": "2026-12-01T08:01:00Z",
                        "model": "gemini-4-neon",
                        "tokens": {"input": 200, "output": 20, "cached": 50, "thoughts": 5},
                    },
                ],
            )
            _write_jsonl(
                f2,
                [
                    {
                        "type": "gemini",
                        "id": "msg2",
                        "timestamp": "2026-12-01T09:00:00Z",
                        "model": "gemini-4-carbon",
                        "tokens": {"input": 300, "output": 30, "cached": 0, "thoughts": 0},
                    }
                ],
            )

            parsed_calls: list[Path] = []

            def spy_parser(p: Path) -> list[usage.MessageRecord]:
                parsed_calls.append(p)
                return usage.parse_session_file(p)

            # First load: parses both files and writes cache
            res1 = cache.load_all_file_records(
                home_dir=home, data_dir=data_dir, parser=spy_parser
            )
            self.assertEqual(len(parsed_calls), 2)
            self.assertEqual(len(res1), 2)

            # Verify per-file dedupe by id is preserved in cache JSON on disk
            cache_file = data_dir / "usage_cache.json"
            self.assertTrue(cache_file.exists())
            raw_cache = json.loads(cache_file.read_text(encoding="utf-8"))
            f1_key = str(f1.resolve())
            self.assertIn(f1_key, raw_cache["files"])
            self.assertEqual(len(raw_cache["files"][f1_key]["records"]), 1)
            self.assertEqual(raw_cache["files"][f1_key]["records"][0][3], 200)

            # Second load: unchanged files -> zero re-parses
            parsed_calls.clear()
            res2 = cache.load_all_file_records(
                home_dir=home, data_dir=data_dir, parser=spy_parser
            )
            self.assertEqual(parsed_calls, [])
            self.assertEqual(len(res2), 2)

            # Invalidate f1 by changing mtime (keeping exact same size!)
            st = f1.stat()
            os.utime(f1, (st.st_atime, st.st_mtime + 10.0))
            parsed_calls.clear()
            cache.load_all_file_records(
                home_dir=home, data_dir=data_dir, parser=spy_parser
            )
            self.assertEqual(parsed_calls, [f1])

            # Invalidate f2 by changing size (append another message)
            with f2.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "type": "gemini",
                            "id": "msg3",
                            "timestamp": "2026-12-01T09:05:00Z",
                            "model": "gemini-4-carbon",
                            "tokens": {"input": 400, "output": 40, "cached": 0, "thoughts": 0},
                        }
                    )
                    + chr(10)
                )
            parsed_calls.clear()
            res4 = cache.load_all_file_records(
                home_dir=home, data_dir=data_dir, parser=spy_parser
            )
            self.assertEqual(parsed_calls, [f2])
            f2_entry = [fr for fr in res4 if Path(fr.path).resolve() == f2.resolve()][0]
            self.assertEqual(len(f2_entry.records), 2)

            # Force rebuild reparses everything
            parsed_calls.clear()
            cache.load_all_file_records(
                home_dir=home, data_dir=data_dir, force_rebuild=True, parser=spy_parser
            )
            self.assertEqual(len(parsed_calls), 2)

            # Deleting f2 removes it from results and cache
            f2.unlink()
            parsed_calls.clear()
            res5 = cache.load_all_file_records(
                home_dir=home, data_dir=data_dir, parser=spy_parser
            )
            self.assertEqual(parsed_calls, [])
            self.assertEqual(len(res5), 1)
            raw_after = json.loads(cache_file.read_text(encoding="utf-8"))
            self.assertNotIn(str(f2.resolve()), raw_after["files"])

    def test_corrupt_cache_json_rebuilds_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            data_dir = root / "data"
            data_dir.mkdir(parents=True)
            (data_dir / "usage_cache.json").write_text("{corrupt json", encoding="utf-8")
            f1 = home / ".gemini" / "tmp" / "proj1" / "chats" / "session-1.jsonl"
            _write_jsonl(
                f1,
                [
                    {
                        "type": "gemini",
                        "id": "m1",
                        "timestamp": "2026-12-01T08:00:00Z",
                        "model": "gemini-4-neon",
                        "tokens": {"input": 100, "output": 10, "cached": 0, "thoughts": 0},
                    }
                ],
            )
            res = cache.load_all_file_records(home_dir=home, data_dir=data_dir)
            self.assertEqual(len(res), 1)
            self.assertEqual(len(res[0].records), 1)


if __name__ == "__main__":
    unittest.main()
