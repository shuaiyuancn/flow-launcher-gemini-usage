"""Tests for path resolution and date-aware Gemini pricing."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from gemini_usage import paths, pricing

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "pricing_page.html"


class TestPaths(unittest.TestCase):
    def test_get_data_dir_uses_flow_plugin_dir_when_it_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            plugin_dir = tmp_path / "plugin"
            plugin_dir.mkdir()
            appdata_dir = tmp_path / "appdata"
            flow_data_dir = (
                appdata_dir
                / "FlowLauncher"
                / "Settings"
                / "Plugins"
                / "Gemini Usage"
            )
            flow_data_dir.mkdir(parents=True)

            resolved = paths.get_data_dir(
                plugin_dir=plugin_dir, appdata_dir=appdata_dir
            )
            self.assertEqual(resolved, flow_data_dir)

    def test_get_data_dir_falls_back_to_plugin_dir_when_flow_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            plugin_dir = tmp_path / "plugin"
            plugin_dir.mkdir()
            appdata_dir = tmp_path / "appdata"
            appdata_dir.mkdir()

            resolved = paths.get_data_dir(
                plugin_dir=plugin_dir, appdata_dir=appdata_dir
            )
            self.assertEqual(resolved, plugin_dir)

    def test_discover_session_files_matches_only_session_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            chats_a = home / ".gemini" / "tmp" / "proj-a" / "chats"
            chats_b = home / ".gemini" / "tmp" / "proj-b" / "chats"
            chats_a.mkdir(parents=True)
            chats_b.mkdir(parents=True)

            s1 = chats_a / "session-001.jsonl"
            s2 = chats_b / "session-002.jsonl"
            ignored = chats_a / "other.jsonl"
            ignored_txt = chats_a / "session-003.txt"
            for f in (s1, s2, ignored, ignored_txt):
                f.write_text("", encoding="utf-8")

            found = paths.discover_session_files(home_dir=home)
            self.assertEqual(sorted(found), sorted([s1, s2]))

    def test_discover_pi_session_files_and_missing_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            # Missing ~/.pi/agent/sessions returns empty list without error
            self.assertEqual(paths.discover_pi_session_files(home_dir=home), [])

            slug_a = home / ".pi" / "agent" / "sessions" / "--proj-a--"
            slug_b = home / ".pi" / "agent" / "sessions" / "--proj-b--"
            slug_a.mkdir(parents=True)
            slug_b.mkdir(parents=True)

            p1 = slug_a / "2026-12-01T10-00-00-000Z_abc.jsonl"
            p2 = slug_b / "2026-12-01T11-00-00-000Z_def.jsonl"
            ignored_txt = slug_a / "notes.txt"
            ignored_root = home / ".pi" / "agent" / "sessions" / "top.jsonl"
            for f in (p1, p2, ignored_txt, ignored_root):
                f.write_text("", encoding="utf-8")

            found = paths.discover_pi_session_files(home_dir=home)
            self.assertEqual(sorted(found), sorted([p1, p2]))


class TestDateAwarePricingAndCost(unittest.TestCase):
    def test_bundled_defaults_gemini_4_neon(self) -> None:
        self.assertEqual(
            pricing.lookup_price(pricing.BUNDLED_PRICES, "gemini-4-neon", "2026-11-15"),
            (3.00, 15.00, 0.15),
        )
        self.assertEqual(
            pricing.lookup_price(pricing.BUNDLED_PRICES, "gemini-4-neon", "2027-05-01"),
            (3.00, 15.00, 0.15),
        )

    def test_bundled_defaults_gemini_4_carbon_boundary_2026_12_01(self) -> None:
        self.assertEqual(
            pricing.lookup_price(pricing.BUNDLED_PRICES, "gemini-4-carbon", "2026-11-30"),
            (2.00, 10.00, 0.10),
        )
        self.assertEqual(
            pricing.lookup_price(pricing.BUNDLED_PRICES, "gemini-4-carbon", "2026-12-01"),
            (4.00, 20.00, 0.20),
        )
        self.assertEqual(
            pricing.lookup_price(pricing.BUNDLED_PRICES, "gemini-4-carbon", "2026-12-15"),
            (4.00, 20.00, 0.20),
        )

    def test_bundled_defaults_gemini_3_8_flash_boundary_2027_01_01(self) -> None:
        self.assertEqual(
            pricing.lookup_price(pricing.BUNDLED_PRICES, "gemini-3.8-flash", "2026-12-31"),
            (0.75, 3.75, 0.075),
        )
        self.assertEqual(
            pricing.lookup_price(pricing.BUNDLED_PRICES, "gemini-3.8-flash", "2027-01-01"),
            (1.50, 7.50, 0.15),
        )

    def test_unknown_model_returns_none(self) -> None:
        self.assertIsNone(
            pricing.lookup_price(pricing.BUNDLED_PRICES, "gemini-unknown-99", "2026-12-01")
        )

    def test_compute_cost_includes_cached_subset_and_thoughts(self) -> None:
        # input=1_000_000 (cached=400_000 => uncached=600_000), output=200_000, thoughts=300_000
        # gemini-4-neon: in=3.00, out=15.00, cache=0.15
        # cost_in = 0.6 * 3.00 = 1.80
        # cost_cache = 0.4 * 0.15 = 0.06
        # cost_out = 0.5 * 15.00 = 7.50
        price_tuple = pricing.lookup_price(
            pricing.BUNDLED_PRICES, "gemini-4-neon", "2026-12-01"
        )
        costs = pricing.compute_cost(
            input_tokens=1_000_000,
            cached_tokens=400_000,
            output_tokens=200_000,
            thoughts_tokens=300_000,
            price=price_tuple,
        )
        self.assertIsNotNone(costs)
        c_in, c_cache, c_out = costs  # type: ignore[misc]
        self.assertAlmostEqual(c_in, 1.80, places=6)
        self.assertAlmostEqual(c_cache, 0.06, places=6)
        self.assertAlmostEqual(c_out, 7.50, places=6)

    def test_compute_cost_clamps_cached_exceeding_input(self) -> None:
        costs = pricing.compute_cost(
            input_tokens=100_000,
            cached_tokens=150_000,
            output_tokens=0,
            thoughts_tokens=0,
            price=(3.00, 15.00, 0.15),
        )
        self.assertIsNotNone(costs)
        c_in, c_cache, c_out = costs  # type: ignore[misc]
        self.assertEqual(c_in, 0.0)
        self.assertAlmostEqual(c_cache, 0.15 * 0.15, places=6)
        self.assertEqual(c_out, 0.0)

    def test_compute_cost_unknown_model_returns_none_never_zero(self) -> None:
        costs = pricing.compute_cost(
            input_tokens=500_000,
            cached_tokens=100_000,
            output_tokens=50_000,
            thoughts_tokens=25_000,
            price=None,
        )
        self.assertIsNone(costs)


class TestPricingHtmlParser(unittest.TestCase):
    def test_parse_pricing_fixture(self) -> None:
        self.assertTrue(FIXTURE_PATH.exists(), "Pricing fixture must exist")
        html_text = FIXTURE_PATH.read_text(encoding="utf-8", errors="replace")
        parsed = pricing.parse_pricing_html(html_text)

        self.assertEqual(
            set(parsed.keys()),
            {
                "gemini-4-neon",
                "gemini-4-carbon",
                "gemini-3.8-flash",
                "gemini-test-model",
            },
        )

        self.assertEqual(
            pricing.lookup_price(parsed, "gemini-4-neon", "2026-12-01"),
            (3.00, 15.00, 0.15),
        )
        self.assertEqual(
            pricing.lookup_price(parsed, "gemini-4-carbon", "2026-11-30"),
            (2.00, 10.00, 0.10),
        )
        self.assertEqual(
            pricing.lookup_price(parsed, "gemini-4-carbon", "2026-12-01"),
            (4.00, 20.00, 0.20),
        )
        self.assertEqual(
            pricing.lookup_price(parsed, "gemini-3.8-flash", "2026-12-31"),
            (0.75, 3.75, 0.075),
        )
        self.assertEqual(
            pricing.lookup_price(parsed, "gemini-3.8-flash", "2027-01-01"),
            (1.50, 7.50, 0.15),
        )
        self.assertEqual(
            pricing.lookup_price(parsed, "gemini-test-model", "2026-12-01"),
            (1.00, 2.00, 0.10),
        )

    def test_parse_broken_and_truncated_html_returns_empty_without_raising(self) -> None:
        broken_samples = [
            "",
            "<<<not html at all>>> \x00\xff garbage %%% {{{",
            '<!doctype html><html><body><h2>Gemini 4 Carbon</h2>{% tab title="Standard" %}{% table %}',
            "<html><body><table><tr><td>$notanumber</td></tr></table>",
            '## Gemini Broken {% id="gemini-broken" %}\n'
            '{% tab title="Standard" %}\n'
            "{% table %}\n"
            "* Input price\n* Free\n* $NaN\n",
        ]
        for sample in broken_samples:
            with self.subTest(sample=sample[:40]):
                result = pricing.parse_pricing_html(sample)
                self.assertEqual(result, {})


class TestPricingCacheAndRefresh(unittest.TestCase):
    def test_fallback_to_bundled_defaults_when_no_cache_and_fetch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)

            def failing_fetch(url: str, timeout: float) -> str:
                raise OSError("network offline")

            res = pricing.get_pricing(
                data_dir=data_dir,
                now=1_700_000_000.0,
                force_refresh=True,
                fetcher=failing_fetch,
            )
            self.assertFalse(res.refreshed)
            self.assertEqual(
                pricing.lookup_price(res.prices, "gemini-4-neon", "2026-12-01"),
                (3.00, 15.00, 0.15),
            )
            self.assertEqual(
                pricing.lookup_price(res.prices, "gemini-4-carbon", "2026-12-01"),
                (4.00, 20.00, 0.20),
            )

    def test_fallback_to_stored_cache_when_refresh_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            cached_prices = {
                "gemini-custom-cached": [["0000-00-00", 5.0, 25.0, 0.5]],
            }
            pricing.save_pricing_cache(
                data_dir=data_dir,
                prices=cached_prices,
                fetched_at=1_700_000_000.0,
                source="cached test",
            )

            def failing_fetch(url: str, timeout: float) -> str:
                raise TimeoutError("timed out")

            res = pricing.get_pricing(
                data_dir=data_dir,
                now=1_700_200_000.0,
                force_refresh=True,
                fetcher=failing_fetch,
            )
            self.assertFalse(res.refreshed)
            self.assertEqual(
                pricing.lookup_price(res.prices, "gemini-custom-cached", "2026-12-01"),
                (5.0, 25.0, 0.5),
            )
            # Bundled defaults remain available alongside cached models
            self.assertEqual(
                pricing.lookup_price(res.prices, "gemini-4-neon", "2026-12-01"),
                (3.00, 15.00, 0.15),
            )

    def test_force_refresh_fetches_parses_and_saves_cache(self) -> None:
        fixture_html = FIXTURE_PATH.read_text(encoding="utf-8", errors="replace")
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            calls: list[tuple[str, float]] = []

            def fake_fetch(url: str, timeout: float) -> str:
                calls.append((url, timeout))
                return fixture_html

            res = pricing.get_pricing(
                data_dir=data_dir,
                now=1_700_000_000.0,
                force_refresh=True,
                fetcher=fake_fetch,
            )
            self.assertTrue(res.refreshed)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], pricing.PRICING_URL)
            self.assertEqual(calls[0][1], pricing.FETCH_TIMEOUT_SECONDS)
            self.assertIn("gemini-test-model", res.prices)
            cache_file = data_dir / paths.PRICING_CACHE_FILENAME
            self.assertTrue(cache_file.exists())
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            self.assertIn("gemini-test-model", saved["prices"])

    def test_fresh_cache_does_not_trigger_refresh_within_24h(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            pricing.save_pricing_cache(
                data_dir=data_dir,
                prices={"gemini-4-neon": [["0000-00-00", 3.0, 15.0, 0.15]]},
                fetched_at=1_700_000_000.0,
                source="cached",
            )
            fetch_called = False

            def should_not_fetch(url: str, timeout: float) -> str:
                nonlocal fetch_called
                fetch_called = True
                return ""

            res = pricing.get_pricing(
                data_dir=data_dir,
                now=1_700_000_000.0 + 3600.0,  # 1h later (< 24h)
                force_refresh=False,
                allow_background_refresh=True,
                fetcher=should_not_fetch,
            )
            self.assertIsNone(res.background_thread)
            self.assertFalse(fetch_called)

    def test_stale_cache_returns_immediately_and_refreshes_in_background(self) -> None:
        fixture_html = FIXTURE_PATH.read_text(encoding="utf-8", errors="replace")
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            gate = threading.Event()

            def slow_fetch(url: str, timeout: float) -> str:
                gate.wait(timeout=2.0)
                return fixture_html

            t0 = time.monotonic()
            res = pricing.get_pricing(
                data_dir=data_dir,
                now=1_700_100_000.0,
                force_refresh=False,
                allow_background_refresh=True,
                fetcher=slow_fetch,
            )
            elapsed = time.monotonic() - t0
            # Must return immediately without waiting for slow_fetch!
            self.assertLess(elapsed, 0.5)
            self.assertIsNotNone(res.background_thread)
            self.assertEqual(
                pricing.lookup_price(res.prices, "gemini-4-neon", "2026-12-01"),
                (3.00, 15.00, 0.15),
            )
            gate.set()
            assert res.background_thread is not None
            res.background_thread.join(timeout=2.0)
            cache_file = data_dir / paths.PRICING_CACHE_FILENAME
            self.assertTrue(cache_file.exists())
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            self.assertIn("gemini-test-model", saved["prices"])


if __name__ == "__main__":
    unittest.main()
