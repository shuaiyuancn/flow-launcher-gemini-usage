"""Date-aware Gemini API pricing, cost calculation, HTML parser, and 24h cache."""

from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import html as html_mod
import json
import math
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from gemini_usage import paths

PRICING_URL = "https://aistudio.google.com/docs/pricing"
FETCH_TIMEOUT_SECONDS = 5.0
CACHE_TTL_SECONDS = 24 * 60 * 60

BUNDLED_PRICE_SOURCE = (
    f"{PRICING_URL} (bundled standard paid tier defaults, read 2026-12-01)"
)

# Schedule format: model -> list of [effective_from_YYYY_MM_DD, input, output, cache_read]
# USD per 1M tokens, standard paid tier.
BUNDLED_PRICES: dict[str, list[list[Any]]] = {
    "gemini-4-neon": [["0000-00-00", 3.00, 15.00, 0.15]],
    "gemini-4-carbon": [
        ["0000-00-00", 2.00, 10.00, 0.10],
        ["2026-12-01", 4.00, 20.00, 0.20],
    ],
    "gemini-3.8-flash": [
        ["0000-00-00", 0.75, 3.75, 0.075],
        ["2027-01-01", 1.50, 7.50, 0.15],
    ],
}

MONTH_NAME_TO_NUM: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_SECTION_SPLIT_RE = re.compile(r"(?m)^##\s+")
_MODEL_LINK_RE = re.compile(r"\[`([a-z0-9][a-z0-9._-]+)`\]\(/docs/models/")
_STANDARD_TAB_RE = re.compile(
    r'\{%\s*tab\s+title="Standard"\s*%\}(.*?)\{%\s*/tab\s*%\}', re.S | re.I
)
_TABLE_RE = re.compile(r"\{%\s*table\s*%\}(.*?)\{%\s*/table\s*%\}", re.S | re.I)
_ROW_SPLIT_RE = re.compile(r"(?m)^\s*---\s*$")
_CELL_SPLIT_RE = re.compile(r"(?m)^\s*\*\s+")
_STARTING_DATE_RE = re.compile(
    r"starting\s+([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", re.I
)
_DOLLAR_RE = re.compile(r"\$(\d+(?:\.\d+)?)")
_SKIP_LINE_MARKERS = (
    "storage price",
    "per hour",
    "per image",
    "per 1k",
    "per 2k",
    "per 4k",
    "per 0.5k",
    "equivalent to",
    "per 10s",
    "per 1,000",
    "not available",
    "not applicable",
    "implicit caching",
    "free of charge",
    "> 200k",
    "(audio)",
    "(video",
    "(images)",
)


@dataclasses.dataclass
class PricingResult:
    """Resolved pricing table plus metadata about cache/refresh state."""

    prices: dict[str, list[list[Any]]]
    source: str
    refreshed: bool = False
    error: str | None = None
    background_thread: threading.Thread | None = None


def _is_valid_schedule_row(row: Any) -> bool:
    if not isinstance(row, (list, tuple)) or len(row) < 4:
        return False
    if not isinstance(row[0], str) or len(row[0]) < 10:
        return False
    for idx in (1, 2, 3):
        val = row[idx]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        if not math.isfinite(float(val)) or float(val) < 0:
            return False
    return True


def _normalize_prices_dict(raw: Any) -> dict[str, list[list[Any]]]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, list[list[Any]]] = {}
    for model, rows in raw.items():
        if not isinstance(model, str) or not isinstance(rows, list):
            continue
        valid_rows = [
            [str(r[0])[:10], float(r[1]), float(r[2]), float(r[3])]
            for r in rows
            if _is_valid_schedule_row(r)
        ]
        if valid_rows:
            valid_rows.sort(key=lambda r: r[0])
            cleaned[model] = valid_rows
    return cleaned


def merge_with_bundled(
    override: dict[str, list[list[Any]]] | None,
) -> dict[str, list[list[Any]]]:
    """Merge parsed/cached prices on top of bundled defaults."""
    merged = copy.deepcopy(BUNDLED_PRICES)
    if override:
        for model, rows in _normalize_prices_dict(override).items():
            merged[model] = rows
    return merged


def lookup_price(
    prices: dict[str, list[list[Any]]], model: str, day_str: str
) -> tuple[float, float, float] | None:
    """Resolve (input, output, cache_read) USD per 1M tokens for model on day_str."""
    rows = prices.get(model)
    if not isinstance(rows, list) or not rows:
        return None
    day_key = (day_str or "")[:10]
    applicable = [
        r for r in rows if _is_valid_schedule_row(r) and str(r[0])[:10] <= day_key
    ]
    if not applicable:
        return None
    applicable.sort(key=lambda r: str(r[0])[:10])
    chosen = applicable[-1]
    return (float(chosen[1]), float(chosen[2]), float(chosen[3]))


def compute_cost(
    input_tokens: float,
    cached_tokens: float,
    output_tokens: float,
    thoughts_tokens: float,
    price: tuple[float, float, float] | None,
) -> tuple[float, float, float] | None:
    """Return (cost_input, cost_cached, cost_output) in USD, or None if unpriced."""
    if price is None:
        return None
    pin, pout, pcache = price
    uncached = max(0.0, float(input_tokens) - float(cached_tokens))
    cached = max(0.0, float(cached_tokens))
    out_total = max(0.0, float(output_tokens) + float(thoughts_tokens))
    return (
        uncached * pin / 1e6,
        cached * pcache / 1e6,
        out_total * pout / 1e6,
    )


def _parse_effective_date(line: str) -> str:
    match = _STARTING_DATE_RE.search(line)
    if not match:
        return "0000-00-00"
    month_num = MONTH_NAME_TO_NUM.get(match.group(1).lower())
    if not month_num:
        return "0000-00-00"
    try:
        parsed = dt.date(int(match.group(3)), month_num, int(match.group(2)))
        return parsed.isoformat()
    except ValueError:
        return "0000-00-00"


def _parse_price_cell(cell: str) -> dict[str, float]:
    """Extract {effective_from: usd_per_1m} entries from a Standard Paid Tier cell."""
    schedule: dict[str, float] = {}
    if not cell:
        return schedule
    for raw_line in cell.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if any(marker in low for marker in _SKIP_LINE_MARKERS):
            continue
        match = _DOLLAR_RE.search(line)
        if not match:
            continue
        # Ensure dollar amount is not a per-minute or per-unit rate
        trailing = low[match.end() :]
        if trailing.startswith("/min") or trailing.startswith(" per "):
            continue
        try:
            val = float(match.group(1))
        except ValueError:
            continue
        if not math.isfinite(val) or val < 0:
            continue
        eff_date = _parse_effective_date(line)
        if eff_date not in schedule:
            schedule[eff_date] = val
    return schedule


def _resolve_from_schedule(sched: dict[str, float], date_key: str) -> float | None:
    applicable = [d for d in sched if d <= date_key]
    if not applicable:
        return None
    return sched[max(applicable)]


def parse_pricing_html(html_text: str) -> dict[str, list[list[Any]]]:
    """Parse standard paid-tier pricing schedules from the AI Studio pricing page.

    Never raises; returns {} when the document is broken, truncated, or yields
    no parseable models.
    """
    if not isinstance(html_text, str) or not html_text.strip():
        return {}
    try:
        unescaped = html_mod.unescape(html_text)
        sections = _SECTION_SPLIT_RE.split(unescaped)
        if len(sections) < 2:
            return {}

        parsed: dict[str, list[list[Any]]] = {}
        for section in sections[1:]:
            # Limit model-ID search to header preamble before hr / callout / tabs
            cut_indices = [
                idx
                for marker in ("{% hr", "{% callout", "{% tabs")
                if (idx := section.find(marker)) != -1
            ]
            preamble_end = min(cut_indices) if cut_indices else min(len(section), 1200)
            preamble = section[:preamble_end]
            model_ids = list(dict.fromkeys(_MODEL_LINK_RE.findall(preamble)))
            if not model_ids:
                continue

            tab_match = _STANDARD_TAB_RE.search(section)
            if not tab_match:
                continue
            table_match = _TABLE_RE.search(tab_match.group(1))
            if not table_match:
                continue

            rows = _ROW_SPLIT_RE.split(table_match.group(1).strip())
            if len(rows) < 2:
                continue

            header_cells = [
                c.strip()
                for c in _CELL_SPLIT_RE.split(chr(10) + rows[0].strip())
                if c.strip()
            ]
            paid_col = -1
            for idx, col_text in enumerate(header_cells):
                low_col = col_text.lower()
                if "paid tier" in low_col and ("1m" in low_col or "usd" in low_col):
                    paid_col = idx
                    break
            if paid_col < 0:
                continue

            in_sched: dict[str, float] = {}
            out_sched: dict[str, float] = {}
            cache_sched: dict[str, float] = {}

            for row in rows[1:]:
                cells = [
                    c.strip()
                    for c in _CELL_SPLIT_RE.split(chr(10) + row.strip())
                    if c.strip()
                ]
                if len(cells) <= paid_col:
                    continue
                feature = cells[0].lower()
                paid_cell = cells[paid_col]
                if feature.startswith("input price"):
                    in_sched = _parse_price_cell(paid_cell)
                elif feature.startswith("output price"):
                    out_sched = _parse_price_cell(paid_cell)
                elif "context caching" in feature:
                    cache_sched = _parse_price_cell(paid_cell)

            if not in_sched or not out_sched:
                continue

            all_dates = sorted(set(in_sched) | set(out_sched) | set(cache_sched))
            combined_rows: list[list[Any]] = []
            for d_key in all_dates:
                pin = _resolve_from_schedule(in_sched, d_key)
                pout = _resolve_from_schedule(out_sched, d_key)
                if pin is None or pout is None:
                    continue
                pcache = _resolve_from_schedule(cache_sched, d_key)
                if pcache is None:
                    pcache = pin
                combined_rows.append([d_key, pin, pout, pcache])

            if combined_rows:
                for model_id in model_ids:
                    parsed[model_id] = copy.deepcopy(combined_rows)

        return parsed
    except Exception:
        return {}


def fetch_pricing_html(
    url: str = PRICING_URL, timeout: float = FETCH_TIMEOUT_SECONDS
) -> str:
    """Fetch the public Gemini pricing page with a strict timeout."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "FlowLauncher-GeminiUsage/1.0",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def load_pricing_cache(data_dir: Path) -> tuple[dict[str, list[list[Any]]], float, str] | None:
    """Load cached pricing JSON from data_dir, or return None if missing/corrupt."""
    cache_path = paths.get_pricing_cache_path(data_dir)
    if not cache_path.is_file():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        prices = _normalize_prices_dict(raw.get("prices"))
        fetched_at = float(raw.get("fetched_at", 0.0))
        source = str(raw.get("source") or f"{PRICING_URL} (cached)")
        if not prices:
            return None
        return (prices, fetched_at, source)
    except (OSError, ValueError, TypeError):
        return None


def save_pricing_cache(
    data_dir: Path,
    prices: dict[str, list[list[Any]]],
    fetched_at: float,
    source: str,
) -> None:
    """Atomically persist parsed pricing data to data_dir."""
    cache_path = paths.get_pricing_cache_path(data_dir)
    payload = {
        "fetched_at": fetched_at,
        "source": source,
        "prices": _normalize_prices_dict(prices),
    }
    tmp_path = cache_path.with_suffix(".json.tmp")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(
            json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8"
        )
        os.replace(tmp_path, cache_path)
    except OSError:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _refresh_once(
    data_dir: Path,
    now: float,
    fetcher: Callable[[str, float], str],
) -> tuple[dict[str, list[list[Any]]] | None, str | None, str | None]:
    """Fetch and parse pricing; save to cache on success. Returns (parsed, source, err)."""
    try:
        html_text = fetcher(PRICING_URL, FETCH_TIMEOUT_SECONDS)
    except Exception as exc:
        return (None, None, f"fetch failed: {exc}")

    parsed = parse_pricing_html(html_text)
    if not parsed:
        return (None, None, "no parseable prices found on pricing page")

    date_str = dt.datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    source = f"{PRICING_URL} (standard paid tier, refreshed {date_str})"
    save_pricing_cache(data_dir, parsed, fetched_at=now, source=source)
    return (parsed, source, None)


def get_pricing(
    data_dir: Path,
    now: float | None = None,
    force_refresh: bool = False,
    allow_background_refresh: bool = False,
    fetcher: Callable[[str, float], str] = fetch_pricing_html,
) -> PricingResult:
    """Resolve active pricing table without blocking normal queries on network I/O.

    - force_refresh=True: synchronously fetches (5s timeout), falling back to stored
      cache then bundled defaults on failure.
    - force_refresh=False: immediately returns stored cache (merged over bundled
      defaults) or bundled defaults. If cache is missing or older than 24h and
      allow_background_refresh=True, starts a daemon thread to refresh for future runs.
    """
    current_time = time.time() if now is None else float(now)
    cached = load_pricing_cache(data_dir)

    if force_refresh:
        parsed, source, err = _refresh_once(data_dir, current_time, fetcher)
        if parsed is not None and source is not None:
            return PricingResult(
                prices=merge_with_bundled(parsed),
                source=source,
                refreshed=True,
                error=None,
            )
        if cached is not None:
            cached_prices, _, cached_source = cached
            return PricingResult(
                prices=merge_with_bundled(cached_prices),
                source=cached_source,
                refreshed=False,
                error=err,
            )
        return PricingResult(
            prices=merge_with_bundled(None),
            source=BUNDLED_PRICE_SOURCE,
            refreshed=False,
            error=err,
        )

    is_stale = cached is None or (current_time - cached[1]) >= CACHE_TTL_SECONDS
    bg_thread: threading.Thread | None = None
    if is_stale and allow_background_refresh:
        bg_thread = threading.Thread(
            target=_refresh_once,
            args=(data_dir, current_time, fetcher),
            daemon=True,
            name="gemini-usage-pricing-refresh",
        )
        bg_thread.start()

    if cached is not None:
        cached_prices, _, cached_source = cached
        return PricingResult(
            prices=merge_with_bundled(cached_prices),
            source=cached_source,
            refreshed=False,
            background_thread=bg_thread,
        )

    return PricingResult(
        prices=merge_with_bundled(None),
        source=BUNDLED_PRICE_SOURCE,
        refreshed=False,
        background_thread=bg_thread,
    )
