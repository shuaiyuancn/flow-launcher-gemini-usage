"""Build a self-contained HTML usage report (gemini-usage.html) from usage data.

Uses Python 3.11+ stdlib only.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


MONTH_ABBR = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)

SOURCE_LABELS: dict[str, str] = {
    "gemini-cli": "Gemini CLI",
    "pi": "pi",
}

SOURCE_SERIES_CLASSES: dict[str, str] = {
    "gemini-cli": "series-input",
    "pi": "series-thinking",
}
FALLBACK_SOURCE_CLASSES = ("series-cached", "series-output", "series-input", "series-thinking")


def format_source_label(source: str) -> str:
    return SOURCE_LABELS.get(source, source)


def source_series_class(source: str, index: int = 0) -> str:
    if source in SOURCE_SERIES_CLASSES:
        return SOURCE_SERIES_CLASSES[source]
    return FALLBACK_SOURCE_CLASSES[index % len(FALLBACK_SOURCE_CLASSES)]


def parse_iso_date(value: str) -> dt.date | None:
    """Parse a YYYY-MM-DD prefix into a datetime.date, or return None."""
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return dt.date.fromisoformat(value[:10])
    except ValueError:
        return None


def safe_float(value: Any) -> float:
    """Coerce a numeric value to finite float, defaulting to 0.0."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        return f if math.isfinite(f) else 0.0
    return 0.0


def lookup_price(
    prices_per_million: dict[str, Any], model: str, day_str: str
) -> tuple[float, float, float] | None:
    """Resolve (input, output, cache_read) USD per 1M tokens for model on day_str."""
    rows = prices_per_million.get(model)
    if not isinstance(rows, list) or not rows:
        return None
    applicable = [
        r for r in rows
        if isinstance(r, list) and len(r) >= 4 and isinstance(r[0], str) and r[0] <= day_str
    ]
    if not applicable:
        return None
    applicable.sort(key=lambda r: r[0])
    chosen = applicable[-1]
    return (safe_float(chosen[1]), safe_float(chosen[2]), safe_float(chosen[3]))


def resolve_model_costs(
    fields: dict[str, Any],
    prices_per_million: dict[str, Any],
    model: str,
    day_str: str,
) -> tuple[float, float, float]:
    """Return (cost_input, cost_cached, cost_output) using usage.json values or prices."""
    costs, _has_price = resolve_model_costs_status(
        fields, prices_per_million, model, day_str
    )
    return costs


def resolve_model_costs_status(
    fields: dict[str, Any],
    prices_per_million: dict[str, Any],
    model: str,
    day_str: str,
) -> tuple[tuple[float, float, float], bool]:
    """Return ((cost_input, cost_cached, cost_output), has_price)."""
    has_all = (
        isinstance(fields.get("cost_input"), (int, float))
        and isinstance(fields.get("cost_cached"), (int, float))
        and isinstance(fields.get("cost_output"), (int, float))
    )
    if has_all:
        return (
            (
                safe_float(fields["cost_input"]),
                safe_float(fields["cost_cached"]),
                safe_float(fields["cost_output"]),
            ),
            True,
        )
    price = lookup_price(prices_per_million, model, day_str)
    if not price:
        return ((0.0, 0.0, 0.0), False)
    pin, pout, pcache = price
    inp = safe_float(fields.get("input"))
    cached = safe_float(fields.get("cached"))
    out = safe_float(fields.get("output"))
    thoughts = safe_float(fields.get("thoughts"))
    uncached = max(0.0, inp - cached)
    return (
        (
            uncached * pin / 1e6,
            cached * pcache / 1e6,
            (out + thoughts) * pout / 1e6,
        ),
        True,
    )


def format_money(amount: float, currency: str = "USD") -> str:
    """Format an amount as $1,234.56 (or prefixed currency code for non-USD)."""
    val = 0.0 if abs(amount) < 0.00005 else amount
    sign = "-" if val < 0 else ""
    formatted = f"{abs(val):,.2f}"
    if not currency or currency.upper() == "USD":
        return f"{sign}${formatted}"
    return f"{sign}{currency.upper()} {formatted}"


def format_tokens(count: float) -> str:
    """Format a token count compactly using K/M/B scaling (e.g. 12.3M)."""
    n = max(0.0, count)
    if n >= 999_950_000_000:
        return f"{n / 1e12:.1f}T"
    if n >= 999_950_000:
        return f"{n / 1e9:.1f}B"
    if n >= 999_950:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return f"{round(n):,}"


def format_int(count: float) -> str:
    """Format an integer with comma grouping."""
    return f"{round(count):,}"


def format_short_date(d: dt.date) -> str:
    """Format a date compactly as 'Nov 20'."""
    return f"{MONTH_ABBR[d.month - 1]} {d.day}"


def format_month_label(d: dt.date) -> str:
    """Format a calendar month as 'Dec 2026'."""
    return f"{MONTH_ABBR[d.month - 1]} {d.year}"


def format_date_range(start: dt.date, end: dt.date) -> str:
    """Format an inclusive date range compactly."""
    if start == end:
        return format_short_date(start)
    if start.year != end.year:
        return f"{format_short_date(start)}, {start.year}\u2013{format_short_date(end)}, {end.year}"
    return f"{format_short_date(start)}\u2013{format_short_date(end)}"


def format_generated_time(raw: str) -> str:
    """Format an ISO timestamp like 2026-12-01T11:05:48 cleanly."""
    if not isinstance(raw, str) or not raw.strip():
        return "unknown time"
    cleaned = raw.strip()
    try:
        parsed = dt.datetime.fromisoformat(cleaned)
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return cleaned.replace("T", " ")


def parse_price_source(raw: str) -> tuple[str | None, str, str]:
    """Extract (safe_url, link_label, trailing_note) from usage.json price_source."""
    if not isinstance(raw, str) or not raw.strip():
        return (None, "", "")
    text = raw.strip()
    match = re.search(r"https?://\S+", text)
    if not match:
        return (None, "", text)
    candidate = match.group(0).rstrip(".,;)")
    parsed = urlparse(candidate)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return (None, "", text)
    label = f"{parsed.netloc}{parsed.path}".rstrip("/")
    before = text[: match.start()].strip()
    after = text[match.end() :].strip()
    note = " ".join(part for part in (before, after) if part)
    return (candidate, label, note)


def safe_inline_json(data: Any) -> str:
    """Serialize JSON safely for embedding inside a <script> block."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )


def compute_nice_ticks(max_val: float, is_currency: bool) -> tuple[float, list[float]]:
    """Compute a clean upper bound and 4-5 nice round gridline values (incl. 0)."""
    if max_val <= 0:
        if is_currency:
            return (1.0, [0.0, 0.25, 0.5, 0.75, 1.0])
        return (4.0, [0.0, 1.0, 2.0, 3.0, 4.0])

    exp = math.floor(math.log10(max_val))
    best: tuple[int, float, float, list[float]] | None = None
    multipliers = (1.0, 2.0, 2.5, 5.0)
    # Search nearby orders of magnitude for 3..5 intervals (4..6 gridlines, preferring 4 intervals = 5 lines)
    for power in range(exp - 2, exp + 2):
        scale = 10.0 ** power
        for mult in multipliers:
            step = mult * scale
            if step <= 0:
                continue
            intervals = math.ceil(max_val / step - 1e-12)
            if intervals < 3 or intervals > 5:
                continue
            top = intervals * step
            # Prefer 4 intervals (5 gridlines incl. baseline), then 3, then 5
            interval_penalty = {4: 0, 3: 1, 5: 2}[intervals]
            headroom = (top - max_val) / max_val
            score = (interval_penalty, headroom)
            if best is None or score < (best[0], best[1]):
                ticks = [round(i * step, 10) for i in range(intervals + 1)]
                best = (interval_penalty, headroom, top, ticks)

    if best is not None:
        return (best[2], best[3])

    step = max_val / 4.0
    return (max_val, [round(i * step, 10) for i in range(5)])


def format_axis_money(val: float, step: float, currency: str = "USD") -> str:
    """Format Y-axis tick values for estimated cost without redundant decimals."""
    prefix = "$" if (not currency or currency.upper() == "USD") else f"{currency.upper()} "
    if val == 0:
        return f"{prefix}0"
    if step >= 1.0 and abs(val - round(val)) < 1e-6:
        return f"{prefix}{round(val):,}"
    if step >= 0.01:
        return f"{prefix}{val:,.2f}"
    return f"{prefix}{val:,.4f}"


def format_axis_tokens(val: float) -> str:
    """Format Y-axis tick values for tokens cleanly (dropping trailing .0)."""
    if val <= 0:
        return "0"
    for threshold, suffix in (
        (1e12, "T"),
        (1e9, "B"),
        (1e6, "M"),
        (1e3, "K"),
    ):
        if val >= threshold:
            scaled = val / threshold
            if abs(scaled - round(scaled)) < 1e-6:
                return f"{round(scaled):,}{suffix}"
            return f"{scaled:.1f}{suffix}"
    return f"{round(val):,}"


def aggregate_usage(data: dict[str, Any]) -> dict[str, Any]:
    """Build normalized daily series (active + calendar-filled), KPIs, and model totals."""
    prices = data.get("prices_per_million")
    if not isinstance(prices, dict):
        prices = {}
    raw_days = data.get("days")
    if not isinstance(raw_days, list):
        raw_days = []

    day_map: dict[str, dict[str, Any]] = {}
    model_totals: dict[str, dict[str, float]] = {}
    day_source_totals: dict[str, dict[str, Any]] = {}

    for entry in raw_days:
        if not isinstance(entry, dict):
            continue
        day_str = str(entry.get("date") or "")[:10]
        if parse_iso_date(day_str) is None:
            continue

        rec = day_map.setdefault(
            day_str,
            {
                "date": day_str,
                "sessions": 0,
                "calls": 0.0,
                "input": 0.0,
                "uncached_input": 0.0,
                "cached": 0.0,
                "output": 0.0,
                "thoughts": 0.0,
                "tokens": 0.0,
                "cost_input": 0.0,
                "cost_cached": 0.0,
                "cost_output": 0.0,
                "cost_total": 0.0,
                "has_priced": False,
                "has_unpriced": False,
            },
        )
        rec["sessions"] += round(safe_float(entry.get("sessions")))

        models = entry.get("models")
        if isinstance(models, dict):
            for model_name, fields in models.items():
                if not isinstance(fields, dict):
                    continue
                m_key = str(model_name)
                inp = safe_float(fields.get("input"))
                cached = safe_float(fields.get("cached"))
                uncached = max(0.0, inp - cached)
                out = safe_float(fields.get("output"))
                thoughts = safe_float(fields.get("thoughts"))
                calls = safe_float(fields.get("calls"))
                (c_in, c_cache, c_out), has_price = resolve_model_costs_status(
                    fields, prices, m_key, day_str
                )
                c_total = c_in + c_cache + c_out
                tok_total = uncached + cached + out + thoughts

                rec["calls"] += calls
                rec["input"] += inp
                rec["uncached_input"] += uncached
                rec["cached"] += cached
                rec["output"] += out
                rec["thoughts"] += thoughts
                rec["tokens"] += tok_total
                rec["cost_input"] += c_in
                rec["cost_cached"] += c_cache
                rec["cost_output"] += c_out
                rec["cost_total"] += c_total
                if has_price:
                    rec["has_priced"] = True
                else:
                    rec["has_unpriced"] = True

                mt = model_totals.setdefault(
                    m_key,
                    {
                        "calls": 0.0,
                        "input": 0.0,
                        "cached": 0.0,
                        "output": 0.0,
                        "thoughts": 0.0,
                        "cost": 0.0,
                        "has_priced": 0.0,
                    },
                )
                mt["calls"] += calls
                mt["input"] += inp
                mt["cached"] += cached
                mt["output"] += out
                mt["thoughts"] += thoughts
                mt["cost"] += c_total
                if has_price:
                    mt["has_priced"] = 1.0

        day_sources = entry.get("sources")
        if isinstance(day_sources, dict):
            for src_name, sfields in day_sources.items():
                if not isinstance(sfields, dict):
                    continue
                s_key = str(src_name)
                s_inp = safe_float(sfields.get("input"))
                s_cached = safe_float(sfields.get("cached"))
                s_out = safe_float(sfields.get("output"))
                s_thoughts = safe_float(sfields.get("thoughts"))
                s_calls = safe_float(sfields.get("calls"))
                s_sessions = safe_float(sfields.get("sessions"))
                has_src_costs = (
                    isinstance(sfields.get("cost_input"), (int, float))
                    and isinstance(sfields.get("cost_cached"), (int, float))
                    and isinstance(sfields.get("cost_output"), (int, float))
                )
                s_cost = (
                    safe_float(sfields.get("cost_input"))
                    + safe_float(sfields.get("cost_cached"))
                    + safe_float(sfields.get("cost_output"))
                )
                rec[f"source_cost_{s_key}"] = rec.get(f"source_cost_{s_key}", 0.0) + s_cost

                st = day_source_totals.setdefault(
                    s_key,
                    {
                        "source": s_key,
                        "label": str(sfields.get("label") or format_source_label(s_key)),
                        "sessions": 0.0,
                        "calls": 0.0,
                        "input": 0.0,
                        "cached": 0.0,
                        "output": 0.0,
                        "thoughts": 0.0,
                        "cost": 0.0,
                        "has_priced": 0.0,
                    },
                )
                st["sessions"] += s_sessions
                st["calls"] += s_calls
                st["input"] += s_inp
                st["cached"] += s_cached
                st["output"] += s_out
                st["thoughts"] += s_thoughts
                st["cost"] += s_cost
                if has_src_costs:
                    st["has_priced"] = 1.0

    active_dates = sorted(day_map.keys())
    calendar_days: list[dict[str, Any]] = []
    if active_dates:
        first_date = dt.date.fromisoformat(active_dates[0])
        last_date = dt.date.fromisoformat(active_dates[-1])
        cur = first_date
        while cur <= last_date:
            d_str = cur.isoformat()
            if d_str in day_map:
                calendar_days.append(day_map[d_str])
            else:
                calendar_days.append(
                    {
                        "date": d_str,
                        "sessions": 0,
                        "calls": 0.0,
                        "input": 0.0,
                        "uncached_input": 0.0,
                        "cached": 0.0,
                        "output": 0.0,
                        "thoughts": 0.0,
                        "tokens": 0.0,
                        "cost_input": 0.0,
                        "cost_cached": 0.0,
                        "cost_output": 0.0,
                        "cost_total": 0.0,
                    }
                )
            cur += dt.timedelta(days=1)

    generated_date = parse_iso_date(str(data.get("generated") or ""))
    newest_date = dt.date.fromisoformat(active_dates[-1]) if active_dates else None
    oldest_date = dt.date.fromisoformat(active_dates[0]) if active_dates else None

    # Anchor today / last 7 days to generated date if >= newest data date, else newest date
    if generated_date and newest_date:
        today_date = max(generated_date, newest_date)
    else:
        today_date = newest_date or generated_date

    def sum_matching(pred) -> tuple[float, float]:
        cost = 0.0
        toks = 0.0
        for d_str, rec in day_map.items():
            d_obj = dt.date.fromisoformat(d_str)
            if pred(d_obj):
                cost += rec["cost_total"]
                toks += rec["tokens"]
        return (cost, toks)

    if today_date is not None:
        today_cost, today_tokens = sum_matching(lambda d: d == today_date)
        seven_start = today_date - dt.timedelta(days=6)
        week_cost, week_tokens = sum_matching(lambda d: seven_start <= d <= today_date)
        today_scope = format_short_date(today_date)
        week_scope = format_date_range(seven_start, today_date)
    else:
        today_cost, today_tokens, today_scope = 0.0, 0.0, "No data"
        week_cost, week_tokens, week_scope = 0.0, 0.0, "No data"

    if newest_date is not None:
        month_cost, month_tokens = sum_matching(
            lambda d: d.year == newest_date.year and d.month == newest_date.month
        )
        month_scope = format_month_label(newest_date)
        all_cost, all_tokens = sum_matching(lambda _: True)
        all_scope = format_date_range(oldest_date, newest_date) if oldest_date else ""
    else:
        month_cost, month_tokens, month_scope = 0.0, 0.0, "No data"
        all_cost, all_tokens, all_scope = 0.0, 0.0, "No data"

    kpis = [
        {
            "label": "Estimated cost today",
            "cost": today_cost,
            "tokens": today_tokens,
            "scope": today_scope,
        },
        {
            "label": "Estimated cost last 7 days",
            "cost": week_cost,
            "tokens": week_tokens,
            "scope": week_scope,
        },
        {
            "label": "Estimated cost this month",
            "cost": month_cost,
            "tokens": month_tokens,
            "scope": month_scope,
        },
        {
            "label": "Estimated cost all time",
            "cost": all_cost,
            "tokens": all_tokens,
            "scope": all_scope,
        },
    ]

    models_sorted = sorted(
        (
            {"model": m, **vals}
            for m, vals in model_totals.items()
        ),
        key=lambda row: (-row["cost"], row["model"]),
    )

    raw_sources = data.get("sources")
    source_rows: list[dict[str, Any]] = []
    if isinstance(raw_sources, dict) and raw_sources:
        for src_name, sfields in raw_sources.items():
            if not isinstance(sfields, dict):
                continue
            s_key = str(src_name)
            has_src_costs = (
                isinstance(sfields.get("cost_input"), (int, float))
                and isinstance(sfields.get("cost_cached"), (int, float))
                and isinstance(sfields.get("cost_output"), (int, float))
            )
            s_cost = (
                safe_float(sfields.get("cost_input"))
                + safe_float(sfields.get("cost_cached"))
                + safe_float(sfields.get("cost_output"))
            )
            source_rows.append(
                {
                    "source": s_key,
                    "label": str(sfields.get("label") or format_source_label(s_key)),
                    "sessions": safe_float(sfields.get("sessions")),
                    "calls": safe_float(sfields.get("calls")),
                    "input": safe_float(sfields.get("input")),
                    "cached": safe_float(sfields.get("cached")),
                    "output": safe_float(sfields.get("output")),
                    "thoughts": safe_float(sfields.get("thoughts")),
                    "cost": s_cost,
                    "has_priced": 1.0 if has_src_costs else 0.0,
                }
            )
    elif day_source_totals:
        source_rows = list(day_source_totals.values())

    sources_sorted = sorted(
        source_rows,
        key=lambda row: (-row["cost"], -row["calls"], row["source"]),
    )
    active_days_desc = [day_map[d] for d in reversed(active_dates)]

    return {
        "calendar_days": calendar_days,
        "active_days_desc": active_days_desc,
        "models": models_sorted,
        "sources": sources_sorted,
        "kpis": kpis,
    }


def svg_rounded_top_path_d(
    x: float, y: float, w: float, h: float, radius: float
) -> str:
    """Return an SVG path 'd' string with rounded top corners and flat bottom."""
    r = min(radius, h, w / 2.0)
    x0, y0 = x, y
    x1, y1 = x + w, y + h
    if r < 0.35:
        return (
            f"M {x0:.2f},{y1:.2f} "
            f"L {x0:.2f},{y0:.2f} "
            f"L {x1:.2f},{y0:.2f} "
            f"L {x1:.2f},{y1:.2f} Z"
        )
    return (
        f"M {x0:.2f},{y1:.2f} "
        f"L {x0:.2f},{y0 + r:.2f} "
        f"A {r:.2f},{r:.2f} 0 0 1 {x0 + r:.2f},{y0:.2f} "
        f"L {x1 - r:.2f},{y0:.2f} "
        f"A {r:.2f},{r:.2f} 0 0 1 {x1:.2f},{y0 + r:.2f} "
        f"L {x1:.2f},{y1:.2f} Z"
    )


def render_stacked_bar_svg(
    calendar_days: list[dict[str, Any]],
    chart_id: str,
    aria_label: str,
    series: list[tuple[str, str, str]],
    is_currency: bool,
    currency: str,
) -> str:
    """Render a responsive inline SVG stacked bar chart with gridlines and hover targets.

    series: list of (field_key, display_label, css_class) from bottom to top.
    """
    if not calendar_days:
        return '<p class="empty-state">No usage data recorded.</p>'

    vb_w = 1000.0
    vb_h = 280.0
    pad_left = 68.0
    pad_right = 16.0
    pad_top = 14.0
    pad_bottom = 36.0
    plot_w = vb_w - pad_left - pad_right
    plot_h = vb_h - pad_top - pad_bottom
    y_base = pad_top + plot_h

    totals = [
        sum(max(0.0, float(day.get(field, 0.0))) for field, _, _ in series)
        for day in calendar_days
    ]
    max_val = max(totals) if totals else 0.0
    y_top, ticks = compute_nice_ticks(max_val, is_currency=is_currency)
    step = ticks[1] - ticks[0] if len(ticks) >= 2 else y_top

    n = len(calendar_days)
    slot_w = plot_w / n
    bar_w = min(max(2.0, slot_w * 0.62), 54.0)
    # Keep X-axis labels cleanly spaced (~64px minimum spacing per label)
    max_labels = max(2, int(plot_w // 64))
    label_stride = max(1, math.ceil(n / max_labels))

    clip_defs: list[str] = []
    bar_parts: list[str] = []

    for idx, day in enumerate(calendar_days):
        slot_x = pad_left + idx * slot_w
        bar_x = slot_x + (slot_w - bar_w) / 2.0
        cx = slot_x + slot_w / 2.0
        d_str = day["date"]
        d_obj = dt.date.fromisoformat(d_str)
        day_total = totals[idx]

        if is_currency:
            total_text = format_money(day_total, currency)
        else:
            total_text = f"{format_tokens(day_total)} tokens"
        sess_n = int(day["sessions"])
        sess_word = "session" if sess_n == 1 else "sessions"
        col_aria = f"{d_str}: {total_text}, {sess_n} {sess_word}"

        bar_parts.append(
            f'<g class="chart-col" tabindex="0" '
            f'data-chart="{html.escape(chart_id, quote=True)}" '
            f'data-date="{html.escape(d_str, quote=True)}" '
            f'aria-label="{html.escape(col_aria, quote=True)}">'
        )
        # Full-slot transparent hit target prevents tooltip flicker between adjacent days
        bar_parts.append(
            f'<rect class="chart-col-hit" x="{slot_x:.2f}" y="{pad_top:.2f}" '
            f'width="{slot_w:.2f}" height="{plot_h:.2f}" />'
        )
        # Inset hover highlight surface matching Astryx radius-inner (6px)
        bar_parts.append(
            f'<rect class="chart-col-hover" x="{slot_x + 2:.2f}" y="{pad_top:.2f}" '
            f'width="{max(1.0, slot_w - 4):.2f}" height="{plot_h:.2f}" rx="6" />'
        )

        if day_total > 0 and y_top > 0:
            raw_total_h = (day_total / y_top) * plot_h
            # Keep strictly positive days visible as at least a 2px sliver on the baseline
            render_total_h = max(2.0, raw_total_h)
            scale_factor = render_total_h / day_total
            bar_top_y = y_base - render_total_h
            bar_path_d = svg_rounded_top_path_d(
                bar_x, bar_top_y, bar_w, render_total_h, radius=3.0
            )
            clip_id = f"clip-{chart_id}-{idx}"
            clip_defs.append(
                f'<clipPath id="{html.escape(clip_id, quote=True)}">'
                f'<path d="{bar_path_d}" />'
                f"</clipPath>"
            )

            seg_rects: list[str] = []
            y_cursor = y_base
            for field, _, css_cls in series:
                val = float(day.get(field, 0.0))
                if val <= 0:
                    continue
                seg_h = val * scale_factor
                seg_y = y_cursor - seg_h
                if seg_h >= 0.05:
                    seg_rects.append(
                        f'<rect class="bar-seg {css_cls}" x="{bar_x:.2f}" '
                        f'y="{seg_y:.2f}" width="{bar_w:.2f}" height="{seg_h:.2f}" />'
                    )
                y_cursor = seg_y

            bar_parts.append(
                f'<g clip-path="url(#{html.escape(clip_id, quote=True)})">'
                f'{"".join(seg_rects)}'
                f"</g>"
            )
            # Single subtle hairline silhouette around the whole bar keeps thin slices crisp
            bar_parts.append(f'<path class="bar-outline" d="{bar_path_d}" />')

        bar_parts.append("</g>")

        # X-axis date label
        show_label = (idx % label_stride == 0) or (
            idx == n - 1 and (n - 1) % label_stride >= max(1, label_stride // 2)
        )
        if show_label:
            bar_parts.append(
                f'<text class="axis-label axis-x" x="{cx:.2f}" '
                f'y="{y_base + 20:.2f}" text-anchor="middle">'
                f"{html.escape(format_short_date(d_obj))}</text>"
            )

    parts: list[str] = [
        f'<svg class="bar-chart" viewBox="0 0 {int(vb_w)} {int(vb_h)}" '
        f'width="100%" role="img" aria-label="{html.escape(aria_label, quote=True)}">'
    ]
    if clip_defs:
        parts.append(f'<defs>{"".join(clip_defs)}</defs>')

    # Gridlines and Y-axis tick labels
    parts.append('<g class="chart-grid" aria-hidden="true">')
    for tick in ticks:
        ratio = tick / y_top if y_top > 0 else 0.0
        y = y_base - ratio * plot_h
        line_cls = "grid-line grid-baseline" if tick == 0 else "grid-line"
        parts.append(
            f'<line class="{line_cls}" x1="{pad_left:.2f}" y1="{y:.2f}" '
            f'x2="{vb_w - pad_right:.2f}" y2="{y:.2f}" />'
        )
        label = (
            format_axis_money(tick, step, currency)
            if is_currency
            else format_axis_tokens(tick)
        )
        parts.append(
            f'<text class="axis-label axis-y" x="{pad_left - 10:.2f}" '
            f'y="{y + 4:.2f}" text-anchor="end">{html.escape(label)}</text>'
        )
    parts.append("</g>")

    parts.append('<g class="chart-bars">')
    parts.extend(bar_parts)
    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


def render_legend(items: list[tuple[str, str]]) -> str:
    """Render a compact horizontal legend using (label, swatch_css_class) pairs."""
    spans = [
        f'<span class="legend-item">'
        f'<span class="swatch {html.escape(cls, quote=True)}" aria-hidden="true"></span>'
        f"<span>{html.escape(label)}</span>"
        f"</span>"
        for label, cls in items
    ]
    return f'<div class="chart-legend" aria-label="Chart legend">{"".join(spans)}</div>'


def render_kpi_row(kpis: list[dict[str, Any]], currency: str) -> str:
    """Render the 4-card KPI grid."""
    cards: list[str] = []
    for item in kpis:
        cost_str = format_money(item["cost"], currency)
        tok_str = format_tokens(item["tokens"])
        exact_toks = f"{format_int(item['tokens'])} tokens"
        scope = item["scope"]
        scope_html = (
            f' <span class="sep" aria-hidden="true">&middot;</span> '
            f'<span>{html.escape(scope)}</span>'
            if scope
            else ""
        )
        cards.append(
            f'<article class="card kpi-card">'
            f'<div class="kpi-label">{html.escape(item["label"])}</div>'
            f'<div class="kpi-value">{html.escape(cost_str)}</div>'
            f'<div class="kpi-sub" title="{html.escape(exact_toks, quote=True)}">'
            f"<span>{html.escape(tok_str)} tokens</span>{scope_html}"
            f"</div>"
            f"</article>"
        )
    return f'<section class="kpi-grid" aria-label="Usage summary">{"".join(cards)}</section>'


def render_source_table(sources: list[dict[str, Any]], currency: str) -> str:
    """Render the By source table with a Totals footer row."""
    if not sources:
        return '<p class="empty-state">No source usage recorded.</p>'

    rows_html: list[str] = []
    tot_sessions = tot_calls = tot_in = tot_cached = tot_out = tot_thoughts = tot_cost = 0.0
    any_priced = False

    for row in sources:
        tot_sessions += row["sessions"]
        tot_calls += row["calls"]
        tot_in += row["input"]
        tot_cached += row["cached"]
        tot_out += row["output"]
        tot_thoughts += row["thoughts"]
        row_priced = bool(row.get("has_priced", 1.0))
        if row_priced:
            any_priced = True
            tot_cost += row["cost"]
            cost_display = format_money(row["cost"], currency)
        else:
            cost_display = "no price"

        src_key = str(row["source"])
        src_label = str(row.get("label") or format_source_label(src_key))
        if src_label == src_key:
            source_cell = f'<code>{html.escape(src_key)}</code>'
        else:
            source_cell = (
                f'{html.escape(src_label)} '
                f'<code>{html.escape(src_key)}</code>'
            )

        rows_html.append(
            "<tr>"
            f'<td class="col-model">{source_cell}</td>'
            f'<td class="num">{html.escape(format_int(row["sessions"]))}</td>'
            f'<td class="num">{html.escape(format_int(row["calls"]))}</td>'
            f'<td class="num" title="{html.escape(format_int(row["input"]), quote=True)}">{html.escape(format_tokens(row["input"]))}</td>'
            f'<td class="num" title="{html.escape(format_int(row["cached"]), quote=True)}">{html.escape(format_tokens(row["cached"]))}</td>'
            f'<td class="num" title="{html.escape(format_int(row["output"]), quote=True)}">{html.escape(format_tokens(row["output"]))}</td>'
            f'<td class="num" title="{html.escape(format_int(row["thoughts"]), quote=True)}">{html.escape(format_tokens(row["thoughts"]))}</td>'
            f'<td class="num col-cost">{html.escape(cost_display)}</td>'
            "</tr>"
        )

    tot_cost_display = (
        format_money(tot_cost, currency)
        if any_priced or tot_calls == 0
        else "no price"
    )
    footer_html = (
        "<tfoot><tr>"
        '<th scope="row">Total</th>'
        f'<td class="num">{html.escape(format_int(tot_sessions))}</td>'
        f'<td class="num">{html.escape(format_int(tot_calls))}</td>'
        f'<td class="num" title="{html.escape(format_int(tot_in), quote=True)}">{html.escape(format_tokens(tot_in))}</td>'
        f'<td class="num" title="{html.escape(format_int(tot_cached), quote=True)}">{html.escape(format_tokens(tot_cached))}</td>'
        f'<td class="num" title="{html.escape(format_int(tot_out), quote=True)}">{html.escape(format_tokens(tot_out))}</td>'
        f'<td class="num" title="{html.escape(format_int(tot_thoughts), quote=True)}">{html.escape(format_tokens(tot_thoughts))}</td>'
        f'<td class="num col-cost">{html.escape(tot_cost_display)}</td>'
        "</tr></tfoot>"
    )

    return (
        '<div class="table-wrap">'
        '<table class="data-table">'
        "<thead><tr>"
        '<th scope="col">Source</th>'
        '<th scope="col" class="num">Sessions</th>'
        '<th scope="col" class="num">Calls</th>'
        '<th scope="col" class="num">Input</th>'
        '<th scope="col" class="num">Cached</th>'
        '<th scope="col" class="num">Output</th>'
        '<th scope="col" class="num">Thinking</th>'
        '<th scope="col" class="num">Estimated cost</th>'
        "</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        f"{footer_html}"
        "</table>"
        "</div>"
    )


def render_model_table(models: list[dict[str, Any]], currency: str) -> str:
    """Render the By model table with a Totals footer row."""
    if not models:
        return '<p class="empty-state">No model usage recorded.</p>'

    rows_html: list[str] = []
    tot_calls = tot_in = tot_cached = tot_out = tot_thoughts = tot_cost = 0.0
    any_priced = False

    for row in models:
        tot_calls += row["calls"]
        tot_in += row["input"]
        tot_cached += row["cached"]
        tot_out += row["output"]
        tot_thoughts += row["thoughts"]
        row_priced = bool(row.get("has_priced", 1.0))
        if row_priced:
            any_priced = True
            tot_cost += row["cost"]
            cost_display = format_money(row["cost"], currency)
        else:
            cost_display = "no price"

        rows_html.append(
            "<tr>"
            f'<td class="col-model"><code>{html.escape(row["model"])}</code></td>'
            f'<td class="num">{html.escape(format_int(row["calls"]))}</td>'
            f'<td class="num" title="{html.escape(format_int(row["input"]), quote=True)}">{html.escape(format_tokens(row["input"]))}</td>'
            f'<td class="num" title="{html.escape(format_int(row["cached"]), quote=True)}">{html.escape(format_tokens(row["cached"]))}</td>'
            f'<td class="num" title="{html.escape(format_int(row["output"]), quote=True)}">{html.escape(format_tokens(row["output"]))}</td>'
            f'<td class="num" title="{html.escape(format_int(row["thoughts"]), quote=True)}">{html.escape(format_tokens(row["thoughts"]))}</td>'
            f'<td class="num col-cost">{html.escape(cost_display)}</td>'
            "</tr>"
        )

    tot_cost_display = (
        format_money(tot_cost, currency)
        if any_priced or tot_calls == 0
        else "no price"
    )
    footer_html = (
        "<tfoot><tr>"
        '<th scope="row">Total</th>'
        f'<td class="num">{html.escape(format_int(tot_calls))}</td>'
        f'<td class="num" title="{html.escape(format_int(tot_in), quote=True)}">{html.escape(format_tokens(tot_in))}</td>'
        f'<td class="num" title="{html.escape(format_int(tot_cached), quote=True)}">{html.escape(format_tokens(tot_cached))}</td>'
        f'<td class="num" title="{html.escape(format_int(tot_out), quote=True)}">{html.escape(format_tokens(tot_out))}</td>'
        f'<td class="num" title="{html.escape(format_int(tot_thoughts), quote=True)}">{html.escape(format_tokens(tot_thoughts))}</td>'
        f'<td class="num col-cost">{html.escape(tot_cost_display)}</td>'
        "</tr></tfoot>"
    )

    return (
        '<div class="table-wrap">'
        '<table class="data-table">'
        "<thead><tr>"
        '<th scope="col">Model</th>'
        '<th scope="col" class="num">Calls</th>'
        '<th scope="col" class="num">Input</th>'
        '<th scope="col" class="num">Cached</th>'
        '<th scope="col" class="num">Output</th>'
        '<th scope="col" class="num">Thinking</th>'
        '<th scope="col" class="num">Estimated cost</th>'
        "</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        f"{footer_html}"
        "</table>"
        "</div>"
    )


def render_day_table(active_days_desc: list[dict[str, Any]], currency: str) -> str:
    """Render the By day table ordered newest first."""
    if not active_days_desc:
        return '<p class="empty-state">No daily usage recorded.</p>'

    rows_html: list[str] = []
    for day in active_days_desc:
        if day["calls"] > 0 and not day.get("has_priced", True):
            day_cost_display = "no price"
        else:
            day_cost_display = format_money(day["cost_total"], currency)
        rows_html.append(
            "<tr>"
            f'<td class="col-date">{html.escape(day["date"])}</td>'
            f'<td class="num">{html.escape(format_int(day["sessions"]))}</td>'
            f'<td class="num">{html.escape(format_int(day["calls"]))}</td>'
            f'<td class="num" title="{html.escape(format_int(day["tokens"]), quote=True)}">{html.escape(format_tokens(day["tokens"]))}</td>'
            f'<td class="num col-cost">{html.escape(day_cost_display)}</td>'
            "</tr>"
        )

    return (
        '<div class="table-wrap">'
        '<table class="data-table">'
        "<thead><tr>"
        '<th scope="col">Date</th>'
        '<th scope="col" class="num">Sessions</th>'
        '<th scope="col" class="num">Calls</th>'
        '<th scope="col" class="num">Tokens</th>'
        '<th scope="col" class="num">Estimated cost</th>'
        "</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        "</table>"
        "</div>"
    )


CSS = """
:root {
  color-scheme: light dark;

  /* Astryx Neutral light theme tokens */
  --color-background-surface: #ffffff;
  --color-background-body: #f1f1f1;
  --color-background-card: #ffffff;
  --color-background-popover: #ffffff;
  --color-background-muted: #f1f1f1;
  --color-accent: #1b1b1b;
  --color-accent-muted: #d4d4d4;
  --color-neutral: #0000000f;
  --color-overlay-hover: #0000000d;
  --color-overlay-pressed: #0000001a;
  --color-text-primary: #000000;
  --color-text-secondary: #474747;
  --color-text-disabled: #919191;
  --color-text-accent: #1b1b1b;
  --color-on-accent: #ffffff;
  --color-border: #00000014;
  --color-border-emphasized: #d4d4d4;
  --shadow-low: 0 2px 4px oklch(0 0 0 / 5%), 0 4px 8px oklch(0 0 0 / 10%);
  --shadow-med: 0 2px 4px oklch(0 0 0 / 5%), 0 4px 12px oklch(0 0 0 / 10%);

  /* Categorical tokens (blue, teal, orange, purple) */
  --color-background-blue: #b9d7ff;
  --color-border-blue: #a1caff;
  --color-icon-blue: #003978;
  --color-text-blue: #003978;

  --color-background-teal: #a9e2d6;
  --color-border-teal: #90d7c8;
  --color-icon-teal: #00463d;
  --color-text-teal: #00463d;

  --color-background-orange: #ffc7a1;
  --color-border-orange: #ffc7a1;
  --color-icon-orange: #622700;
  --color-text-orange: #622700;

  --color-background-purple: #f7d5ff;
  --color-border-purple: #f3bfff;
  --color-icon-purple: #5c0e6c;
  --color-text-purple: #5c0e6c;

  /* Chart series semantic mappings */
  --series-input-fill: var(--color-border-blue);
  --series-cached-fill: var(--color-border-teal);
  --series-output-fill: var(--color-border-orange);
  --series-thinking-fill: var(--color-border-purple);

  /* Typography */
  --font-sans: Figtree, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --font-mono: ui-monospace, "SF Mono", Monaco, Consolas, "Liberation Mono", "Courier New", monospace;

  /* Spacing (4px step scale in rem) */
  --spacing-0-5: 0.125rem;
  --spacing-1: 0.25rem;
  --spacing-1-5: 0.375rem;
  --spacing-2: 0.5rem;
  --spacing-3: 0.75rem;
  --spacing-4: 1rem;
  --spacing-5: 1.25rem;
  --spacing-6: 1.5rem;
  --spacing-8: 2rem;

  /* Shape & borders */
  --radius-inner: 0.375rem;
  --radius-element: 0.625rem;
  --radius-container: 0.75rem;
  --radius-full: 9999px;
  --border-width: 1px;
  --focus-outline-width: 2px;
  --focus-outline-offset: 3px;
}

@media (prefers-color-scheme: dark) {
  :root {
    --color-background-surface: #262626;
    --color-background-body: #1b1b1b;
    --color-background-card: #1b1b1b;
    --color-background-popover: #1b1b1b;
    --color-background-muted: #1b1b1b;
    --color-accent: #f1f1f1;
    --color-accent-muted: #474747;
    --color-neutral: #ffffff1a;
    --color-overlay-hover: #ffffff0d;
    --color-overlay-pressed: #ffffff1a;
    --color-text-primary: #ffffff;
    --color-text-secondary: #9e9e9e;
    --color-text-disabled: #525252;
    --color-text-accent: #f1f1f1;
    --color-on-accent: #111111;
    --color-border: #ffffff1a;
    --color-border-emphasized: #525252;
    --shadow-low: 0 2px 4px oklch(0 0 0 / 25%), 0 4px 8px oklch(0 0 0 / 40%), inset 0 0 0 1px oklch(1 0 0 / 8%);
    --shadow-med: 0 2px 4px oklch(0 0 0 / 35%), 0 4px 12px oklch(0 0 0 / 50%), inset 0 0 0 1px oklch(1 0 0 / 12%);

    --color-background-blue: #253c5a;
    --color-border-blue: #5aa0f8;
    --color-icon-blue: #88bcff;
    --color-text-blue: #a1caff;

    --color-background-teal: #28413c;
    --color-border-teal: #4fb1a0;
    --color-icon-teal: #81c9bb;
    --color-text-teal: #90d7c8;

    --color-background-orange: #503424;
    --color-border-orange: #df843f;
    --color-icon-orange: #ff9e55;
    --color-text-orange: #ffb37e;

    --color-background-purple: #4a2f51;
    --color-border-purple: #d885eb;
    --color-icon-purple: #e496f6;
    --color-text-purple: #eaacf8;
  }
}

*, *::before, *::after {
  box-sizing: border-box;
}

body {
  margin: 0;
  background-color: var(--color-background-body);
  color: var(--color-text-primary);
  font-family: var(--font-sans);
  font-size: 14px;
  line-height: 20px;
  font-weight: 400;
  -webkit-font-smoothing: antialiased;
}

a {
  color: var(--color-text-accent);
  text-decoration: underline;
  text-underline-offset: 2px;
  text-decoration-color: var(--color-border-emphasized);
  transition: text-decoration-color 125ms ease;
}

a:hover {
  text-decoration-color: var(--color-accent);
}

a:focus-visible,
.chart-col:focus-visible {
  outline: var(--focus-outline-width) solid var(--color-accent);
  outline-offset: var(--focus-outline-offset);
}

.page {
  max-width: 1100px;
  margin: 0 auto;
  padding: var(--spacing-8) var(--spacing-6);
  display: flex;
  flex-direction: column;
  gap: var(--spacing-6);
}

.page-header {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-1);
}

.page-title {
  margin: 0;
  font-size: 24px;
  line-height: 32px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--color-text-primary);
}

.supporting-line {
  margin: 0;
  font-size: 12px;
  line-height: 20px;
  font-weight: 400;
  color: var(--color-text-secondary);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--spacing-1-5);
}

.sep {
  color: var(--color-text-disabled);
}

.card {
  background-color: var(--color-background-card);
  border: var(--border-width) solid var(--color-border);
  border-radius: var(--radius-container);
  padding: var(--spacing-3);
}

/* KPI grid */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: var(--spacing-4);
}

.kpi-card {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-1);
}

.kpi-label {
  font-size: 12px;
  line-height: 20px;
  font-weight: 500;
  color: var(--color-text-secondary);
}

.kpi-value {
  font-size: 24px;
  line-height: 32px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--color-text-primary);
  font-variant-numeric: tabular-nums;
}

.kpi-sub {
  font-size: 12px;
  line-height: 20px;
  font-weight: 400;
  color: var(--color-text-secondary);
  font-variant-numeric: tabular-nums;
}

/* Section cards */
.section-card {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-3);
}

.section-header {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: var(--spacing-2) var(--spacing-4);
}

.section-heading-group {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-0-5);
}

.section-title {
  margin: 0;
  font-size: 20px;
  line-height: 28px;
  font-weight: 600;
  color: var(--color-text-primary);
}

.section-note {
  margin: 0;
  font-size: 12px;
  line-height: 20px;
  color: var(--color-text-secondary);
}

/* Legend */
.chart-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--spacing-3);
  font-size: 12px;
  line-height: 20px;
  color: var(--color-text-secondary);
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: var(--spacing-1-5);
}

.swatch {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 3px;
  flex-shrink: 0;
  border: 1px solid var(--color-border);
}

.swatch.series-input {
  background-color: var(--series-input-fill);
}

.swatch.series-cached {
  background-color: var(--series-cached-fill);
}

.swatch.series-output {
  background-color: var(--series-output-fill);
}

.swatch.series-thinking {
  background-color: var(--series-thinking-fill);
}

/* SVG stacked bar charts */
.chart-wrap {
  width: 100%;
}

.bar-chart {
  display: block;
  width: 100%;
  height: auto;
  overflow: visible;
}

.grid-line {
  stroke: var(--color-border);
  stroke-width: 1;
}

.grid-baseline {
  stroke: var(--color-border-emphasized);
}

.axis-label {
  fill: var(--color-text-secondary);
  font-family: var(--font-sans);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  user-select: none;
}

.chart-col {
  cursor: pointer;
}

.chart-col-hit {
  fill: transparent;
}

.chart-col-hover {
  fill: transparent;
  pointer-events: none;
  transition: fill 125ms ease;
}

.chart-col:hover .chart-col-hover,
.chart-col:focus-visible .chart-col-hover,
.chart-col.is-active .chart-col-hover {
  fill: var(--color-overlay-hover);
}

.bar-seg {
  pointer-events: none;
  stroke: none;
}

.bar-seg.series-input {
  fill: var(--series-input-fill);
}

.bar-seg.series-cached {
  fill: var(--series-cached-fill);
}

.bar-seg.series-output {
  fill: var(--series-output-fill);
}

.bar-seg.series-thinking {
  fill: var(--series-thinking-fill);
}

.bar-outline {
  fill: none;
  stroke: var(--color-border);
  stroke-width: 1;
  pointer-events: none;
}

/* Tables */
.table-wrap {
  width: 100%;
  overflow-x: auto;
}

.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
  line-height: 20px;
}

.data-table th,
.data-table td {
  padding: var(--spacing-2) var(--spacing-3);
  text-align: left;
  border-bottom: var(--border-width) solid var(--color-border);
  white-space: nowrap;
}

.data-table th:first-child,
.data-table td:first-child {
  padding-left: var(--spacing-2);
}

.data-table th:last-child,
.data-table td:last-child {
  padding-right: var(--spacing-2);
}

.data-table thead th {
  font-size: 12px;
  line-height: 20px;
  font-weight: 500;
  color: var(--color-text-secondary);
  border-bottom-color: var(--color-border-emphasized);
}

.data-table tbody tr {
  transition: background-color 125ms ease;
}

.data-table tbody tr:hover {
  background-color: var(--color-overlay-hover);
}

.data-table tbody tr:last-child td {
  border-bottom: 0;
}

.data-table tfoot th,
.data-table tfoot td {
  font-weight: 600;
  border-top: var(--border-width) solid var(--color-border-emphasized);
  border-bottom: 0;
  padding-top: var(--spacing-2);
}

.data-table .num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.col-model code {
  font-family: var(--font-mono);
  font-size: 14px;
  line-height: 20px;
  color: var(--color-text-primary);
}

.col-date {
  font-variant-numeric: tabular-nums;
}

.col-cost {
  font-weight: 500;
}

.empty-state {
  margin: 0;
  padding: var(--spacing-4) var(--spacing-2);
  font-size: 14px;
  line-height: 20px;
  color: var(--color-text-secondary);
}

/* Floating chart tooltip (Astryx Neutral popover) */
.chart-tooltip {
  position: fixed;
  top: 0;
  left: 0;
  z-index: 1000;
  min-width: 224px;
  max-width: 290px;
  background-color: var(--color-background-popover);
  background-clip: padding-box;
  color: var(--color-text-primary);
  border: var(--border-width) solid var(--color-border);
  border-radius: var(--radius-container);
  box-shadow: var(--shadow-med);
  padding: var(--spacing-3);
  pointer-events: none;
  font-size: 12px;
  line-height: 20px;
  opacity: 0;
  visibility: hidden;
  transition: opacity 125ms ease;
}

@media (prefers-color-scheme: dark) {
  .chart-tooltip {
    border-color: transparent;
  }
}

.chart-tooltip.is-visible {
  opacity: 1;
  visibility: visible;
}

.tt-header {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: var(--spacing-3);
  margin-bottom: var(--spacing-2);
}

.tt-date {
  font-size: 14px;
  line-height: 20px;
  font-weight: 600;
  color: var(--color-text-primary);
  font-variant-numeric: tabular-nums;
}

.tt-sessions {
  font-size: 12px;
  line-height: 20px;
  color: var(--color-text-secondary);
  font-variant-numeric: tabular-nums;
}

.tt-rows {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-1);
}

.tt-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--spacing-3);
}

.tt-label {
  display: inline-flex;
  align-items: center;
  gap: var(--spacing-1-5);
  color: var(--color-text-secondary);
}

.tt-val {
  color: var(--color-text-primary);
  font-variant-numeric: tabular-nums;
  font-weight: 500;
}

.tt-divider {
  height: 1px;
  background-color: var(--color-border);
  margin: var(--spacing-2) 0;
}

.tt-total .tt-label {
  color: var(--color-text-primary);
  font-weight: 600;
}

.tt-total .tt-val {
  font-weight: 600;
}

.tt-meta {
  margin-top: var(--spacing-1);
  color: var(--color-text-secondary);
  font-variant-numeric: tabular-nums;
}

.tt-empty {
  color: var(--color-text-secondary);
}

@media (max-width: 860px) {
  .kpi-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 560px) {
  .page {
    padding: var(--spacing-5) var(--spacing-4);
  }

  .kpi-grid {
    grid-template-columns: 1fr;
  }
}

@media (prefers-reduced-motion: reduce) {
  a,
  .chart-col-hover,
  .data-table tbody tr,
  .chart-tooltip {
    transition: none;
  }
}
"""


JS = """
(function () {
  "use strict";

  var dataEl = document.getElementById("usage-data");
  var tooltipEl = document.getElementById("chart-tooltip");
  if (!dataEl || !tooltipEl) {
    return;
  }

  var rawData;
  try {
    rawData = JSON.parse(dataEl.textContent || "{}");
  } catch (err) {
    return;
  }

  if (!rawData || typeof rawData !== "object") {
    return;
  }

  var currency = typeof rawData.currency === "string" && rawData.currency ? rawData.currency.toUpperCase() : "USD";
  var prices = rawData.prices_per_million && typeof rawData.prices_per_million === "object"
    ? rawData.prices_per_million
    : {};

  function safeNum(v) {
    return typeof v === "number" && Number.isFinite(v) ? v : 0;
  }

  function lookupPrice(model, dayStr) {
    var rows = prices[model];
    if (!Array.isArray(rows) || rows.length === 0) {
      return null;
    }
    var applicable = rows.filter(function (r) {
      return Array.isArray(r) && r.length >= 4 && typeof r[0] === "string" && r[0] <= dayStr;
    });
    if (applicable.length === 0) {
      return null;
    }
    applicable.sort(function (a, b) {
      return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
    });
    var chosen = applicable[applicable.length - 1];
    return [safeNum(chosen[1]), safeNum(chosen[2]), safeNum(chosen[3])];
  }

  function resolveCosts(fields, model, dayStr) {
    if (
      typeof fields.cost_input === "number" &&
      typeof fields.cost_cached === "number" &&
      typeof fields.cost_output === "number"
    ) {
      return [safeNum(fields.cost_input), safeNum(fields.cost_cached), safeNum(fields.cost_output)];
    }
    var p = lookupPrice(model, dayStr);
    if (!p) {
      return [safeNum(fields.cost_input), safeNum(fields.cost_cached), safeNum(fields.cost_output)];
    }
    var inp = safeNum(fields.input);
    var cached = safeNum(fields.cached);
    var out = safeNum(fields.output);
    var thoughts = safeNum(fields.thoughts);
    var uncached = Math.max(0, inp - cached);
    return [
      (uncached * p[0]) / 1e6,
      (cached * p[2]) / 1e6,
      ((out + thoughts) * p[1]) / 1e6
    ];
  }

  var dayIndex = Object.create(null);
  var rawDays = Array.isArray(rawData.days) ? rawData.days : [];
  for (var i = 0; i < rawDays.length; i += 1) {
    var entry = rawDays[i];
    if (!entry || typeof entry !== "object" || typeof entry.date !== "string") {
      continue;
    }
    var dStr = entry.date.slice(0, 10);
    if (!dayIndex[dStr]) {
      dayIndex[dStr] = {
        date: dStr,
        sessions: 0,
        calls: 0,
        uncached_input: 0,
        cached: 0,
        output: 0,
        thoughts: 0,
        tokens: 0,
        cost_input: 0,
        cost_cached: 0,
        cost_output: 0,
        cost_total: 0,
        sources: Object.create(null)
      };
    }
    var rec = dayIndex[dStr];
    rec.sessions += Math.round(safeNum(entry.sessions));
    var models = entry.models && typeof entry.models === "object" ? entry.models : {};
    var modelNames = Object.keys(models);
    for (var j = 0; j < modelNames.length; j += 1) {
      var mName = modelNames[j];
      var f = models[mName];
      if (!f || typeof f !== "object") {
        continue;
      }
      var inp = safeNum(f.input);
      var cached = safeNum(f.cached);
      var uncached = Math.max(0, inp - cached);
      var out = safeNum(f.output);
      var thoughts = safeNum(f.thoughts);
      var calls = safeNum(f.calls);
      var costs = resolveCosts(f, mName, dStr);

      rec.calls += calls;
      rec.uncached_input += uncached;
      rec.cached += cached;
      rec.output += out;
      rec.thoughts += thoughts;
      rec.tokens += uncached + cached + out + thoughts;
      rec.cost_input += costs[0];
      rec.cost_cached += costs[1];
      rec.cost_output += costs[2];
      rec.cost_total += costs[0] + costs[1] + costs[2];
    }
    var daySources = entry.sources && typeof entry.sources === "object" ? entry.sources : {};
    var srcNames = Object.keys(daySources);
    for (var sIdx = 0; sIdx < srcNames.length; sIdx += 1) {
      var sKey = srcNames[sIdx];
      var sf = daySources[sKey];
      if (!sf || typeof sf !== "object") {
        continue;
      }
      var sInp = safeNum(sf.input);
      var sCached = safeNum(sf.cached);
      var sUncached = Math.max(0, sInp - sCached);
      var sOut = safeNum(sf.output);
      var sThoughts = safeNum(sf.thoughts);
      var sCost = safeNum(sf.cost_input) + safeNum(sf.cost_cached) + safeNum(sf.cost_output);
      if (!rec.sources[sKey]) {
        rec.sources[sKey] = {
          label: typeof sf.label === "string" && sf.label ? sf.label : sKey,
          calls: 0,
          tokens: 0,
          cost: 0
        };
      }
      rec.sources[sKey].calls += safeNum(sf.calls);
      rec.sources[sKey].tokens += sUncached + sCached + sOut + sThoughts;
      rec.sources[sKey].cost += sCost;
    }
  }

  function getDayRecord(dateStr) {
    if (dayIndex[dateStr]) {
      return dayIndex[dateStr];
    }
    return {
      date: dateStr,
      sessions: 0,
      calls: 0,
      uncached_input: 0,
      cached: 0,
      output: 0,
      thoughts: 0,
      tokens: 0,
      cost_input: 0,
      cost_cached: 0,
      cost_output: 0,
      cost_total: 0,
      sources: Object.create(null)
    };
  }

  function formatMoney(val, detailedSmall) {
    var v = Math.abs(val) < 0.000001 ? 0 : val;
    var prefix = currency === "USD" ? "$" : currency + " ";
    if (detailedSmall && v > 0 && v < 0.005) {
      return "<" + prefix + "0.01";
    }
    var formatted = Math.abs(v).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2
    });
    return (v < 0 ? "-" : "") + prefix + formatted;
  }

  function formatTokens(val) {
    var n = Math.max(0, val);
    if (n >= 999950000000) {
      return (n / 1e12).toFixed(1) + "T";
    }
    if (n >= 999950000) {
      return (n / 1e9).toFixed(1) + "B";
    }
    if (n >= 999950) {
      return (n / 1e6).toFixed(1) + "M";
    }
    if (n >= 1000) {
      return (n / 1e3).toFixed(1) + "K";
    }
    return Math.round(n).toLocaleString("en-US");
  }

  function formatInt(val) {
    return Math.round(val).toLocaleString("en-US");
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (typeof text === "string") {
      node.textContent = text;
    }
    return node;
  }

  function buildRow(labelText, valText, swatchClass, extraRowClass) {
    var row = el("div", extraRowClass ? "tt-row " + extraRowClass : "tt-row");
    var label = el("span", "tt-label");
    if (swatchClass) {
      label.appendChild(el("span", "swatch " + swatchClass));
    }
    label.appendChild(document.createTextNode(labelText));
    row.appendChild(label);
    row.appendChild(el("span", "tt-val", valText));
    return row;
  }

  function renderTooltipContent(chartType, rec) {
    while (tooltipEl.firstChild) {
      tooltipEl.removeChild(tooltipEl.firstChild);
    }

    var header = el("div", "tt-header");
    header.appendChild(el("span", "tt-date", rec.date));
    var sessLabel = rec.sessions === 1 ? "1 session" : formatInt(rec.sessions) + " sessions";
    header.appendChild(el("span", "tt-sessions", sessLabel));
    tooltipEl.appendChild(header);

    var isEmpty = rec.sessions === 0 && rec.calls === 0 && rec.tokens === 0 && rec.cost_total === 0;
    if (isEmpty) {
      tooltipEl.appendChild(el("div", "tt-empty", "No usage recorded"));
      return;
    }

    var rows = el("div", "tt-rows");
    var srcKeys = rec.sources ? Object.keys(rec.sources) : [];
    var sourceSwatchMap = { "gemini-cli": "series-input", "pi": "series-thinking" };
    if (chartType === "source") {
      srcKeys.sort(function (a, b) {
        return rec.sources[b].cost - rec.sources[a].cost;
      });
      for (var si = 0; si < srcKeys.length; si += 1) {
        var sk = srcKeys[si];
        var sv = rec.sources[sk];
        rows.appendChild(
          buildRow(sv.label, formatMoney(sv.cost, true), sourceSwatchMap[sk] || "series-cached")
        );
      }
      tooltipEl.appendChild(rows);
      tooltipEl.appendChild(el("div", "tt-divider"));
      tooltipEl.appendChild(buildRow("Estimated cost", formatMoney(rec.cost_total, false), "", "tt-total"));
      var srcCallsWord = Math.round(rec.calls) === 1 ? "call" : "calls";
      tooltipEl.appendChild(
        el("div", "tt-meta", formatInt(rec.calls) + " " + srcCallsWord + " \u00b7 " + formatTokens(rec.tokens) + " tokens")
      );
    } else if (chartType === "cost") {
      rows.appendChild(buildRow("Uncached input", formatMoney(rec.cost_input, true), "series-input"));
      rows.appendChild(buildRow("Cached input", formatMoney(rec.cost_cached, true), "series-cached"));
      rows.appendChild(buildRow("Output + thinking", formatMoney(rec.cost_output, true), "series-output"));
      tooltipEl.appendChild(rows);
      tooltipEl.appendChild(el("div", "tt-divider"));
      tooltipEl.appendChild(buildRow("Estimated cost", formatMoney(rec.cost_total, false), "", "tt-total"));
      var callsWord = Math.round(rec.calls) === 1 ? "call" : "calls";
      tooltipEl.appendChild(
        el("div", "tt-meta", formatInt(rec.calls) + " " + callsWord + " \u00b7 " + formatTokens(rec.tokens) + " tokens")
      );
      if (srcKeys.length > 0) {
        var srcParts = [];
        for (var ci = 0; ci < srcKeys.length; ci += 1) {
          var cs = rec.sources[srcKeys[ci]];
          srcParts.push(cs.label + ": " + formatMoney(cs.cost, true));
        }
        tooltipEl.appendChild(el("div", "tt-meta", srcParts.join(" \u00b7 ")));
      }
    } else {
      rows.appendChild(buildRow("Uncached input", formatTokens(rec.uncached_input), "series-input"));
      rows.appendChild(buildRow("Cached", formatTokens(rec.cached), "series-cached"));
      rows.appendChild(buildRow("Output", formatTokens(rec.output), "series-output"));
      rows.appendChild(buildRow("Thinking", formatTokens(rec.thoughts), "series-thinking"));
      tooltipEl.appendChild(rows);
      tooltipEl.appendChild(el("div", "tt-divider"));
      tooltipEl.appendChild(buildRow("Total tokens", formatTokens(rec.tokens), "", "tt-total"));
      var tokenCallsWord = Math.round(rec.calls) === 1 ? "call" : "calls";
      tooltipEl.appendChild(
        el("div", "tt-meta", formatInt(rec.calls) + " " + tokenCallsWord + " \u00b7 " + formatMoney(rec.cost_total, false) + " est.")
      );
      if (srcKeys.length > 0) {
        var tokSrcParts = [];
        for (var ti = 0; ti < srcKeys.length; ti += 1) {
          var ts = rec.sources[srcKeys[ti]];
          tokSrcParts.push(ts.label + ": " + formatTokens(ts.tokens));
        }
        tooltipEl.appendChild(el("div", "tt-meta", tokSrcParts.join(" \u00b7 ")));
      }
    }
  }

  function positionTooltip(clientX, clientY) {
    var margin = 12;
    var offset = 14;
    var rect = tooltipEl.getBoundingClientRect();
    var vw = window.innerWidth || document.documentElement.clientWidth || 1024;
    var vh = window.innerHeight || document.documentElement.clientHeight || 768;

    var left = clientX + offset;
    if (left + rect.width + margin > vw) {
      left = clientX - rect.width - offset;
    }
    left = Math.max(margin, Math.min(left, vw - rect.width - margin));

    var top = clientY - rect.height / 2;
    top = Math.max(margin, Math.min(top, vh - rect.height - margin));

    tooltipEl.style.left = Math.round(left) + "px";
    tooltipEl.style.top = Math.round(top) + "px";
  }

  var activeCol = null;

  function showForCol(col, clientX, clientY) {
    var dateStr = col.getAttribute("data-date");
    var chartType = col.getAttribute("data-chart");
    if (!dateStr || !chartType) {
      return;
    }
    if (activeCol && activeCol !== col) {
      activeCol.classList.remove("is-active");
    }
    activeCol = col;
    col.classList.add("is-active");

    renderTooltipContent(chartType, getDayRecord(dateStr));
    tooltipEl.classList.add("is-visible");
    tooltipEl.setAttribute("aria-hidden", "false");
    positionTooltip(clientX, clientY);
  }

  function hideTooltip() {
    if (activeCol) {
      activeCol.classList.remove("is-active");
      activeCol = null;
    }
    tooltipEl.classList.remove("is-visible");
    tooltipEl.setAttribute("aria-hidden", "true");
  }

  var cols = document.querySelectorAll(".chart-col");
  for (var k = 0; k < cols.length; k += 1) {
    (function (col) {
      col.addEventListener("pointerenter", function (ev) {
        showForCol(col, ev.clientX, ev.clientY);
      });
      col.addEventListener("pointermove", function (ev) {
        if (activeCol === col) {
          positionTooltip(ev.clientX, ev.clientY);
        } else {
          showForCol(col, ev.clientX, ev.clientY);
        }
      });
      col.addEventListener("pointerleave", function () {
        if (activeCol === col) {
          hideTooltip();
        }
      });
      col.addEventListener("focus", function () {
        var box = col.getBoundingClientRect();
        showForCol(col, box.left + box.width / 2, box.top + Math.min(60, box.height / 3));
      });
      col.addEventListener("blur", function () {
        if (activeCol === col) {
          hideTooltip();
        }
      });
    })(cols[k]);
  }

  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") {
      hideTooltip();
    }
  });

  window.addEventListener("scroll", hideTooltip, { passive: true });
})();
"""


def build_html(data: dict[str, Any]) -> str:
    """Assemble the complete self-contained HTML report from parsed usage.json data."""
    currency = str(data.get("currency") or "USD")
    generated_label = format_generated_time(str(data.get("generated") or ""))
    price_url, price_label, price_note = parse_price_source(
        str(data.get("price_source") or "")
    )

    agg = aggregate_usage(data)
    calendar_days = agg["calendar_days"]
    active_days_desc = agg["active_days_desc"]
    models = agg["models"]
    sources = agg["sources"]
    kpis = agg["kpis"]

    # Supporting header line
    supporting_parts = [
        f"<span>Generated {html.escape(generated_label)}</span>",
        '<span class="sep" aria-hidden="true">&middot;</span>',
        "<span>Estimated from local logs at API list prices</span>",
    ]
    if price_url:
        note_suffix = f" {html.escape(price_note)}" if price_note else ""
        supporting_parts.extend(
            [
                '<span class="sep" aria-hidden="true">&middot;</span>',
                f'<span><a href="{html.escape(price_url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">{html.escape(price_label)}</a>'
                f"{note_suffix}</span>",
            ]
        )
    elif price_note:
        supporting_parts.extend(
            [
                '<span class="sep" aria-hidden="true">&middot;</span>',
                f"<span>{html.escape(price_note)}</span>",
            ]
        )

    cost_series = [
        ("cost_input", "Uncached input", "series-input"),
        ("cost_cached", "Cached input", "series-cached"),
        ("cost_output", "Output + thinking", "series-output"),
    ]
    token_series = [
        ("uncached_input", "Uncached input", "series-input"),
        ("cached", "Cached", "series-cached"),
        ("output", "Output", "series-output"),
        ("thoughts", "Thinking", "series-thinking"),
    ]

    cost_svg = render_stacked_bar_svg(
        calendar_days=calendar_days,
        chart_id="cost",
        aria_label="Daily estimated cost stacked bar chart",
        series=cost_series,
        is_currency=True,
        currency=currency,
    )
    token_svg = render_stacked_bar_svg(
        calendar_days=calendar_days,
        chart_id="tokens",
        aria_label="Daily tokens stacked bar chart",
        series=token_series,
        is_currency=False,
        currency=currency,
    )

    cost_legend = render_legend([(lbl, cls) for _, lbl, cls in cost_series])
    token_legend = render_legend([(lbl, cls) for _, lbl, cls in token_series])

    kpi_html = render_kpi_row(kpis, currency)
    source_table_html = render_source_table(sources, currency)
    model_table_html = render_model_table(models, currency)
    day_table_html = render_day_table(active_days_desc, currency)
    inlined_json = safe_inline_json(data)

    source_chart_section = ""
    if len(sources) > 1:
        source_series = [
            (
                f"source_cost_{row['source']}",
                str(row.get("label") or format_source_label(str(row["source"]))),
                source_series_class(str(row["source"]), idx),
            )
            for idx, row in enumerate(sources)
        ]
        source_svg = render_stacked_bar_svg(
            calendar_days=calendar_days,
            chart_id="source",
            aria_label="Daily estimated cost by source stacked bar chart",
            series=source_series,
            is_currency=True,
            currency=currency,
        )
        source_legend = render_legend([(lbl, cls) for _, lbl, cls in source_series])
        source_chart_section = f"""
  <section class="card section-card" aria-labelledby="heading-daily-source">
    <div class="section-header">
      <div class="section-heading-group">
        <h2 id="heading-daily-source" class="section-title">Daily estimated cost by source</h2>
      </div>
      {source_legend}
    </div>
    <div class="chart-wrap">
      {source_svg}
    </div>
  </section>"""

    source_table_section = ""
    if sources:
        source_table_section = f"""
  <section class="card section-card" aria-labelledby="heading-by-source">
    <div class="section-header">
      <div class="section-heading-group">
        <h2 id="heading-by-source" class="section-title">By source</h2>
        <p class="section-note">Local Gemini API calls grouped by tool (Gemini CLI and pi).</p>
      </div>
    </div>
    {source_table_html}
  </section>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemini CLI usage</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&display=swap">
<style>
{CSS}
</style>
</head>
<body>
<main class="page">
  <header class="page-header">
    <h1 class="page-title">Gemini CLI usage</h1>
    <p class="supporting-line">{"".join(supporting_parts)}</p>
  </header>

  {kpi_html}

  <section class="card section-card" aria-labelledby="heading-daily-cost">
    <div class="section-header">
      <div class="section-heading-group">
        <h2 id="heading-daily-cost" class="section-title">Daily estimated cost</h2>
      </div>
      {cost_legend}
    </div>
    <div class="chart-wrap">
      {cost_svg}
    </div>
  </section>

  <section class="card section-card" aria-labelledby="heading-daily-tokens">
    <div class="section-header">
      <div class="section-heading-group">
        <h2 id="heading-daily-tokens" class="section-title">Daily tokens</h2>
      </div>
      {token_legend}
    </div>
    <div class="chart-wrap">
      {token_svg}
    </div>
  </section>
{source_chart_section}
{source_table_section}

  <section class="card section-card" aria-labelledby="heading-by-model">
    <div class="section-header">
      <div class="section-heading-group">
        <h2 id="heading-by-model" class="section-title">By model</h2>
        <p class="section-note">Input includes cached tokens. Thinking tokens are billed at output rates.</p>
      </div>
    </div>
    {model_table_html}
  </section>

  <section class="card section-card" aria-labelledby="heading-by-day">
    <div class="section-header">
      <div class="section-heading-group">
        <h2 id="heading-by-day" class="section-title">By day</h2>
      </div>
    </div>
    {day_table_html}
  </section>
</main>

<div id="chart-tooltip" class="chart-tooltip" role="tooltip" aria-hidden="true"></div>
<script id="usage-data" type="application/json">{inlined_json}</script>
<script>
{JS}
</script>
</body>
</html>
"""


def write_report(data: dict[str, Any], output_path: Path) -> Path:
    """Build and write the HTML report to output_path, returning the written path."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    report_html = build_html(data)
    target.write_text(report_html, encoding="utf-8")
    return target
