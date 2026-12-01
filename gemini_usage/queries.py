"""Query dispatch and Flow Launcher JSON-RPC result formatting."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

from gemini_usage import pricing, usage

ICO_PATH = "Images" + chr(92) + "icon.png"
MID_DOT = chr(0x00B7)
NL = chr(10)
DATE_QUERY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_DAYS_ROWS = 31
LOG_GLOB_DISPLAY = "~/.gemini/tmp/*/chats/session-*.jsonl"
PI_LOG_GLOB_DISPLAY = "~/.pi/agent/sessions/*/*.jsonl"


def fmt_tokens(value: float) -> str:
    """Format a token count compactly (e.g. 950, 12.3K, 12.3M, 1.25B)."""
    val = max(0.0, float(value))
    if val >= 1e9:
        return f"{val / 1e9:.2f}B"
    if val >= 1e6:
        return f"{val / 1e6:.1f}M"
    if val >= 1e3:
        return f"{val / 1e3:.1f}K"
    return f"{int(round(val)):,}"


def fmt_usd(value: float) -> str:
    return f"${float(value):,.2f}"


def fmt_cost_label(
    cost_total: float | None,
    calls: int,
    unpriced_calls: int,
) -> str:
    """Format an estimated cost label, never displaying $0 for unknown models."""
    if calls == 0:
        return "$0.00 est."
    if cost_total is None:
        return "no price"
    if unpriced_calls > 0:
        return f"{fmt_usd(cost_total)} est. (+ unpriced)"
    return f"{fmt_usd(cost_total)} est."


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count:,} {word}"


def make_flow_item(
    title: str,
    subtitle: str,
    method: str,
    parameters: list[Any],
    preview_description: str,
    ico_path: str = ICO_PATH,
) -> dict[str, Any]:
    """Construct a Flow Launcher JSON-RPC v1 result entry."""
    return {
        "Title": title,
        "SubTitle": subtitle,
        "IcoPath": ico_path,
        "JsonRPCAction": {
            "method": method,
            "parameters": parameters,
        },
        "Preview": {
            "Description": preview_description,
        },
    }


def make_open_report_item() -> dict[str, Any]:
    return make_flow_item(
        title="Open full report",
        subtitle="Generate and open interactive HTML usage report in browser",
        method="open_report",
        parameters=[],
        preview_description=(
            "Builds a self-contained HTML report with daily spend charts, "
            "token breakdown, and per-model pricing table, then opens it."
        ),
    )


def make_no_logs_item() -> dict[str, Any]:
    return make_flow_item(
        title="No Gemini usage logs found",
        subtitle=f"Looked in {LOG_GLOB_DISPLAY} and {PI_LOG_GLOB_DISPLAY}",
        method="copy",
        parameters=[LOG_GLOB_DISPLAY],
        preview_description=(
            "No local Gemini CLI or pi session logs were found."
            + NL
            + f"Gemini CLI pattern: {LOG_GLOB_DISPLAY}"
            + NL
            + f"pi pattern: {PI_LOG_GLOB_DISPLAY}"
            + NL
            + "Run Gemini CLI or pi (with Google models) to generate session logs, then query again."
        ),
    )


def make_error_item(message: str) -> dict[str, Any]:
    clean = str(message).strip() or "Unexpected error"
    return make_flow_item(
        title="Gemini Usage: Error",
        subtitle=clean[:200],
        method="copy",
        parameters=[clean],
        preview_description=f"An error occurred while reading Gemini usage:{NL}{clean}",
    )


def _select_days(
    summary: usage.UsageSummary,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[usage.DayStats]:
    out: list[usage.DayStats] = []
    for day_str, day_stats in sorted(summary.days.items()):
        if start_date is not None and day_str < start_date:
            continue
        if end_date is not None and day_str > end_date:
            continue
        out.append(day_stats)
    return out


def _aggregate_window(
    day_list: list[usage.DayStats],
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    float | None,
    dict[str, usage.ModelStats],
    dict[str, usage.SourceStats],
    usage.DayStats | None,
]:
    calls = 0
    uncached = 0
    cached = 0
    output = 0
    thoughts = 0
    total_tokens = 0
    priced_calls = 0
    unpriced_calls = 0
    cost_sum = 0.0
    sessions_set: set[str] = set()
    models_map: dict[str, usage.ModelStats] = {}
    sources_map: dict[str, usage.SourceStats] = {}
    busiest: usage.DayStats | None = None

    for day in day_list:
        calls += day.calls
        uncached += day.uncached_input_tokens
        cached += day.cached_tokens
        output += day.output_tokens
        thoughts += day.thoughts_tokens
        total_tokens += day.total_tokens
        priced_calls += day.priced_calls
        unpriced_calls += day.unpriced_calls
        if day.cost_total is not None:
            cost_sum += day.cost_total
        if day.session_paths:
            sessions_set.update(day.session_paths)
        else:
            for idx in range(day.sessions):
                sessions_set.add(f"{day.date}#{idx}")

        for m_name, ms in day.models.items():
            agg_m = models_map.get(m_name)
            if agg_m is None:
                agg_m = usage.ModelStats(model=m_name)
                models_map[m_name] = agg_m
            agg_m.merge(ms)

        for src_name, ss in day.sources.items():
            agg_s = sources_map.get(src_name)
            if agg_s is None:
                agg_s = usage.SourceStats(source=src_name)
                sources_map[src_name] = agg_s
            agg_s.merge(ss)

        if day.calls > 0:
            if busiest is None:
                busiest = day
            else:
                b_key = (busiest.cost_total or 0.0, busiest.total_tokens)
                d_key = (day.cost_total or 0.0, day.total_tokens)
                if d_key > b_key:
                    busiest = day

    cost_total: float | None
    if calls == 0:
        cost_total = 0.0
    elif priced_calls == 0:
        cost_total = None
    else:
        cost_total = cost_sum

    return (
        calls,
        len(sessions_set),
        uncached,
        cached,
        output,
        thoughts,
        total_tokens,
        priced_calls,
        unpriced_calls,
        cost_total,
        models_map,
        sources_map,
        busiest,
    )


def _build_window_item(label: str, day_list: list[usage.DayStats]) -> dict[str, Any]:
    (
        calls,
        sessions,
        uncached,
        cached,
        output,
        thoughts,
        total_tokens,
        _priced_calls,
        unpriced_calls,
        cost_total,
        models_map,
        sources_map,
        busiest,
    ) = _aggregate_window(day_list)

    cost_str = fmt_cost_label(cost_total, calls, unpriced_calls)
    title = f"{label} {MID_DOT} {cost_str}"
    subtitle = (
        f"{fmt_tokens(total_tokens)} tokens "
        f"{MID_DOT} {_plural(calls, 'call')} "
        f"{MID_DOT} {_plural(sessions, 'session')}"
    )

    lines = [
        f"{label}: {cost_str}",
        f"Total: {fmt_tokens(total_tokens)} tokens ({_plural(calls, 'call')}, {_plural(sessions, 'session')})",
        f"Uncached input: {fmt_tokens(uncached)}",
        f"Cached input: {fmt_tokens(cached)}",
        f"Output: {fmt_tokens(output)}",
        f"Thinking: {fmt_tokens(thoughts)}",
    ]

    if sources_map:
        lines.append("By source:")
        sorted_sources = sorted(
            sources_map.values(),
            key=lambda s: (
                s.cost_total if s.cost_total is not None else -1.0,
                s.total_tokens,
                s.source,
            ),
            reverse=True,
        )
        for ss in sorted_sources:
            s_label = usage.format_source_label(ss.source)
            s_cost = fmt_cost_label(ss.cost_total, ss.calls, ss.unpriced_calls)
            lines.append(
                f"  {s_label}: {s_cost} ({fmt_tokens(ss.total_tokens)} tokens, "
                f"{_plural(ss.calls, 'call')}, {_plural(ss.sessions, 'session')})"
            )

    if models_map:
        lines.append("Cost per model:")
        sorted_models = sorted(
            models_map.values(),
            key=lambda m: (m.cost_total if m.cost_total is not None else -1.0, m.total_tokens),
            reverse=True,
        )
        for ms in sorted_models:
            m_cost = fmt_cost_label(ms.cost_total, ms.calls, ms.unpriced_calls)
            lines.append(
                f"  {ms.model}: {m_cost} ({fmt_tokens(ms.total_tokens)} tokens, {_plural(ms.calls, 'call')})"
            )

    if busiest is not None:
        b_cost = fmt_cost_label(busiest.cost_total, busiest.calls, busiest.unpriced_calls)
        lines.append(
            f"Busiest day: {busiest.date} ({b_cost}, {fmt_tokens(busiest.total_tokens)} tokens)"
        )
    else:
        lines.append("Busiest day: none")

    preview_text = NL.join(lines)
    copy_text = f"{title} ({subtitle})"
    return make_flow_item(
        title=title,
        subtitle=subtitle,
        method="copy",
        parameters=[copy_text],
        preview_description=preview_text,
    )


def _build_model_item(
    ms: usage.ModelStats,
    sources_map: dict[str, usage.SourceStats] | None = None,
) -> dict[str, Any]:
    cost_str = fmt_cost_label(ms.cost_total, ms.calls, ms.unpriced_calls)
    title = f"{ms.model} {MID_DOT} {cost_str}"
    subtitle = f"{fmt_tokens(ms.total_tokens)} tokens {MID_DOT} {_plural(ms.calls, 'call')}"
    lines = [
        f"Model: {ms.model}",
        f"Estimated cost: {cost_str}",
        f"Calls: {ms.calls:,}",
        f"Total tokens: {fmt_tokens(ms.total_tokens)}",
        f"Uncached input: {fmt_tokens(ms.uncached_input_tokens)}",
        f"Cached input: {fmt_tokens(ms.cached_tokens)}",
        f"Output: {fmt_tokens(ms.output_tokens)}",
        f"Thinking: {fmt_tokens(ms.thoughts_tokens)}",
    ]
    if ms.priced_calls > 0:
        lines.append(
            f"Cost breakdown: in {fmt_usd(ms.cost_input or 0.0)}, "
            f"cached {fmt_usd(ms.cost_cached or 0.0)}, "
            f"out+thinking {fmt_usd(ms.cost_output or 0.0)}"
        )
    else:
        lines.append("Cost breakdown: no price available for this model")

    if sources_map:
        source_models = [
            (src_name, ss.models[ms.model])
            for src_name, ss in sources_map.items()
            if ms.model in ss.models
        ]
        if source_models:
            lines.append("By source:")
            source_models.sort(
                key=lambda item: (
                    item[1].cost_total if item[1].cost_total is not None else -1.0,
                    item[1].total_tokens,
                    item[0],
                ),
                reverse=True,
            )
            for src_name, sm in source_models:
                s_label = usage.format_source_label(src_name)
                s_cost = fmt_cost_label(sm.cost_total, sm.calls, sm.unpriced_calls)
                lines.append(
                    f"  {s_label}: {s_cost} ({fmt_tokens(sm.total_tokens)} tokens, {_plural(sm.calls, 'call')})"
                )

    return make_flow_item(
        title=title,
        subtitle=subtitle,
        method="copy",
        parameters=[f"{title} ({subtitle})"],
        preview_description=NL.join(lines),
    )


def _build_source_item(ss: usage.SourceStats) -> dict[str, Any]:
    label = usage.format_source_label(ss.source)
    cost_str = fmt_cost_label(ss.cost_total, ss.calls, ss.unpriced_calls)
    title = f"{label} {MID_DOT} {cost_str}"
    subtitle = (
        f"{fmt_tokens(ss.total_tokens)} tokens "
        f"{MID_DOT} {_plural(ss.calls, 'call')} "
        f"{MID_DOT} {_plural(ss.sessions, 'session')}"
    )
    source_header = (
        f"Source: {label} ({ss.source})" if label != ss.source else f"Source: {label}"
    )
    lines = [
        source_header,
        f"Estimated cost: {cost_str}",
        f"Calls: {ss.calls:,}",
        f"Sessions: {ss.sessions:,}",
        f"Total tokens: {fmt_tokens(ss.total_tokens)}",
        f"Uncached input: {fmt_tokens(ss.uncached_input_tokens)}",
        f"Cached input: {fmt_tokens(ss.cached_tokens)}",
        f"Output: {fmt_tokens(ss.output_tokens)}",
        f"Thinking: {fmt_tokens(ss.thoughts_tokens)}",
    ]
    if ss.priced_calls > 0:
        lines.append(
            f"Cost breakdown: in {fmt_usd(ss.cost_input or 0.0)}, "
            f"cached {fmt_usd(ss.cost_cached or 0.0)}, "
            f"out+thinking {fmt_usd(ss.cost_output or 0.0)}"
        )
    else:
        lines.append("Cost breakdown: no price available for these models")

    if ss.models:
        lines.append("Cost per model:")
        sorted_models = sorted(
            ss.models.values(),
            key=lambda m: (m.cost_total if m.cost_total is not None else -1.0, m.total_tokens),
            reverse=True,
        )
        for ms in sorted_models:
            m_cost = fmt_cost_label(ms.cost_total, ms.calls, ms.unpriced_calls)
            lines.append(
                f"  {ms.model}: {m_cost} ({fmt_tokens(ms.total_tokens)} tokens, {_plural(ms.calls, 'call')})"
            )

    return make_flow_item(
        title=title,
        subtitle=subtitle,
        method="copy",
        parameters=[f"{title} ({subtitle})"],
        preview_description=NL.join(lines),
    )


def build_refresh_results(
    summary: usage.UsageSummary,
    pricing_result: pricing.PricingResult,
) -> list[dict[str, Any]]:
    """Build Flow Launcher result rows for the synchronous ``gem refresh`` command."""
    if pricing_result.refreshed:
        title = "Refreshed pricing & rebuilt cache"
    else:
        title = "Rebuilt usage cache (pricing fallback)"

    subtitle = (
        f"{_plural(summary.file_count, 'session file')} "
        f"{MID_DOT} {_plural(len(summary.days), 'day')} "
        f"{MID_DOT} {_plural(len(pricing_result.prices), 'priced model')}"
    )
    lines = [
        title,
        f"Session files indexed: {summary.file_count}",
        f"Days with usage: {len(summary.days)}",
        f"Pricing source: {pricing_result.source}",
    ]
    if pricing_result.error:
        lines.append(f"Pricing refresh note: {pricing_result.error}")

    status_item = make_flow_item(
        title=title,
        subtitle=subtitle,
        method="copy",
        parameters=[f"{title} {MID_DOT} {subtitle}"],
        preview_description=NL.join(lines),
    )
    return [status_item, make_open_report_item()]


def build_query_results(
    query_text: str,
    summary: usage.UsageSummary,
    today: dt.date | None = None,
) -> list[dict[str, Any]]:
    """Dispatch a ``gem`` keyword query string to Flow Launcher result items."""
    cmd = (query_text or "").strip().lower()
    ref_today = today if today is not None else dt.date.today()

    if cmd == "report":
        return [make_open_report_item()]

    if summary.file_count == 0 and not summary.days:
        return [make_no_logs_item()]

    today_str = ref_today.isoformat()
    week_start = (ref_today - dt.timedelta(days=6)).isoformat()
    month_start = ref_today.replace(day=1).isoformat()

    if cmd == "":
        today_days = _select_days(summary, start_date=today_str, end_date=today_str)
        week_days = _select_days(summary, start_date=week_start, end_date=today_str)
        month_days = _select_days(summary, start_date=month_start, end_date=today_str)
        all_days = _select_days(summary)
        return [
            _build_window_item("Today", today_days),
            _build_window_item("Last 7 days", week_days),
            _build_window_item("This month", month_days),
            _build_window_item("All time", all_days),
            make_open_report_item(),
        ]

    if cmd == "week":
        week_days = _select_days(summary, start_date=week_start, end_date=today_str)
        return [_build_window_item("Last 7 days", week_days)]

    if cmd == "month":
        month_days = _select_days(summary, start_date=month_start, end_date=today_str)
        return [_build_window_item("This month", month_days)]

    if cmd == "models":
        sorted_models = sorted(
            summary.models.values(),
            key=lambda m: (m.cost_total if m.cost_total is not None else -1.0, m.total_tokens),
            reverse=True,
        )
        if not sorted_models:
            return [make_no_logs_item()]
        return [_build_model_item(ms, summary.sources) for ms in sorted_models]

    if cmd == "sources":
        sorted_sources = sorted(
            summary.sources.values(),
            key=lambda s: (
                s.cost_total if s.cost_total is not None else -1.0,
                s.total_tokens,
                s.source,
            ),
            reverse=True,
        )
        if not sorted_sources:
            return [make_no_logs_item()]
        return [_build_source_item(ss) for ss in sorted_sources]

    if cmd == "days":
        newest_days = sorted(summary.days.keys(), reverse=True)[:MAX_DAYS_ROWS]
        if not newest_days:
            return [make_no_logs_item()]
        return [_build_window_item(d, [summary.days[d]]) for d in newest_days]

    if DATE_QUERY_RE.match(cmd):
        try:
            dt.date.fromisoformat(cmd)
        except ValueError:
            pass
        else:
            day_obj = summary.days.get(cmd)
            day_list = [day_obj] if day_obj is not None else []
            return [_build_window_item(cmd, day_list)]

    return [
        make_flow_item(
            title=f"Unknown command: {query_text.strip()}",
            subtitle="Try: gem, gem sources, gem models, gem days, gem week, gem month, gem YYYY-MM-DD, gem report, gem refresh",
            method="copy",
            parameters=[query_text.strip()],
            preview_description=(
                "Available commands:"
                + NL
                + "  gem            Today, Last 7 days, This month, All time, Open full report"
                + NL
                + "  gem sources    Usage and estimated cost per source (Gemini CLI, pi)"
                + NL
                + "  gem models     Usage and estimated cost per model"
                + NL
                + "  gem days       Daily usage, newest first (up to 31 days)"
                + NL
                + "  gem YYYY-MM-DD Single day breakdown"
                + NL
                + "  gem week       Last 7 days summary"
                + NL
                + "  gem month      This month summary"
                + NL
                + "  gem report     Open full HTML report"
                + NL
                + "  gem refresh    Refresh online prices and rebuild cache"
            ),
        )
    ]
