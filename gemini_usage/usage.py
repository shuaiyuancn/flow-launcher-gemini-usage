"""Parsing and local-time calendar-day aggregation for Gemini CLI JSONL logs."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path
from typing import Any, Callable

from gemini_usage import pricing


@dataclasses.dataclass(slots=True)
class MessageRecord:
    """Single deduplicated Gemini response record extracted from a session file."""

    msg_id: str | None
    timestamp: str
    model: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    thoughts_tokens: int

    def to_compact(self) -> list[Any]:
        return [
            self.msg_id,
            self.timestamp,
            self.model,
            self.input_tokens,
            self.cached_tokens,
            self.output_tokens,
            self.thoughts_tokens,
        ]

    @classmethod
    def from_compact(cls, row: Any) -> MessageRecord | None:
        if not isinstance(row, list) or len(row) < 7:
            return None
        msg_id = row[0] if isinstance(row[0], str) and row[0] else None
        timestamp = row[1] if isinstance(row[1], str) else ""
        model = row[2] if isinstance(row[2], str) and row[2] else "unknown"
        try:
            return cls(
                msg_id=msg_id,
                timestamp=timestamp,
                model=model,
                input_tokens=max(0, int(row[3])),
                cached_tokens=max(0, int(row[4])),
                output_tokens=max(0, int(row[5])),
                thoughts_tokens=max(0, int(row[6])),
            )
        except (TypeError, ValueError):
            return None


@dataclasses.dataclass(slots=True)
class FileRecords:
    """Per-file deduplicated records paired with file metadata."""

    path: str
    mtime: float
    records: list[MessageRecord]


@dataclasses.dataclass(slots=True)
class ModelStats:
    """Aggregated token and estimated cost totals for a single model."""

    model: str
    calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    priced_calls: int = 0
    unpriced_calls: int = 0
    cost_input: float | None = None
    cost_cached: float | None = None
    cost_output: float | None = None

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_tokens)

    @property
    def total_tokens(self) -> int:
        return (
            self.uncached_input_tokens
            + self.cached_tokens
            + self.output_tokens
            + self.thoughts_tokens
        )

    @property
    def has_price(self) -> bool:
        return self.priced_calls > 0 and self.unpriced_calls == 0

    @property
    def has_unpriced(self) -> bool:
        return self.unpriced_calls > 0

    @property
    def cost_total(self) -> float | None:
        if self.priced_calls == 0:
            return None
        return (
            (self.cost_input or 0.0)
            + (self.cost_cached or 0.0)
            + (self.cost_output or 0.0)
        )

    def add_record(
        self,
        rec: MessageRecord,
        costs: tuple[float, float, float] | None,
    ) -> None:
        self.calls += 1
        self.input_tokens += rec.input_tokens
        self.cached_tokens += rec.cached_tokens
        self.output_tokens += rec.output_tokens
        self.thoughts_tokens += rec.thoughts_tokens
        if costs is not None:
            self.priced_calls += 1
            self.cost_input = (self.cost_input or 0.0) + costs[0]
            self.cost_cached = (self.cost_cached or 0.0) + costs[1]
            self.cost_output = (self.cost_output or 0.0) + costs[2]
        else:
            self.unpriced_calls += 1

    def merge(self, other: ModelStats) -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.cached_tokens += other.cached_tokens
        self.output_tokens += other.output_tokens
        self.thoughts_tokens += other.thoughts_tokens
        if other.priced_calls > 0:
            self.priced_calls += other.priced_calls
            self.cost_input = (self.cost_input or 0.0) + (other.cost_input or 0.0)
            self.cost_cached = (self.cost_cached or 0.0) + (other.cost_cached or 0.0)
            self.cost_output = (self.cost_output or 0.0) + (other.cost_output or 0.0)
        self.unpriced_calls += other.unpriced_calls


@dataclasses.dataclass(slots=True)
class DayStats:
    """Aggregated usage for a single local calendar day."""

    date: str
    sessions: int = 0
    session_paths: set[str] = dataclasses.field(default_factory=set)
    models: dict[str, ModelStats] = dataclasses.field(default_factory=dict)

    @property
    def calls(self) -> int:
        return sum(m.calls for m in self.models.values())

    @property
    def input_tokens(self) -> int:
        return sum(m.input_tokens for m in self.models.values())

    @property
    def cached_tokens(self) -> int:
        return sum(m.cached_tokens for m in self.models.values())

    @property
    def uncached_input_tokens(self) -> int:
        return sum(m.uncached_input_tokens for m in self.models.values())

    @property
    def output_tokens(self) -> int:
        return sum(m.output_tokens for m in self.models.values())

    @property
    def thoughts_tokens(self) -> int:
        return sum(m.thoughts_tokens for m in self.models.values())

    @property
    def total_tokens(self) -> int:
        return sum(m.total_tokens for m in self.models.values())

    @property
    def priced_calls(self) -> int:
        return sum(m.priced_calls for m in self.models.values())

    @property
    def unpriced_calls(self) -> int:
        return sum(m.unpriced_calls for m in self.models.values())

    @property
    def cost_total(self) -> float | None:
        if self.calls == 0:
            return 0.0
        if self.priced_calls == 0:
            return None
        return sum(m.cost_total or 0.0 for m in self.models.values())


@dataclasses.dataclass(slots=True)
class UsageSummary:
    """Full aggregated dataset across all session logs."""

    days: dict[str, DayStats]
    models: dict[str, ModelStats]
    file_count: int = 0


def _nonneg_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    val = int(value)
    return val if val > 0 else 0


def parse_timestamp(ts: str) -> dt.datetime | None:
    """Parse an ISO-8601 UTC timestamp string into an aware UTC datetime."""
    if not isinstance(ts, str):
        return None
    cleaned = ts.strip()
    if not cleaned:
        return None
    try:
        parsed = dt.datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed


def timestamp_to_local_day(
    ts: str, local_tz: dt.tzinfo | None = None
) -> str | None:
    """Convert an ISO UTC timestamp string to a local calendar YYYY-MM-DD day."""
    parsed = parse_timestamp(ts)
    if parsed is None:
        return None
    local_dt = parsed.astimezone(local_tz)
    return local_dt.date().isoformat()


def parse_session_file(
    path: Path,
    json_loads: Callable[[Any], Any] = json.loads,
) -> list[MessageRecord]:
    """Parse a single session-*.jsonl file, skipping invalid lines and deduping by id.

    Lines without the substring ``"tokens"`` are skipped before JSON parsing.
    When Gemini CLI re-appends the same message id, the last occurrence wins.
    """
    by_id: dict[str, MessageRecord] = {}
    unkeyed: list[MessageRecord] = []

    try:
        fh = open(path, "rb")
    except OSError:
        return []

    with fh:
        for raw_line in fh:
            if b'"tokens"' not in raw_line:
                continue
            try:
                rec = json_loads(raw_line)
            except (ValueError, UnicodeDecodeError):
                try:
                    rec = json_loads(raw_line.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
            if not isinstance(rec, dict):
                continue
            if rec.get("type") != "gemini":
                continue
            tok = rec.get("tokens")
            if not isinstance(tok, dict):
                continue

            raw_id = rec.get("id")
            msg_id = raw_id if isinstance(raw_id, str) and raw_id else None
            ts = rec.get("timestamp")
            timestamp = ts if isinstance(ts, str) else ""
            raw_model = rec.get("model")
            model = (
                raw_model.strip()
                if isinstance(raw_model, str) and raw_model.strip()
                else "unknown"
            )

            record = MessageRecord(
                msg_id=msg_id,
                timestamp=timestamp,
                model=model,
                input_tokens=_nonneg_int(tok.get("input")),
                cached_tokens=_nonneg_int(tok.get("cached")),
                output_tokens=_nonneg_int(tok.get("output")),
                thoughts_tokens=_nonneg_int(tok.get("thoughts")),
            )
            if msg_id is not None:
                by_id[msg_id] = record
            else:
                unkeyed.append(record)

    return list(by_id.values()) + unkeyed


def aggregate_records(
    file_records_list: list[FileRecords],
    prices: dict[str, list[list[Any]]],
    local_tz: dt.tzinfo | None = None,
) -> UsageSummary:
    """Deduplicate records across files by message id and aggregate by local day and model.

    Cross-file duplicate message IDs are resolved deterministically by keeping the
    record with the newest timestamp (tie-breaking on file mtime, then file path).
    """
    deduped_by_id: dict[str, tuple[tuple[float, float, str], str, MessageRecord]] = {}
    unkeyed: list[tuple[str, MessageRecord]] = []

    for fr in file_records_list:
        for rec in fr.records:
            if rec.msg_id is None:
                unkeyed.append((fr.path, rec))
                continue
            parsed_ts = parse_timestamp(rec.timestamp)
            ts_epoch = parsed_ts.timestamp() if parsed_ts is not None else float("-inf")
            rank = (ts_epoch, fr.mtime, fr.path)
            existing = deduped_by_id.get(rec.msg_id)
            if existing is None or rank >= existing[0]:
                deduped_by_id[rec.msg_id] = (rank, fr.path, rec)

    days: dict[str, DayStats] = {}
    models_overall: dict[str, ModelStats] = {}

    def _accumulate(session_path: str, rec: MessageRecord) -> None:
        day_str = timestamp_to_local_day(rec.timestamp, local_tz=local_tz)
        if day_str is None:
            return
        day_stats = days.get(day_str)
        if day_stats is None:
            day_stats = DayStats(date=day_str)
            days[day_str] = day_stats

        day_stats.session_paths.add(session_path)
        day_stats.sessions = len(day_stats.session_paths)

        day_model = day_stats.models.get(rec.model)
        if day_model is None:
            day_model = ModelStats(model=rec.model)
            day_stats.models[rec.model] = day_model

        price_tuple = pricing.lookup_price(prices, rec.model, day_str)
        costs = pricing.compute_cost(
            input_tokens=rec.input_tokens,
            cached_tokens=rec.cached_tokens,
            output_tokens=rec.output_tokens,
            thoughts_tokens=rec.thoughts_tokens,
            price=price_tuple,
        )
        day_model.add_record(rec, costs)

        overall_model = models_overall.get(rec.model)
        if overall_model is None:
            overall_model = ModelStats(model=rec.model)
            models_overall[rec.model] = overall_model
        overall_model.add_record(rec, costs)

    for _, session_path, rec in deduped_by_id.values():
        _accumulate(session_path, rec)
    for session_path, rec in unkeyed:
        _accumulate(session_path, rec)

    return UsageSummary(
        days=dict(sorted(days.items())),
        models=models_overall,
        file_count=len(file_records_list),
    )


def to_report_dict(
    summary: UsageSummary,
    prices: dict[str, list[list[Any]]],
    price_source: str,
    generated: str | None = None,
) -> dict[str, Any]:
    """Convert UsageSummary to the usage.json-compatible dict consumed by report.py."""
    gen_str = (
        generated
        if generated is not None
        else dt.datetime.now().isoformat(timespec="seconds")
    )
    days_list: list[dict[str, Any]] = []
    for day_str, day_stats in sorted(summary.days.items()):
        models_dict: dict[str, dict[str, Any]] = {}
        for model_name, ms in day_stats.models.items():
            entry: dict[str, Any] = {
                "input": ms.input_tokens,
                "cached": ms.cached_tokens,
                "output": ms.output_tokens,
                "thoughts": ms.thoughts_tokens,
                "calls": ms.calls,
                "has_price": ms.has_price,
                "unpriced_calls": ms.unpriced_calls,
            }
            if ms.priced_calls > 0:
                entry["cost_input"] = round(ms.cost_input or 0.0, 4)
                entry["cost_cached"] = round(ms.cost_cached or 0.0, 4)
                entry["cost_output"] = round(ms.cost_output or 0.0, 4)
            models_dict[model_name] = entry
        days_list.append(
            {
                "date": day_str,
                "sessions": day_stats.sessions,
                "models": models_dict,
            }
        )

    return {
        "generated": gen_str,
        "currency": "USD",
        "prices_per_million": prices,
        "price_source": price_source,
        "days": days_list,
    }
