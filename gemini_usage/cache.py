"""JSON per-file cache keyed by (path, size, mtime) for Gemini CLI and pi session logs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

from gemini_usage import paths, usage

CACHE_VERSION = 2


def _load_cache_file(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("version") != CACHE_VERSION:
            return {}
        files = raw.get("files")
        if not isinstance(files, dict):
            return {}
        return {
            str(k): v
            for k, v in files.items()
            if isinstance(k, str) and isinstance(v, dict)
        }
    except (OSError, ValueError, TypeError):
        return {}


def _save_cache_file(cache_path: Path, files_map: dict[str, dict[str, Any]]) -> None:
    payload = {
        "version": CACHE_VERSION,
        "files": files_map,
    }
    tmp_path = cache_path.with_suffix(".json.tmp")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(
            json.dumps(payload, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp_path, cache_path)
    except OSError:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _decode_records(raw_records: Any) -> list[usage.MessageRecord] | None:
    if not isinstance(raw_records, list):
        return None
    out: list[usage.MessageRecord] = []
    for row in raw_records:
        rec = usage.MessageRecord.from_compact(row)
        if rec is None:
            return None
        out.append(rec)
    return out


def load_all_file_records(
    home_dir: Path | None = None,
    data_dir: Path | None = None,
    force_rebuild: bool = False,
    parser: Callable[[Path], list[usage.MessageRecord]] = usage.parse_session_file,
    pi_parser: Callable[[Path], list[usage.MessageRecord]] = usage.parse_pi_session_file,
) -> list[usage.FileRecords]:
    """Load deduplicated records for all Gemini CLI and pi session files using a (path, size, mtime) cache."""
    resolved_data = data_dir if data_dir is not None else paths.get_data_dir()
    cache_path = paths.get_usage_cache_path(resolved_data)

    gemini_files = paths.discover_session_files(home_dir=home_dir)
    pi_files = paths.discover_pi_session_files(home_dir=home_dir)
    discovered: list[tuple[str, Path, Callable[[Path], list[usage.MessageRecord]]]] = [
        (usage.SOURCE_GEMINI_CLI, p, parser) for p in gemini_files
    ] + [
        (usage.SOURCE_PI, p, pi_parser) for p in pi_files
    ]

    cached_files = {} if force_rebuild else _load_cache_file(cache_path)

    new_cache: dict[str, dict[str, Any]] = {}
    results: list[usage.FileRecords] = []
    dirty = force_rebuild or not cache_path.is_file()

    for source, file_path, file_parser in discovered:
        try:
            st = file_path.stat()
        except OSError:
            continue
        key = str(file_path.resolve())
        size = int(st.st_size)
        mtime = float(st.st_mtime)

        entry = cached_files.get(key)
        records: list[usage.MessageRecord] | None = None
        if (
            entry is not None
            and entry.get("size") == size
            and entry.get("mtime") == mtime
            and entry.get("source", usage.SOURCE_GEMINI_CLI) == source
        ):
            records = _decode_records(entry.get("records"))

        if records is None:
            records = file_parser(file_path)
            dirty = True
            new_cache[key] = {
                "size": size,
                "mtime": mtime,
                "source": source,
                "records": [r.to_compact() for r in records],
            }
        else:
            new_cache[key] = entry  # type: ignore[assignment]

        results.append(
            usage.FileRecords(path=key, mtime=mtime, records=records, source=source)
        )

    if len(new_cache) != len(cached_files):
        dirty = True

    if dirty and (discovered or cache_path.is_file()):
        _save_cache_file(cache_path, new_cache)

    return results
