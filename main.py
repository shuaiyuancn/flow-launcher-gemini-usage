"""Flow Launcher JSON-RPC v1 entry point for the Gemini Usage plugin."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)

from gemini_usage import cache, paths, pricing, queries, report, usage


def _resolve_data_dir(explicit_data_dir: Path | None = None) -> Path:
    if explicit_data_dir is not None:
        return Path(explicit_data_dir)
    env_override = os.environ.get("GEMINI_USAGE_DATA_DIR")
    if env_override:
        return Path(env_override)
    return paths.get_data_dir(plugin_dir=Path(PLUGIN_DIR))


def _copy_to_clipboard(text: str) -> None:
    """Copy text to Windows clipboard via clip.exe using stdin (never shell)."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(
        ["clip"],
        input=text.encode("utf-16"),
        shell=False,
        check=False,
        creationflags=creationflags,
    )


def _open_path(path_str: str) -> None:
    startfile = getattr(os, "startfile", None)
    if callable(startfile):
        startfile(path_str)


def handle_request(
    request: dict[str, Any],
    home_dir: Path | None = None,
    data_dir: Path | None = None,
    offline: bool | None = None,
    opener: Callable[[str], Any] = _open_path,
) -> list[dict[str, Any]]:
    """Dispatch a Flow Launcher JSON-RPC v1 request and return result items."""
    method = str(request.get("method") or "").strip()
    raw_params = request.get("parameters")
    params: list[Any] = raw_params if isinstance(raw_params, list) else []

    resolved_data = _resolve_data_dir(data_dir)
    is_offline = (
        offline
        if offline is not None
        else os.environ.get("GEMINI_USAGE_OFFLINE") == "1"
    )

    if method == "copy":
        text = str(params[0]) if params else ""
        if text:
            _copy_to_clipboard(text)
        return []

    if method == "open_report":
        pricing_res = pricing.get_pricing(
            data_dir=resolved_data,
            force_refresh=False,
            allow_background_refresh=False,
        )
        file_records = cache.load_all_file_records(
            home_dir=home_dir,
            data_dir=resolved_data,
            force_rebuild=False,
        )
        summary = usage.aggregate_records(file_records, pricing_res.prices)
        report_data = usage.to_report_dict(
            summary=summary,
            prices=pricing_res.prices,
            price_source=pricing_res.source,
        )
        report_path = report.write_report(
            report_data, paths.get_report_path(resolved_data)
        )
        opener(str(report_path))
        return []

    if method == "query":
        query_text = str(params[0]) if params else ""
        cmd = query_text.strip().lower()

        if cmd == "refresh":
            pricing_res = pricing.get_pricing(
                data_dir=resolved_data,
                force_refresh=not is_offline,
                allow_background_refresh=False,
            )
            file_records = cache.load_all_file_records(
                home_dir=home_dir,
                data_dir=resolved_data,
                force_rebuild=True,
            )
            summary = usage.aggregate_records(file_records, pricing_res.prices)
            return queries.build_refresh_results(summary, pricing_res)

        if cmd == "report":
            return [queries.make_open_report_item()]

        pricing_res = pricing.get_pricing(
            data_dir=resolved_data,
            force_refresh=False,
            allow_background_refresh=not is_offline,
        )
        file_records = cache.load_all_file_records(
            home_dir=home_dir,
            data_dir=resolved_data,
            force_rebuild=False,
        )
        summary = usage.aggregate_records(file_records, pricing_res.prices)
        return queries.build_query_results(query_text, summary)

    return [queries.make_error_item(f"Unsupported RPC method: {method or '(empty)'}")]


def run_cli(argv: list[str] | None = None) -> dict[str, Any]:
    """Parse argv JSON-RPC payload, dispatch safely, and return the response envelope."""
    args = sys.argv[1:] if argv is None else argv
    try:
        if not args:
            request: dict[str, Any] = {"method": "query", "parameters": [""]}
        else:
            parsed = json.loads(args[0])
            if not isinstance(parsed, dict):
                raise ValueError("JSON-RPC payload must be a JSON object")
            request = parsed
        result = handle_request(request)
        return {"result": result}
    except Exception as exc:
        return {"result": [queries.make_error_item(str(exc))]}


def main() -> None:
    response = run_cli()
    sys.stdout.write(json.dumps(response, ensure_ascii=True))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
