"""Path discovery helpers for Gemini CLI and pi agent logs and plugin data."""

from __future__ import annotations

import glob
import os
from pathlib import Path

PLUGIN_NAME = "Gemini Usage"
USAGE_CACHE_FILENAME = "usage_cache.json"
PRICING_CACHE_FILENAME = "pricing_cache.json"
REPORT_FILENAME = "gemini-usage.html"


def get_plugin_dir() -> Path:
    """Return the root directory of the plugin (parent of gemini_usage/)."""
    return Path(__file__).resolve().parent.parent


def get_home_dir(home_dir: Path | None = None) -> Path:
    """Resolve user home directory, honoring an explicit HOME override when set."""
    if home_dir is not None:
        return Path(home_dir)
    env_home = os.environ.get("HOME")
    if env_home:
        return Path(env_home)
    env_profile = os.environ.get("USERPROFILE")
    if env_profile:
        return Path(env_profile)
    return Path.home()


def get_data_dir(
    plugin_dir: Path | None = None,
    appdata_dir: Path | None = None,
) -> Path:
    """Return Flow Launcher's plugin data dir if it exists, else the plugin dir."""
    resolved_plugin = (
        Path(plugin_dir) if plugin_dir is not None else get_plugin_dir()
    )
    resolved_appdata: Path | None
    if appdata_dir is not None:
        resolved_appdata = Path(appdata_dir)
    else:
        env_appdata = os.environ.get("APPDATA")
        resolved_appdata = Path(env_appdata) if env_appdata else None

    if resolved_appdata is not None:
        flow_data_dir = (
            resolved_appdata
            / "FlowLauncher"
            / "Settings"
            / "Plugins"
            / PLUGIN_NAME
        )
        if flow_data_dir.is_dir():
            return flow_data_dir

    return resolved_plugin


def discover_session_files(home_dir: Path | None = None) -> list[Path]:
    """Find all ~/.gemini/tmp/<project>/chats/session-*.jsonl files."""
    base = get_home_dir(home_dir) / ".gemini" / "tmp"
    if not base.is_dir():
        return []
    pattern = os.path.join(str(base), "*", "chats", "session-*.jsonl")
    matches = glob.glob(pattern)
    return sorted(Path(p) for p in matches if os.path.isfile(p))


def discover_pi_session_files(home_dir: Path | None = None) -> list[Path]:
    """Find all ~/.pi/agent/sessions/<cwd-slug>/*.jsonl files."""
    base = get_home_dir(home_dir) / ".pi" / "agent" / "sessions"
    if not base.is_dir():
        return []
    pattern = os.path.join(str(base), "*", "*.jsonl")
    matches = glob.glob(pattern)
    return sorted(Path(p) for p in matches if os.path.isfile(p))


def get_usage_cache_path(data_dir: Path) -> Path:
    return Path(data_dir) / USAGE_CACHE_FILENAME


def get_pricing_cache_path(data_dir: Path) -> Path:
    return Path(data_dir) / PRICING_CACHE_FILENAME


def get_report_path(data_dir: Path) -> Path:
    return Path(data_dir) / REPORT_FILENAME
