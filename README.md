# Gemini Usage (Flow Launcher Plugin)

A Python Flow Launcher plugin that reads your local Gemini CLI and [pi](https://github.com/badlogic/pi-mono) agent session logs and shows token usage and **estimated** API spend for API-key users, plus an interactive HTML usage report.

## Features

- Fast local-only log parsing for both Gemini CLI (`~/.gemini/tmp/*/chats/session-*.jsonl`) and pi agent (`~/.pi/agent/sessions/*/*.jsonl`, `provider: "google"` records only) with a per-file `(path, size, mtime)` JSON cache so repeat queries complete well under 1 second.
- Local-time calendar day bucketing (converted from UTC timestamps).
- Per-source breakdown (`Gemini CLI` and `pi`) in Flow Launcher preview panels, the `gem sources` query, and the interactive HTML report.
- Date-aware Gemini Developer API standard paid-tier pricing (including scheduled price changes such as `gemini-4-carbon` on `2026-12-01` and `gemini-3.8-flash` on `2027-01-01`).
- Unknown models still have their tokens counted and display `no price` (never `$0`).
- One-click interactive HTML report with stacked daily cost, token, and per-source SVG charts.

## Installation

1. Copy this plugin folder into your Flow Launcher plugins directory:
   ```
   %APPDATA%\FlowLauncher\Plugins\Gemini Usage
   ```
2. Restart Flow Launcher.
3. Open Flow Launcher and type `gem`.

Requires Flow Launcher's embedded Python 3.11+ (uses Python standard library only; no `pip` dependencies).

## Commands

| Query | Description |
| --- | --- |
| `gem` | Summary rows for **Today**, **Last 7 days**, **This month**, **All time**, plus **Open full report**. |
| `gem sources` | One row per usage source (**Gemini CLI**, **pi**) with calls, sessions, tokens, and estimated cost. |
| `gem models` | One row per model with calls, tokens, and estimated cost. |
| `gem days` | Daily usage, newest first (up to 31 days). |
| `gem YYYY-MM-DD` | Usage breakdown for a specific local calendar date. |
| `gem week` | Alias for **Last 7 days**. |
| `gem month` | Alias for **This month**. |
| `gem report` | Direct shortcut to generate and open the full HTML report. |
| `gem refresh` | Synchronously refresh online prices (5 s timeout) and rebuild the usage cache. |

Press **Enter** on any stats row to copy its summary text to the clipboard. Press **Enter** on **Open full report** to write and open the HTML report in your default browser.

## How Cost Is Estimated

Costs shown by this plugin are **estimates** calculated from your local Gemini CLI and pi session logs using Gemini Developer API standard paid-tier list prices (USD per 1M tokens) — **not an official invoice or Google Cloud bill**.

For each deduplicated Gemini response:

```
cost = ((input - cached) * input_rate
        + cached * cache_read_rate
        + (output + thoughts) * output_rate) / 1,000,000
```

- `cached` is treated as a subset of `input`.
- `thoughts` (thinking tokens) are billed at the output token rate.
- Rates are applied according to the local calendar date of each record.
- Bundled defaults cover `gemini-4-neon`, `gemini-4-carbon` (before and from `2026-12-01`), and `gemini-3.8-flash` (before and from `2027-01-01`).
- Models without a known price have their tokens counted and display `no price`.

### pi Agent Support & Token Semantics

- Session files are discovered under `~/.pi/agent/sessions/<cwd-slug>/*.jsonl` (if the folder is absent, pi contributes no data and no error is raised). One pi session file counts as one session.
- Only records with `type == "message"`, `message.role == "assistant"`, `message.provider == "google"`, and a `message.usage` object are counted. Non-Google providers (Anthropic, OpenAI, etc.) are ignored.
- pi's `message.usage` fields differ from Gemini CLI's and are normalised before aggregation and pricing:
  - `usage.input` already **excludes** `usage.cacheRead` (`totalTokens == input + output + cacheRead`), and `usage.cacheWrite` is treated as uncached input. Normalised uncached input = `input + cacheWrite`, cached = `cacheRead`.
  - `usage.output` already **includes** `usage.reasoning`. Normalised non-thinking output = `max(0, output - reasoning)` and thinking = `reasoning`, so thinking tokens are billed at the output rate without being double-counted.
- Costs for pi calls are computed from this plugin's date-aware price table (identical to Gemini CLI); pi's own `usage.cost.total` is not used for totals.

### Message Deduplication

- **Gemini CLI — within a session file:** Gemini CLI re-appends the same message record (`id`) as tool calls update. Each session file is deduplicated by `id` (last occurrence wins), and this per-file deduplication is preserved in the cached file entry.
- **Gemini CLI — across session files:** If the same message `id` appears in more than one session file (for example, a resumed or copied session), aggregation deduplicates across files by `id`, keeping the record with the latest timestamp (breaking ties by newer file `mtime`, then file path) so messages are never double-counted.
- **pi agent:** Records are deduplicated by `message.responseId` when present (both within a file and across files), or by the record `id` within its own file when `responseId` is absent.

## Cache & Report Location

Runtime cache files (`usage_cache.json`, `pricing_cache.json`) and the generated HTML report (`gemini-usage.html`) are stored in:

```
%APPDATA%\FlowLauncher\Settings\Plugins\Gemini Usage
```

if that directory exists, otherwise inside the plugin folder itself.

## Privacy

- Reads **only local files** under `~/.gemini/tmp/*/chats/session-*.jsonl` and `~/.pi/agent/sessions/*/*.jsonl`. Your prompts, responses, and usage statistics never leave your machine.
- The **only** network request is an optional, best-effort HTTPS GET to the public pricing page (`https://aistudio.google.com/docs/pricing`) at most once every 24 hours (with a 5-second timeout, never blocking normal queries). If offline or unavailable, the plugin falls back to the stored pricing cache and then to bundled defaults.

## Development & Tests

Run the `unittest` suite from the repository root:

```powershell
python -I -m unittest discover -s tests -v
```

Regenerate the plugin icon (`Images/icon.png`) using only stdlib (`zlib` + `struct`):

```powershell
python -I tools/generate_icon.py
```

## License

MIT License — see [LICENSE](LICENSE).
