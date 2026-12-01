"""Tests for plugin.json, PNG icon validity, and main.py JSON-RPC v1 end-to-end."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _verify_png_bytes(data: bytes) -> tuple[int, int]:
    """Validate PNG signature, chunk CRCs, IHDR, IDAT decompression, and IEND."""
    if data[:8] != bytes((137, 80, 78, 71, 13, 10, 26, 10)):
        raise AssertionError("Invalid PNG signature")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks: list[bytes] = []
    saw_ihdr = False
    saw_iend = False

    while pos < len(data):
        length, chunk_type = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        chunk_data = data[pos : pos + length]
        pos += length
        (stored_crc,) = struct.unpack(">I", data[pos : pos + 4])
        pos += 4
        calc_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if calc_crc != stored_crc:
            raise AssertionError(f"CRC mismatch in chunk {chunk_type!r}")
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            assert comp == 0 and flt == 0 and interlace == 0
            saw_ihdr = True
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            saw_iend = True
            break

    assert saw_ihdr and saw_iend and idat_chunks
    raw = zlib.decompress(b"".join(idat_chunks))
    bpp = {2: 3, 6: 4}[color_type]
    expected_len = height * (1 + width * bpp * (bit_depth // 8))
    assert len(raw) == expected_len, f"Expected {expected_len} bytes, got {len(raw)}"
    return (width, height)


class TestPluginJsonAndIcon(unittest.TestCase):
    def test_plugin_json_required_fields(self) -> None:
        plugin_json = PROJECT_ROOT / "plugin.json"
        self.assertTrue(plugin_json.is_file(), "plugin.json must exist")
        meta = json.loads(plugin_json.read_text(encoding="utf-8"))
        self.assertEqual(meta["ID"], "2002B22AA36D481A9E0C7CB7849AD76A")
        self.assertEqual(meta["ActionKeyword"], "gem")
        self.assertEqual(meta["Name"], "Gemini Usage")
        self.assertEqual(meta["Language"], "python")
        self.assertEqual(meta["ExecuteFileName"], "main.py")
        self.assertEqual(meta["IcoPath"], "Images" + chr(92) + "icon.png")

    def test_icon_png_exists_and_is_valid_png(self) -> None:
        icon_path = PROJECT_ROOT / "Images" / "icon.png"
        self.assertTrue(icon_path.is_file(), "Images/icon.png must exist")
        w, h = _verify_png_bytes(icon_path.read_bytes())
        self.assertGreaterEqual(w, 32)
        self.assertGreaterEqual(h, 32)

    def test_icon_generator_script_produces_valid_png(self) -> None:
        gen_script = PROJECT_ROOT / "tools" / "generate_icon.py"
        self.assertTrue(gen_script.is_file(), "tools/generate_icon.py must exist")
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "test_icon.png"
            proc = subprocess.run(
                [sys.executable, "-I", str(gen_script), str(out_png)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            w, h = _verify_png_bytes(out_png.read_bytes())
            self.assertEqual((w, h), (64, 64))


class TestMainHandlersAndSubprocess(unittest.TestCase):
    def _write_fixture_home(self, home: Path) -> None:
        chats = home / ".gemini" / "tmp" / "demo-project" / "chats"
        chats.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(
                {
                    "type": "gemini",
                    "id": "e2e-1",
                    "timestamp": "2026-12-01T10:00:00Z",
                    "model": "gemini-4-neon",
                    "tokens": {
                        "input": 1_000_000,
                        "cached": 200_000,
                        "output": 100_000,
                        "thoughts": 50_000,
                        "tool": 0,
                        "total": 1_150_000,
                    },
                }
            ),
            # Duplicate id (last wins)
            json.dumps(
                {
                    "type": "gemini",
                    "id": "e2e-1",
                    "timestamp": "2026-12-01T10:00:05Z",
                    "model": "gemini-4-neon",
                    "tokens": {
                        "input": 1_000_000,
                        "cached": 200_000,
                        "output": 200_000,
                        "thoughts": 50_000,
                        "tool": 0,
                        "total": 1_250_000,
                    },
                }
            ),
            json.dumps(
                {
                    "type": "gemini",
                    "id": "e2e-2",
                    "timestamp": "2026-11-30T12:00:00Z",
                    "model": "gemini-unknown-preview",
                    "tokens": {
                        "input": 500_000,
                        "cached": 0,
                        "output": 100_000,
                        "thoughts": 0,
                        "tool": 0,
                        "total": 600_000,
                    },
                }
            ),
        ]
        nl = chr(10)
        (chats / "session-demo.jsonl").write_text(nl.join(lines) + nl, encoding="utf-8")

    def _run_main(
        self, payload: str, home: Path, data_dir: Path
    ) -> tuple[int, dict, str]:
        env = os.environ.copy()
        env["HOME"] = str(home)
        env["USERPROFILE"] = str(home)
        env["APPDATA"] = str(data_dir / "appdata_missing")
        env["GEMINI_USAGE_DATA_DIR"] = str(data_dir)
        env["GEMINI_USAGE_OFFLINE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-I", str(PROJECT_ROOT / "main.py"), payload],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        # Stdout must contain strictly ONE JSON object with top-level "result"
        stdout_stripped = proc.stdout.strip()
        parsed = json.loads(stdout_stripped)
        self.assertIsInstance(parsed, dict)
        self.assertIn("result", parsed)
        self.assertIsInstance(parsed["result"], list)
        return (proc.returncode, parsed, proc.stderr)

    def test_main_subprocess_queries_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            data_dir = root / "data"
            data_dir.mkdir()
            self._write_fixture_home(home)

            rc, out, _ = self._run_main(
                json.dumps({"method": "query", "parameters": [""]}), home, data_dir
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(out["result"]), 5)
            self.assertEqual(out["result"][-1]["JsonRPCAction"]["method"], "open_report")

            rc_m, out_m, _ = self._run_main(
                json.dumps({"method": "query", "parameters": ["models"]}), home, data_dir
            )
            self.assertEqual(rc_m, 0)
            titles_m = [r["Title"] for r in out_m["result"]]
            self.assertTrue(any("gemini-4-neon" in t for t in titles_m))
            unknown_rows = [r for r in out_m["result"] if "gemini-unknown-preview" in r["Title"]]
            self.assertEqual(len(unknown_rows), 1)
            self.assertIn("no price", unknown_rows[0]["Title"])
            self.assertNotIn("$0", unknown_rows[0]["Title"])

            rc_d, out_d, _ = self._run_main(
                json.dumps({"method": "query", "parameters": ["days"]}), home, data_dir
            )
            self.assertEqual(rc_d, 0)
            self.assertEqual(len(out_d["result"]), 2)

            rc_r, out_r, _ = self._run_main(
                json.dumps({"method": "query", "parameters": ["report"]}), home, data_dir
            )
            self.assertEqual(rc_r, 0)
            self.assertEqual(len(out_r["result"]), 1)
            self.assertEqual(out_r["result"][0]["JsonRPCAction"]["method"], "open_report")

    def test_main_subprocess_empty_home_returns_no_logs_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "empty_home"
            home.mkdir()
            data_dir = root / "data"
            data_dir.mkdir()
            rc, out, _ = self._run_main(
                json.dumps({"method": "query", "parameters": [""]}), home, data_dir
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(out["result"]), 1)
            self.assertIn("~/.gemini/tmp/*/chats/session-*.jsonl", out["result"][0]["SubTitle"])

    def test_main_subprocess_malformed_json_returns_error_row_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            home.mkdir()
            data_dir = root / "data"
            data_dir.mkdir()
            rc, out, _ = self._run_main("{not valid json", home, data_dir)
            self.assertEqual(rc, 0)
            self.assertEqual(len(out["result"]), 1)
            self.assertIn("Error", out["result"][0]["Title"])

    def test_main_copy_and_open_report_methods(self) -> None:
        import main as plugin_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            data_dir = root / "data"
            data_dir.mkdir()
            self._write_fixture_home(home)

            # Test copy passes text via stdin to clip (not shell string)
            with mock.patch("main.subprocess.run") as mock_run:
                res = plugin_main.handle_request(
                    {"method": "copy", "parameters": ["Today summary & $(calc)"]},
                    home_dir=home,
                    data_dir=data_dir,
                    offline=True,
                )
                self.assertEqual(res, [])
                mock_run.assert_called_once()
                args, kwargs = mock_run.call_args
                self.assertEqual(args[0], ["clip"])
                self.assertFalse(kwargs.get("shell", False))
                self.assertIn("input", kwargs)
                decoded = kwargs["input"].decode("utf-16")
                self.assertEqual(decoded, "Today summary & $(calc)")

            # Test open_report writes HTML file and invokes opener
            opened: list[str] = []
            res_open = plugin_main.handle_request(
                {"method": "open_report", "parameters": []},
                home_dir=home,
                data_dir=data_dir,
                offline=True,
                opener=opened.append,
            )
            self.assertEqual(res_open, [])
            self.assertEqual(len(opened), 1)
            report_file = Path(opened[0])
            self.assertTrue(report_file.is_file())
            self.assertIn("Gemini CLI usage", report_file.read_text(encoding="utf-8"))

    def test_main_subprocess_with_gemini_cli_and_pi_sources(self) -> None:
        pi_fixture = PROJECT_ROOT / "tests" / "fixtures" / "pi_session.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            data_dir = root / "data"
            data_dir.mkdir()
            self._write_fixture_home(home)

            pi_dir = home / ".pi" / "agent" / "sessions" / "--demo--"
            pi_dir.mkdir(parents=True)
            (pi_dir / "2026-12-01T10-00-00-000Z_fixture.jsonl").write_text(
                pi_fixture.read_text(encoding="utf-8"), encoding="utf-8"
            )

            # Empty query still returns 5 rows
            rc, out, _ = self._run_main(
                json.dumps({"method": "query", "parameters": [""]}), home, data_dir
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(out["result"]), 5)
            all_time_preview = out["result"][3]["Preview"]["Description"]
            self.assertIn("Gemini CLI", all_time_preview)
            self.assertIn("pi:", all_time_preview)

            # `sources` query returns 2 rows (gemini-cli and pi)
            t0 = time.monotonic()
            rc_s, out_s, _ = self._run_main(
                json.dumps({"method": "query", "parameters": ["sources"]}), home, data_dir
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(rc_s, 0)
            self.assertLess(elapsed, 1.0)
            self.assertEqual(len(out_s["result"]), 2)
            titles = [r["Title"] for r in out_s["result"]]
            self.assertTrue(any("Gemini CLI" in t for t in titles))
            self.assertTrue(any(t.startswith("pi ") for t in titles))


if __name__ == "__main__":
    unittest.main()
