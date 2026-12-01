"""Generate Images/icon.png using Python stdlib only (zlib + struct)."""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path

PNG_SIGNATURE = bytes((137, 80, 78, 71, 13, 10, 26, 10))


def _chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_rgba_png(width: int, height: int, pixels: bytearray) -> bytes:
    """Encode an RGBA bytearray (len == width * height * 4) as a valid PNG."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    raw = bytearray()
    row_bytes = width * 4
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        start = y * row_bytes
        raw.extend(pixels[start : start + row_bytes])
    compressed = zlib.compress(bytes(raw), level=9)
    return (
        PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def render_icon_rgba(size: int = 64) -> bytearray:
    """Render a crisp 64x64 rounded dark-neutral tile with a 4-point Gemini star."""
    pixels = bytearray(size * size * 4)
    half = (size - 1) / 2.0
    box_half = size * 0.44
    corner_r = size * 0.18
    star_r = size * 0.30

    for y in range(size):
        dy = y - half
        for x in range(size):
            dx = x - half
            # Signed distance to rounded square
            qx = abs(dx) - (box_half - corner_r)
            qy = abs(dy) - (box_half - corner_r)
            outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
            inside = min(max(qx, qy), 0.0)
            sd_box = outside + inside - corner_r

            idx = (y * size + x) * 4
            if sd_box > 1.0:
                continue

            alpha_bg = max(0.0, min(1.0, 0.5 - sd_box))
            # Subtle vertical gradient on neutral dark surface (#1b1b1b -> #2c2c2c)
            t = y / max(1, size - 1)
            bg_r = 27 + t * 18
            bg_g = 27 + t * 18
            bg_b = 30 + t * 22

            # Astroid / 4-point Gemini star: (|x|/R)^0.55 + (|y|/R)^0.55 <= 1
            ax = abs(dx) / star_r
            ay = abs(dy) / star_r
            star_val = (ax ** 0.58) + (ay ** 0.58)
            star_cov = max(0.0, min(1.0, (1.0 - star_val) * 10.0))

            # Clean white-blue star highlight
            fg_r = 235.0 - t * 25.0
            fg_g = 242.0 - t * 12.0
            fg_b = 255.0

            out_r = bg_r * (1.0 - star_cov) + fg_r * star_cov
            out_g = bg_g * (1.0 - star_cov) + fg_g * star_cov
            out_b = bg_b * (1.0 - star_cov) + fg_b * star_cov

            pixels[idx] = int(round(max(0.0, min(255.0, out_r))))
            pixels[idx + 1] = int(round(max(0.0, min(255.0, out_g))))
            pixels[idx + 2] = int(round(max(0.0, min(255.0, out_b))))
            pixels[idx + 3] = int(round(alpha_bg * 255.0))

    return pixels


def generate_icon(output_path: Path, size: int = 64) -> Path:
    pixels = render_icon_rgba(size=size)
    png_bytes = encode_rgba_png(size, size, pixels)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(png_bytes)
    return output_path


def main() -> None:
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
    else:
        target = Path(__file__).resolve().parent.parent / "Images" / "icon.png"
    generate_icon(target)


if __name__ == "__main__":
    main()
