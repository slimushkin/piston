"""Renders assets/icon.svg (white rounded tile + the logo path) into assets/piston.ico.

Usage: work\\msst-env\\Scripts\\python tools\\make_icon.py
Then, inside the MSVC environment: rc /nologo /fo assets\\piston.res assets\\piston.rc
(build.rs links assets/piston.res into the exe, so commit the .ico and the .res together).

The logo path uses only M, C and Z, so it is flattened here and filled with Pillow;
no SVG library is needed.
"""
from pathlib import Path
import re

from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
MASTER = 4096          # the tile is drawn once at this size and scaled down
GLYPH = 0.60           # logo size as a share of the tile, same as the transform in icon.svg
RADIUS = 56 / 256      # corner radius of the tile, same as rx in icon.svg
INK = (51, 51, 51)


def subpaths(d):
    """Yields each closed subpath of an absolute M/C/Z path as a list of points."""
    tokens = re.findall(r"[MCZ]|-?\d+(?:\.\d+)?", d)
    points, current, i = [], None, 0
    while i < len(tokens):
        command = tokens[i]
        if command == "M":
            current = (float(tokens[i + 1]), float(tokens[i + 2]))
            points = [current]
            i += 3
        elif command == "C":
            i += 1
            while i < len(tokens) and tokens[i] not in "MCZ":
                (x1, y1), (x2, y2), (x3, y3) = [(float(tokens[i + k]), float(tokens[i + k + 1])) for k in (0, 2, 4)]
                x0, y0 = current
                for step in range(1, 33):
                    t = step / 32
                    a, b, c, e = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
                    points.append((a * x0 + b * x1 + c * x2 + e * x3, a * y0 + b * y1 + c * y2 + e * y3))
                current = (x3, y3)
                i += 6
        elif command == "Z":
            yield points
            i += 1
        else:
            raise ValueError(f"unexpected token {command!r}")


def main():
    svg = (ROOT / "assets" / "icon.svg").read_text(encoding="utf-8")
    paths = list(subpaths(re.search(r'\sd="([^"]+)"', svg).group(1)))
    xs = [x for path in paths for x, _ in path]
    ys = [y for path in paths for _, y in path]
    scale = GLYPH * MASTER / max(max(xs) - min(xs), max(ys) - min(ys))
    dx = MASTER / 2 - scale * (min(xs) + max(xs)) / 2
    dy = MASTER / 2 - scale * (min(ys) + max(ys)) / 2

    glyph = Image.new("1", (MASTER, MASTER), 0)
    for path in paths:  # even-odd fill: holes are subpaths inside other subpaths
        layer = Image.new("1", (MASTER, MASTER), 0)
        ImageDraw.Draw(layer).polygon([(x * scale + dx, y * scale + dy) for x, y in path], fill=1)
        glyph = ImageChops.logical_xor(glyph, layer)

    tile = Image.new("L", (MASTER, MASTER), 0)
    ImageDraw.Draw(tile).rounded_rectangle((0, 0, MASTER - 1, MASTER - 1), radius=RADIUS * MASTER, fill=255)
    master = Image.new("RGBA", (MASTER, MASTER), (255, 255, 255, 0))
    master.paste((255, 255, 255, 255), mask=tile)
    master.paste((*INK, 255), mask=glyph.convert("L"))

    images = [master.resize((size, size), Image.LANCZOS) for size in SIZES]
    out = ROOT / "assets" / "piston.ico"
    images[-1].save(out, sizes=[(size, size) for size in SIZES], append_images=images[:-1])
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
