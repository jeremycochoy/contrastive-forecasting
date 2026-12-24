"""Draw a figure as an SVG in 4 layers, then render it to a PNG with a headless Chrome.

The variable CHROME gives the path of the Chrome program. Without it, `render` uses the Chrome of the PATH.
"""
import os
import shutil
import subprocess
from html import escape
from pathlib import Path

from PIL import ImageFont

FONT = "'Liberation Sans','DejaVu Sans',sans-serif"
TTF = "/usr/share/fonts/truetype/liberation/LiberationSans-{}.ttf"
INK, MUTED, GHOST = "#1a1a1a", "#555555", "#8c8c8c"
# The tints of the block figure of the paper (Okabe-Ito at 55 %), plus the reddish purple of the same set.
FILL = {"norm": "#F7F097", "attn": "#F1CA73", "ffn": "#A2D6F3", "conv": "#73CAB2", "gate": "#E3B5CF",
        "lin": "#E2E2E2", "data": "#FFFFFF"}


def text_width(s, size, bold=False):
    return ImageFont.truetype(TTF.format("Bold" if bold else "Regular"), size).getlength(s)


def chrome():
    names = ("google-chrome", "chromium", "chromium-browser", "chrome")
    found = os.environ.get("CHROME") or next(filter(None, map(shutil.which, names)), None)
    if not found:
        raise SystemExit("no Chrome: set CHROME to the path of a headless Chrome")
    return found


class Svg:
    """The layers bg, line, box and text, drawn in this order."""

    def __init__(self, width):
        self.width = width
        self.layers = {"bg": [], "line": [], "box": [], "text": []}

    def rect(self, x, y, w, h, fill="none", stroke="#333333", rx=10, sw=2, dash=None, layer="box"):
        dash = f' stroke-dasharray="{dash}"' if dash else ""
        self.layers[layer].append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                                  f'stroke="{stroke}" stroke-width="{sw}"{dash}/>')

    def text(self, x, y, s, size=26, bold=False, anchor="middle", color=INK, italic=False, max_width=None):
        """A line of text. With `max_width`, a text that is too wide prints a warning."""
        if max_width and text_width(s, size, bold) > max_width:
            print(f"TOO WIDE ({text_width(s, size, bold):.0f} > {max_width:.0f}): {s}")
        style = ' font-style="italic"' if italic else ""
        self.layers["text"].append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{"700" if bold else "400"}" '
            f'text-anchor="{anchor}" fill="{color}"{style}>{escape(s)}</text>')

    def line(self, points, color="#333333", sw=2.5, head=False, dash=None, layer="line"):
        d = "M" + " L".join(f"{x},{y}" for x, y in points)
        end = ' marker-end="url(#arrow)"' if head else ""
        dash = f' stroke-dasharray="{dash}"' if dash else ""
        self.layers[layer].append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{end}{dash}/>')

    def area(self, points, color):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points) + " Z"
        self.layers["line"].append(f'<path d="{d}" fill="{color}" stroke="none"/>')

    def dot(self, x, y, r=5):
        self.layers["line"].append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#333333"/>')

    def op(self, x, y, sign, r=20, fill="#FFFFFF"):
        """A circle with + or ×."""
        self.layers["box"].append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="#333333" stroke-width="2.5"/>')
        k = r * (0.5 if sign == "+" else 0.4)
        plus = [((x - k, y), (x + k, y)), ((x, y - k), (x, y + k))]
        cross = [((x - k, y - k), (x + k, y + k)), ((x - k, y + k), (x + k, y - k))]
        for a, b in plus if sign == "+" else cross:
            self.layers["text"].append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" '
                                       f'stroke="{INK}" stroke-width="3"/>')

    def box(self, x, y, w, h, kind, title, sub=(), size=27, sub_size=22, bold=True, dash=None, pad=12):
        """A filled box with a centred title, then smaller lines: `sub` is a line or a list of lines."""
        self.rect(x, y, w, h, FILL.get(kind, kind), dash=dash)
        lines, step = [sub] if isinstance(sub, str) else list(sub), sub_size + 7
        first = y + h / 2 + (size * 0.35 if not lines else -6 - step * (len(lines) - 1) / 2)
        self.text(x + w / 2, first, title, size, bold, max_width=w - 2 * pad)
        for k, line in enumerate(lines):
            self.text(x + w / 2, first + sub_size + 10 + step * k, line, sub_size, color="#2e2e2e", max_width=w - 2 * pad)

    def render(self, height, path, scale=1.5):
        body = "".join("".join(items) for items in self.layers.values())
        marker = ('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                  'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#333333"/></marker></defs>')
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {height}" width="{self.width}" '
               f'height="{height}" font-family="{FONT}">{marker}{body}</svg>')
        html = Path(path).with_suffix(".tmp.html")
        html.write_text('<!doctype html><meta charset="utf-8"><style>body{margin:0}svg{display:block}</style>' + svg)
        subprocess.run([chrome(), "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                        f"--force-device-scale-factor={scale}", f"--window-size={self.width},{int(height)}",
                        f"--screenshot={path}", html.resolve().as_uri()], check=True, capture_output=True, timeout=120)
        html.unlink()
        print("wrote", path)
