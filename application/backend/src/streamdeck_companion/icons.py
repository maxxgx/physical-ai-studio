"""Key icons for the Stream Deck, drawn with Pillow shapes so they need no icon font.

Each icon draws into a square box of a supersampled image (the key is drawn at ``SCALE`` times its
size and shrunk once at the end, which smooths every edge).
"""

from __future__ import annotations

import math
from collections.abc import Callable

from PIL import ImageDraw

Box = tuple[float, float, float, float]
"""Left, top, right, bottom of the square the icon fills."""
Ink = tuple[int, int, int]
Icon = Callable[[ImageDraw.ImageDraw, Box, Ink, Ink], None]
"""``(draw, box, ink, background)``: the background colour cuts holes (a robot's eyes, say)."""


def _grid(box: Box) -> Callable[[float, float], tuple[float, float]]:
    """Map 0..1 icon coordinates into ``box``."""
    left, top, right, bottom = box
    return lambda x, y: (left + x * (right - left), top + y * (bottom - top))


def _width(box: Box, share: float) -> int:
    return max(1, round((box[2] - box[0]) * share))


def record(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, _bg: Ink) -> None:
    """A filled dot, as on any recorder."""
    p = _grid(box)
    draw.ellipse((*p(0.18, 0.18), *p(0.82, 0.82)), fill=ink)


def check(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, _bg: Ink) -> None:
    """A tick."""
    p = _grid(box)
    draw.line([p(0.14, 0.54), p(0.40, 0.78), p(0.88, 0.24)], fill=ink, width=_width(box, 0.15), joint="curve")
    for x, y in ((0.14, 0.54), (0.40, 0.78), (0.88, 0.24)):
        r = _width(box, 0.075)
        cx, cy = p(x, y)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ink)


def cross(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, _bg: Ink) -> None:
    """An X."""
    p = _grid(box)
    width = _width(box, 0.15)
    r = width / 2
    for a, b in (((0.2, 0.2), (0.8, 0.8)), ((0.8, 0.2), (0.2, 0.8))):
        draw.line([p(*a), p(*b)], fill=ink, width=width)
        for x, y in (a, b):
            cx, cy = p(x, y)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ink)


def play(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, _bg: Ink) -> None:
    """A triangle pointing right."""
    p = _grid(box)
    draw.polygon([p(0.26, 0.14), p(0.88, 0.5), p(0.26, 0.86)], fill=ink)


def stop(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, _bg: Ink) -> None:
    """A square."""
    p = _grid(box)
    draw.rounded_rectangle((*p(0.2, 0.2), *p(0.8, 0.8)), radius=_width(box, 0.08), fill=ink)


def pause(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, _bg: Ink) -> None:
    """Two bars: the follower holds still."""
    p = _grid(box)
    radius = _width(box, 0.05)
    draw.rounded_rectangle((*p(0.2, 0.16), *p(0.42, 0.84)), radius=radius, fill=ink)
    draw.rounded_rectangle((*p(0.58, 0.16), *p(0.8, 0.84)), radius=radius, fill=ink)


def robot(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, bg: Ink) -> None:
    """A robot head: the model drives."""
    p = _grid(box)
    draw.line([p(0.5, 0.24), p(0.5, 0.1)], fill=ink, width=_width(box, 0.07))
    cx, cy = p(0.5, 0.09)
    r = _width(box, 0.07)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ink)
    draw.rounded_rectangle((*p(0.12, 0.26), *p(0.88, 0.86)), radius=_width(box, 0.14), fill=ink)
    for x in (0.34, 0.66):
        ex, ey = p(x, 0.5)
        r = _width(box, 0.085)
        draw.ellipse((ex - r, ey - r, ex + r, ey + r), fill=bg)
    draw.rounded_rectangle((*p(0.34, 0.68), *p(0.66, 0.75)), radius=_width(box, 0.03), fill=bg)


def hand(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, _bg: Ink) -> None:
    """An open hand: you take over."""
    p = _grid(box)
    width = _width(box, 0.13)
    r = width / 2
    for x, top in ((0.3, 0.24), (0.44, 0.12), (0.58, 0.14), (0.72, 0.26)):
        draw.line([p(x, top), p(x, 0.56)], fill=ink, width=width)
        cx, cy = p(x, top)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ink)
    draw.line([p(0.16, 0.5), p(0.3, 0.66)], fill=ink, width=width)  # thumb
    cx, cy = p(0.16, 0.5)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ink)
    draw.rounded_rectangle((*p(0.24, 0.46), *p(0.78, 0.9)), radius=_width(box, 0.16), fill=ink)


def headset(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, bg: Ink) -> None:
    """A VR headset: the leader drives the follower."""
    p = _grid(box)
    draw.rounded_rectangle((*p(0.08, 0.28), *p(0.92, 0.72)), radius=_width(box, 0.14), fill=ink)
    for x in (0.31, 0.69):
        ex, ey = p(x, 0.5)
        r = _width(box, 0.11)
        draw.ellipse((ex - r, ey - r, ex + r, ey + r), fill=bg)
    draw.polygon([p(0.42, 0.72), p(0.5, 0.6), p(0.58, 0.72)], fill=bg)  # nose


def resume(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, bg: Ink) -> None:
    """A tick, then play: keep the take-over and hand back to the model."""
    p = _grid(box)
    check(draw, (*p(0.0, 0.22), *p(0.5, 0.72)), ink, bg)
    draw.polygon([p(0.56, 0.2), p(1.0, 0.5), p(0.56, 0.8)], fill=ink)


def trash(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, _bg: Ink) -> None:
    """A bin: throw the episode away."""
    p = _grid(box)
    width = _width(box, 0.07)
    draw.rounded_rectangle((*p(0.12, 0.2), *p(0.88, 0.3)), radius=_width(box, 0.03), fill=ink)
    draw.rounded_rectangle((*p(0.38, 0.1), *p(0.62, 0.2)), radius=_width(box, 0.03), outline=ink, width=width)
    draw.polygon([p(0.2, 0.34), p(0.8, 0.34), p(0.74, 0.9), p(0.26, 0.9)], fill=ink)


def arrows(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, _bg: Ink) -> None:
    """Two arrows round a circle: run again."""
    p = _grid(box)
    left, top = p(0.14, 0.14)
    right, bottom = p(0.86, 0.86)
    width = _width(box, 0.11)
    draw.arc((left, top, right, bottom), 200, 340, fill=ink, width=width)
    draw.arc((left, top, right, bottom), 20, 160, fill=ink, width=width)
    cx, cy, radius = (left + right) / 2, (top + bottom) / 2, (right - left) / 2
    for angle in (340, 160):
        a = math.radians(angle)
        x, y = cx + radius * math.cos(a), cy + radius * math.sin(a)
        size = (right - left) * 0.2
        t = a + math.pi / 2  # tangent, the way the arc runs
        tip = (x + size * math.cos(t), y + size * math.sin(t))
        n = a  # outward normal
        draw.polygon(
            [
                tip,
                (x + size * 0.8 * math.cos(n), y + size * 0.8 * math.sin(n)),
                (x - size * 0.8 * math.cos(n), y - size * 0.8 * math.sin(n)),
            ],
            fill=ink,
        )


def home(draw: ImageDraw.ImageDraw, box: Box, ink: Ink, bg: Ink) -> None:
    """A house: go home."""
    p = _grid(box)
    draw.polygon([p(0.5, 0.1), p(0.92, 0.48), p(0.08, 0.48)], fill=ink)
    draw.rectangle((*p(0.2, 0.44), *p(0.8, 0.9)), fill=ink)
    draw.rounded_rectangle((*p(0.42, 0.6), *p(0.58, 0.9)), radius=_width(box, 0.03), fill=bg)


ICONS: dict[str, Icon] = {
    "home": home,
    "record": record,
    "check": check,
    "cross": cross,
    "play": play,
    "stop": stop,
    "pause": pause,
    "robot": robot,
    "hand": hand,
    "headset": headset,
    "resume": resume,
    "trash": trash,
    "arrows": arrows,
}
