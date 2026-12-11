"""Key and screen images for the Stream Deck, drawn with Pillow; the deck only receives the bytes.

Every image is drawn at ``SCALE`` times its size and shrunk once, so icons and rounded corners stay
smooth at the Neo's 96 x 96 keys. A key that can act has a dark face, its icon large in the key's
colour, a white label and a bar of that colour along its bottom edge; a key that cannot is darker,
icon and label dimmed grey, and says why on the screen when pressed. A key held to confirm fills with
its colour from the bottom. A key that shows something running (REC) is lit in its colour.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from streamdeck_companion.icons import ICONS
from streamdeck_companion.logic import CORRECTING, DISABLED, DISCARD, HOLDING, POLICY, SAVE, Key

KEY_SIZE = (96, 96)
SCREEN_SIZE = (248, 58)
SCALE = 4
_BOLD_FONTS = (
    "/usr/share/fonts/truetype/lato/Lato-Black.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)
_REGULAR_FONTS = (
    "/usr/share/fonts/truetype/lato/Lato-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)
Rgb = tuple[int, int, int]
_WHITE: Rgb = (255, 255, 255)
_DARK_INK: Rgb = (20, 20, 20)
_FACE: Rgb = (27, 32, 39)
"""An enabled key's face."""
_FACE_OFF: Rgb = (14, 17, 21)
_DIM: Rgb = (92, 101, 114)
"""A disabled key's icon and label."""
_TAB: Rgb = (14, 17, 21)
_TAB_SELECTED: Rgb = (44, 52, 63)
_GLYPH: dict[str, Rgb] = {
    CORRECTING: (255, 80, 92),
    SAVE: (82, 214, 139),
    DISCARD: (255, 137, 94),
    POLICY: (255, 210, 74),
    HOLDING: (105, 171, 255),
}
"""Each meaning's colour, lightened so the icon reads on the dark face."""


@cache
def font(size: int, *, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Lato (fonts-lato, on the robot PC) where it is installed, else DejaVu Sans, else Pillow's own font."""
    for path in _BOLD_FONTS if bold else _REGULAR_FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def _rgb(colour: str) -> Rgb:
    value = colour.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def glyph_colour(colour: str) -> Rgb:
    """The icon colour of a key of ``colour``."""
    return _GLYPH.get(colour, _rgb(colour))


def ink_on(colour: str) -> Rgb:
    """Dark ink on a light fill (the yellow), white otherwise."""
    r, g, b = _rgb(colour)
    return _DARK_INK if 0.299 * r + 0.587 * g + 0.114 * b > 160 else _WHITE


def _mix(a: Rgb, b: Rgb, share: float) -> Rgb:
    return tuple(round(x + (y - x) * share) for x, y in zip(a, b, strict=True))  # type: ignore[return-value]


def _fit_size(text: str, width: float, largest: int, smallest: int) -> int:
    """The largest size from ``largest`` down to ``smallest`` at which every line of ``text`` fits ``width``."""
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for size in range(largest, smallest - 1, -1):
        if all(draw.textlength(line, font=font(size)) <= width for line in text.split("\n")):
            return size
    return smallest


def _lines(label: str, width: float, size: int) -> list[str]:
    """The label's lines: its own breaks, and two words split when they do not fit side by side."""
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines: list[str] = []
    for line in label.split("\n"):
        words = line.split()
        if len(words) == 2 and draw.textlength(line, font=font(size)) > width:
            lines.extend(words)
        else:
            lines.append(line)
    return lines


def _centred(draw: ImageDraw.ImageDraw, y: float, text: str, size: int, fill: Rgb, *, bold: bool = True) -> None:
    width = draw.textlength(text, font=font(size, bold=bold))
    draw.text(((KEY_SIZE[0] * SCALE - width) / 2, y), text, font=font(size, bold=bold), fill=fill)


def _tab(key: Key) -> Image.Image:
    """A mode key: a tab, lit and underlined when it is the mode the deck shows."""
    s = SCALE
    w, h = KEY_SIZE[0] * s, KEY_SIZE[1] * s
    image = Image.new("RGB", (w, h), _TAB_SELECTED if key.selected else _TAB)
    draw = ImageDraw.Draw(image)
    size = _fit_size(key.label, w - 16 * s, 19 * s, 12 * s)
    _centred(draw, (h - size) / 2 - 6 * s, key.label, size, _WHITE if key.selected else _DIM)
    if key.selected:
        draw.rounded_rectangle((16 * s, h - 22 * s, w - 16 * s, h - 16 * s), radius=3 * s, fill=_WHITE)
    return image


def key_image(key: Key, *, progress: float | None = None, working: bool = False) -> Image.Image:  # noqa: PLR0912 - one branch per look
    """Draw ``key``. ``progress`` (0 to 1) fills a held key from the bottom; ``working`` marks it while it sends."""
    if key.mode is not None:
        return _tab(key).resize(KEY_SIZE, Image.Resampling.LANCZOS)
    s = SCALE
    w, h = KEY_SIZE[0] * s, KEY_SIZE[1] * s
    enabled = key.colour != DISABLED
    accent = glyph_colour(key.colour) if enabled else _DIM
    if key.live:
        face = _mix((0, 0, 0), _rgb(key.colour), 0.42)
    elif enabled:
        face = _FACE
    else:
        face = _FACE_OFF
    image = Image.new("RGB", (w, h), face)
    draw = ImageDraw.Draw(image)
    if progress:
        top = h - h * min(max(progress, 0.0), 1.0)
        draw.rectangle((0, top, w, h), fill=_mix(face, _rgb(key.colour), 0.85))
    if key.live:
        draw.rectangle((2 * s, 2 * s, w - 3 * s, h - 3 * s), outline=accent, width=3 * s)
    elif enabled and key.label:
        draw.rectangle((0, h - 6 * s, w, h), fill=accent)
    if not key.label and not key.icon:
        return image.resize(KEY_SIZE, Image.Resampling.LANCZOS)

    label_ink = _WHITE if enabled else _DIM
    icon_ink = (_WHITE if key.live else accent) if enabled else _DIM
    size = _fit_size(key.label, w - 12 * s, 17 * s, 15 * s)
    lines = _lines(key.label, w - 12 * s, size)
    size = _fit_size("\n".join(lines), w - 10 * s, size, 11 * s)
    text_h = len(lines) * (size + 1 * s) + (15 * s if key.detail else 0)
    icon_fn = ICONS.get(key.icon)
    icon_size = 0 if icon_fn is None else min(40 * s, h - text_h - 22 * s)
    gap = 5 * s if icon_fn is not None else 0
    y = (h - 4 * s - (icon_size + gap + text_h)) / 2
    if icon_fn is not None:
        left = (w - icon_size) / 2
        hole = face if not progress else _mix(face, _rgb(key.colour), 0.85)
        icon_fn(draw, (left, y, left + icon_size, y + icon_size), icon_ink, hole)
        y += icon_size + gap
    for line in lines:
        _centred(draw, y - 2 * s, line, size, label_ink)
        y += size + 1 * s
    if key.detail:
        _centred(draw, y, key.detail, 14 * s, label_ink, bold=False)
    if working:
        image = Image.blend(image, Image.new("RGB", (w, h), (0, 0, 0)), 0.5)
        draw = ImageDraw.Draw(image)
        for i in range(3):
            cx, cy, r = w / 2 + (i - 1) * 16 * s, h / 2, 5 * s
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=_WHITE)
    return image.resize(KEY_SIZE, Image.Resampling.LANCZOS)


def _fit(text: str, size: int, width: float, *, bold: bool = True) -> str:
    """``text`` cut with an ellipsis to fit ``width`` pixels."""
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    if draw.textlength(text, font=font(size, bold=bold)) <= width:
        return text
    while text and draw.textlength(text + "…", font=font(size, bold=bold)) > width:
        text = text[:-1]
    return text + "…"


TOUCHSCREEN_SIZE = (800, 100)


def touchscreen_image(
    cells: list[tuple[str, str, str, float, str]],
    *,
    message: str | None = None,
) -> Image.Image:
    """Draw the Stream Deck + 800x100 touch strip as 4 equal 200x100 dial cells.

    Each cell is ``(header, tag, value, bar_fraction_0_to_1, accent_hex)``.
    If ``message`` is set, a slim amber banner appears across the bottom of the strip.
    """
    w, h = TOUCHSCREEN_SIZE
    image = Image.new("RGB", (w, h), (10, 12, 16))
    draw = ImageDraw.Draw(image)
    cell_w = w // 4
    for i, (head, tag, val, frac, accent_hex) in enumerate(cells[:4]):
        x0 = i * cell_w
        x1 = x0 + cell_w
        if i > 0:
            draw.line([(x0, 6), (x0, h - 6)], fill=(34, 40, 50), width=2)
        accent = glyph_colour(accent_hex) if accent_hex != DISABLED else _DIM
        draw.text((x0 + 12, 10), _fit(head.upper(), 13, cell_w - 72), font=font(13), fill=(150, 160, 176))
        if tag:
            tw = draw.textlength(tag, font=font(12, bold=False))
            draw.text((x1 - 12 - tw, 10), tag, font=font(12, bold=False), fill=(180, 192, 210))
        draw.text((x0 + 12, 34), _fit(val, 22, cell_w - 24), font=font(22), fill=accent if val != "Unrated" else _DIM)
        bar_y = h - 22 if not message else h - 30
        draw.rounded_rectangle((x0 + 12, bar_y, x1 - 12, bar_y + 8), radius=4, fill=(28, 33, 42))
        fill_w = round((cell_w - 24) * min(max(frac, 0.0), 1.0))
        if fill_w > 2:
            draw.rounded_rectangle((x0 + 12, bar_y, x0 + 12 + fill_w, bar_y + 8), radius=4, fill=accent)
    if message:
        draw.rectangle((0, h - 22, w, h), fill=(36, 26, 10))
        draw.text((14, h - 19), _fit(message, 15, w - 28), font=font(15), fill=(255, 194, 72))
    return image


def screen_image(lines: tuple[str, str], colour: str, message: str | None = None) -> Image.Image:
    """The info screen: a band in the driver's colour with the first line, the second line underneath.

    A message (a refusal, or ``Saved``) replaces the second line, in amber.
    """
    s = SCALE
    w, h = SCREEN_SIZE[0] * s, SCREEN_SIZE[1] * s
    image = Image.new("RGB", (w, h), (12, 14, 18))
    draw = ImageDraw.Draw(image)
    band = 28 * s
    draw.rectangle((0, 0, w, band), fill=_rgb(colour) if colour != DISABLED else (40, 44, 52))
    first, second = lines
    ink = ink_on(colour) if colour != DISABLED else _WHITE
    draw.text((8 * s, 4 * s), _fit(first, 18 * s, w - 16 * s), font=font(18 * s), fill=ink)
    if message:
        draw.text((8 * s, band + 5 * s), _fit(message, 15 * s, w - 16 * s), font=font(15 * s), fill=(255, 184, 48))
    else:
        text = _fit(second, 15 * s, w - 16 * s, bold=False)
        draw.text((8 * s, band + 5 * s), text, font=font(15 * s, bold=False), fill=(214, 218, 226))
    return image.resize(SCREEN_SIZE, Image.Resampling.LANCZOS)
