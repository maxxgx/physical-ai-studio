"""Key and screen images for the Stream Deck, drawn with Pillow; the deck only receives the bytes."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from streamdeck_companion.logic import Key

KEY_SIZE = (96, 96)
SCREEN_SIZE = (248, 58)
_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


@cache
def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """DejaVu Sans Bold where it is installed (Ubuntu), else Pillow's own font."""
    for path in _FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def _rgb(colour: str) -> tuple[int, int, int]:
    value = colour.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def ink_on(colour: str) -> tuple[int, int, int]:
    """Dark text on a light key (the yellow, a selected mode), light text otherwise."""
    r, g, b = _rgb(colour)
    return (26, 26, 26) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (240, 242, 245)


def _wrap(text: str, width: int, size: int) -> list[str]:
    """Split ``text`` into lines that fit ``width`` pixels, keeping its own line breaks."""
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines: list[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}".strip()
            if line and draw.textlength(candidate, font=font(size)) > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return lines


def key_image(key: Key) -> Image.Image:
    """The label large and centred; on a disabled key, the reason small underneath."""
    image = Image.new("RGB", KEY_SIZE, _rgb(key.colour))
    draw = ImageDraw.Draw(image)
    ink = ink_on(key.colour)
    label_size = 17 if max(len(line) for line in key.label.split("\n")) <= 7 else 14
    lines = _wrap(key.label, KEY_SIZE[0] - 8, label_size)
    reason = _wrap(key.reason, KEY_SIZE[0] - 8, 11)[:3] if key.reason else []
    height = len(lines) * (label_size + 3) + (len(reason) * 13 + 4 if reason else 0)
    y = (KEY_SIZE[1] - height) / 2
    for line in lines:
        width = draw.textlength(line, font=font(label_size))
        draw.text(((KEY_SIZE[0] - width) / 2, y), line, font=font(label_size), fill=ink)
        y += label_size + 3
    if reason:
        y += 4
        for line in reason:
            width = draw.textlength(line, font=font(11))
            draw.text(((KEY_SIZE[0] - width) / 2, y), line, font=font(11), fill=(170, 176, 186))
            y += 13
    if key.selected:
        draw.rectangle((2, 2, KEY_SIZE[0] - 3, KEY_SIZE[1] - 3), outline=(0, 104, 181), width=4)
    return image


def _fit(text: str, size: int, width: int) -> str:
    """``text`` cut with an ellipsis to fit ``width`` pixels."""
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    if draw.textlength(text, font=font(size)) <= width:
        return text
    while text and draw.textlength(text + "…", font=font(size)) > width:
        text = text[:-1]
    return text + "…"


def screen_image(lines: tuple[str, str], colour: str, message: str | None = None) -> Image.Image:
    """Two lines on the info screen, a coloured bar on the left; a refusal replaces the second line."""
    image = Image.new("RGB", SCREEN_SIZE, (16, 18, 22))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 7, SCREEN_SIZE[1]), fill=_rgb(colour))
    first, second = lines
    width = SCREEN_SIZE[0] - 18
    draw.text((14, 6), _fit(first, 15, width), font=font(15), fill=(240, 242, 245))
    if message:
        draw.text((14, 32), _fit(message, 13, width), font=font(13), fill=(255, 176, 32))
    else:
        draw.text((14, 32), _fit(second, 13, width), font=font(13), fill=(170, 176, 186))
    return image
