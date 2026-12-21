"""Generate the animated artwork used by the README.

Run with ``.venv/bin/python docs/make_readme_images.py``. The images are deliberately
made as GIFs so the glitch animation also works on GitHub's README renderer.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
BLUE = (0, 0, 170)
DEEP = (0, 0, 136)
WHITE = (255, 255, 255)
RED = (255, 85, 85)
CYAN = (85, 255, 255)
MUTED = (170, 170, 170)
MONO = "/usr/share/fonts/TTF/DejaVuSansMono.ttf"
MONO_BOLD = "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf"

SPLASH = """ ██████╗ ███████╗██╗    ██╗██╗███╗   ██╗██████╗
 ██╔══██╗██╔════╝██║    ██║██║████╗  ██║██╔══██╗
 ██████╔╝█████╗  ██║ █╗ ██║██║██╔██╗ ██║██║  ██║
 ██╔══██╗██╔══╝  ██║███╗██║██║██║╚██╗██║██║  ██║
 ██║  ██║███████╗╚███╔███╔╝██║██║ ╚████║██████╔╝██╗
 ╚═╝  ╚═╝╚══════╝ ╚══╝╚══╝ ╚═╝╚═╝  ╚═══╝╚═════╝ ╚═╝"""


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(MONO_BOLD if bold else MONO, size)


def background(size: tuple[int, int]) -> Image.Image:
    image = Image.new("RGB", size, BLUE)
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], 4):
        draw.line((0, y, size[0], y), fill=DEEP, width=1)
    return image


def dither(draw: ImageDraw.ImageDraw, width: int, y: int) -> None:
    for x in range(0, width, 8):
        draw.rectangle((x, y, x + 3, y + 3), fill=WHITE)
        if x % 16 == 0:
            draw.rectangle((x + 4, y + 4, x + 7, y + 7), fill=WHITE)


def splash_frame(glitch: bool, shift: int = 0) -> Image.Image:
    size = (960, 250)
    image = background(size).convert("RGBA")
    draw = ImageDraw.Draw(image)
    dither(draw, size[0], 205)
    dither(draw, size[0], 225)
    x, y = 70 + shift, 28
    f = font(20)
    draw.multiline_text((x, y), SPLASH, font=f, fill=WHITE, spacing=2)
    if glitch:
        # The web UI shows red/cyan ghosts only in short slices. Reproduce that
        # instead of permanently colouring the whole logo.
        for colour, dx, bands in (
            (RED, -4, ((76, 92), (137, 151))),
            (CYAN, 4, ((104, 119), (164, 176))),
        ):
            layer = Image.new("RGBA", size, (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            ld.multiline_text((x + dx, y), SPLASH, font=f, fill=colour, spacing=2)
            mask = Image.new("L", size, 0)
            md = ImageDraw.Draw(mask)
            for top, bottom in bands:
                md.rectangle((0, top, size[0], bottom), fill=255)
            layer.putalpha(ImageChops.multiply(layer.getchannel("A"), mask))
            image.alpha_composite(layer)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 91, size[0], 94), fill=BLUE)
        draw.rectangle((0, 150, size[0], 153), fill=BLUE)
    return image.convert("RGB")


def save_gif(name: str, frames: list[Image.Image], durations: list[int]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUT / name,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
        optimize=True,
    )


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, size: int = 17,
         fill: tuple[int, int, int] = WHITE, *, bold: bool = False) -> None:
    draw.text(xy, value, font=font(size, bold=bold), fill=fill)


def wrap(draw: ImageDraw.ImageDraw, value: str, width: int, size: int = 17) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in value.split():
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font(size)) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def paragraph(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, width: int,
              size: int = 17, fill: tuple[int, int, int] = WHITE, leading: int = 23) -> int:
    x, y = xy
    for line in wrap(draw, value, width, size):
        text(draw, (x, y), line, size, fill)
        y += leading
    return y


def panel(image: Image.Image, box: tuple[int, int, int, int], title: str, subtitle: str) -> None:
    draw = ImageDraw.Draw(image)
    x1, y1, x2, _y2 = box
    draw.rectangle(box, outline=WHITE, width=2)
    draw.rectangle((x1 + 2, y1 + 2, x2 - 2, y1 + 51), fill=DEEP)
    text(draw, (x1 + 18, y1 + 12), title, 20, WHITE, bold=True)
    text(draw, (x1 + 18, y1 + 59), subtitle, 14, MUTED)


def glitch_frame(image: Image.Image, frame: int) -> Image.Image:
    # Hold the diagram still most of the time. When it glitches, move the whole
    # image slightly right and offset the colour channels instead of drawing
    # scan lines through the content.
    # One short glitch per loop; the diagram stays still for the rest of the loop.
    if frame != 0:
        return image
    red, green, blue = image.split()
    coloured = Image.merge(
        "RGB",
        (ImageChops.offset(red, -4, 0), green, ImageChops.offset(blue, 4, 0)),
    )
    result = Image.new("RGB", image.size, BLUE)
    result.paste(coloured, (4, 0))
    return result


def context_diagram() -> list[Image.Image]:
    size = (1280, 720)
    base = background(size)
    panel(base, (28, 70, 620, 640), "BEFORE", "context sent to the model")
    panel(base, (660, 70, 1252, 640), "AFTER", "the rewound context")
    draw = ImageDraw.Draw(base)
    text(draw, (630, 320), "→", 30, CYAN, bold=True)
    left = [
        ("> Fix the failing test.", CYAN),
        ('assistant → bash {"command": "pytest"}', WHITE),
        ("tool → 12 failed · 84 lines of output", MUTED),
        ("  AssertionError: expected 48, got 47", RED),
        ("  ... traceback and repeated pytest output ...", MUTED),
        ("assistant → \"I'll inspect the failure.\"", WHITE),
        ('assistant → bash {"command": "git diff"}', WHITE),
        ("tool → 63 more lines of output", MUTED),
        ("... finished detour: inspected the same test again ...", RED),
    ]
    y = 155
    for value, colour in left:
        y = paragraph(draw, (48, y), value, 540, 17, colour, 25) + 12
    right = [
        ("> Fix the failing test.", CYAN),
        ("<< Rewound. 4 msg · -412 tok", WHITE),
        ("  end-of-turn rewind", MUTED),
        ("assistant → \"I'll inspect the failure.\"", WHITE),
        ("summary: pytest failed; inspect the test output", CYAN),
    ]
    y = 155
    for value, colour in right:
        y = paragraph(draw, (680, y), value, 540, 17, colour, 25) + 12
    text(
        draw, (28, 675), "The append-only log keeps the original; only the model's view is cut.",
        16, MUTED,
    )
    text(draw, (28, 697), "Schematic · token counts are estimates", 13, MUTED)
    # A long hold makes the glitch a brief accent rather than constant motion.
    frames = [glitch_frame(base, i) for i in range(16)]
    return frames


def tools_diagram() -> list[Image.Image]:
    size = (1280, 820)
    base = background(size)
    panel(base, (28, 70, 620, 740), "FAILED TOOL CALL", "a bad call is replaced by its valid retry")
    panel(base, (660, 70, 1252, 740), "EDIT EPISODE", "a run of edits becomes one canonical edit")
    draw = ImageDraw.Draw(base)
    # Failed call: before and after.
    text(draw, (48, 145), "before", 14, MUTED)
    left_before = [
        'assistant → bash {"cmd": "pytest"}',
        'tool → error: unexpected argument "cmd"',
        'assistant → bash {"command": "pytest"}',
        "tool → 12 failed",
    ]
    y = 175
    for value in left_before:
        y = paragraph(draw, (48, y), value, 540, 16, WHITE if "→" in value else MUTED, 23) + 7
    draw.line((48, 340, 600, 340), fill=MUTED, width=1)
    text(draw, (48, 365), "after · folded by default", 14, MUTED)
    text(draw, (48, 405), '▸ bash {"command": "pytest"}', 17, WHITE)
    text(draw, (48, 438), "  retry + result · open to inspect", 15, CYAN)
    text(draw, (48, 500), "The failure stays in the full log.", 15, MUTED)
    # Edit episode: before and after.
    text(draw, (680, 145), "before", 14, MUTED)
    right_before = ["read app.py", "edit app.py", "edit app.py", "read app.py"]
    y = 175
    for value in right_before:
        text(draw, (680, y), value, 16, WHITE)
        y += 30
    draw.line((680, 340, 1232, 340), fill=MUTED, width=1)
    text(draw, (680, 365), "after · folded by default", 14, MUTED)
    text(draw, (680, 405), "▸ edit app.py", 17, WHITE)
    text(draw, (680, 438), "  canonical diff · open to inspect", 15, CYAN)
    text(draw, (680, 475), "▸ read app.py", 17, WHITE)
    text(draw, (680, 508), "  final file · open to inspect", 15, CYAN)
    text(draw, (680, 570), "Failed edits and stale reads disappear.", 15, MUTED)
    text(
        draw, (28, 775), "Both examples collapse automatically when the next step succeeds.",
        16, MUTED,
    )
    text(draw, (28, 797), "Open a folded entry to see the original calls and results.", 13, MUTED)
    frames = [glitch_frame(base, i) for i in range(16)]
    return frames


def main() -> None:
    splash_durations = [180] * 4 + [120, 180, 120, 180]
    diagram_durations = [180] * 16
    splash_frames = [splash_frame(i in (0, 4, 6), 2 if i == 6 else 0) for i in range(8)]
    save_gif("rewind-splash.gif", splash_frames, splash_durations)
    save_gif("rewind-context.gif", context_diagram(), diagram_durations)
    save_gif("rewind-tools.gif", tools_diagram(), diagram_durations)
    for path in sorted(OUT.glob("*.gif")):
        print(path.relative_to(ROOT), path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
