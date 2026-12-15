"""Animated speaker lower-thirds (CEMARK brand colours, Montserrat).

Each lower-third is rendered to a transparent .mov (qtrle, RGBA) and later
overlaid on the source video by make_intro.py.
"""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from res import s

ROOT = Path(__file__).resolve().parent.parent
FONTS = ROOT / "assets/fonts"

FPS = 30
DURATION = 7.0           # seconds each lower-third stays on screen
POS_X, BOTTOM_Y = s(48), s(600)  # bottom-left, kept above the burned-in subtitles

NAVY = (15, 16, 59)
LIGHT_BLUE = (0, 149, 214)
WHITE = (255, 255, 255)

# (source-video time in seconds when the lower-third appears, name, role, company)
SPEAKERS = [
    (1.5, "Zeidel Aleksandra", "Kierownik Jakości, Jakości", "Cement Ożarów S.A., Poland"),
    (11.9, "Hutkai David", "Dispatch supervisor", "Turňa nad Bodvou Cement Plant, Slovakia"),
    (31.9, "Hodlevskyi Andriy", "Kiln Coach Engineer, Production", "Podilskyi Cement JSC, Ukraine"),
    (49.9, "Rees Ethan", "Process Coach, Cement & Lime", "Tarmac, England"),
]

F_NAME = ImageFont.truetype(str(FONTS / "Montserrat-ExtraBold.ttf"), s(30))
F_ROLE = ImageFont.truetype(str(FONTS / "Montserrat-Regular.ttf"), s(20))
F_COMP = ImageFont.truetype(str(FONTS / "Montserrat-SemiBold.ttf"), s(18))

BAR_W, PAD_X, PAD_Y = s(8), s(26), s(18)
LINES = [  # (font, colour, y offset inside plate)
    (F_NAME, WHITE, 0),
    (F_ROLE, WHITE, s(44)),
    (F_COMP, LIGHT_BLUE, s(74)),
]
TEXT_H = s(98)
PLATE_H = TEXT_H + 2 * PAD_Y


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(t):
    return 1 - (1 - t) ** 3


def ease_in(t):
    return t ** 3


def prog(t, start, dur):
    return clamp((t - start) / dur)


def plate_width(texts):
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    w = max(d.textlength(txt_, font=f) for txt_, (f, _, _) in zip(texts, LINES))
    return int(BAR_W + 2 * PAD_X + w)


def render(t, texts, canvas_w):
    """Return an RGBA frame (canvas_w x PLATE_H) for local time t."""
    img = Image.new("RGBA", (canvas_w, PLATE_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    full_w = plate_width(texts)

    # in/out progress for each layer
    bar_in, bar_out = ease(prog(t, 0.0, 0.3)), ease_in(prog(t, DURATION - 0.25, 0.25))
    plate_in, plate_out = ease(prog(t, 0.15, 0.5)), ease_in(prog(t, DURATION - 0.6, 0.4))
    bar = bar_in * (1 - bar_out)
    plate = plate_in * (1 - plate_out)

    # plate background (wipe from the left)
    pw = int((full_w - BAR_W) * plate)
    if pw > 0:
        d.rectangle((BAR_W, 0, BAR_W + pw, PLATE_H), fill=NAVY + (225,))

    # text: slides in from the left, staggered; clipped to the plate
    if pw > 0:
        txt = Image.new("RGBA", img.size, (0, 0, 0, 0))
        td = ImageDraw.Draw(txt)
        for i, (line, (font, col, yo)) in enumerate(zip(texts, LINES)):
            p_in = ease(prog(t, 0.4 + 0.1 * i, 0.5))
            p_out = ease_in(prog(t, DURATION - 0.75, 0.3))
            a = p_in * (1 - p_out)
            if a <= 0:
                continue
            x = BAR_W + PAD_X - s(30) * (1 - p_in)
            td.text((x, PAD_Y + yo), line, font=font, fill=col + (int(255 * a),))
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).rectangle((BAR_W, 0, BAR_W + pw, PLATE_H), fill=255)
        txt.putalpha(Image.fromarray(
            (np.asarray(txt.getchannel("A"), np.uint16) * np.asarray(mask) // 255).astype(np.uint8)))
        img.alpha_composite(txt)

    # accent bar (grows from the bottom)
    bh = int(PLATE_H * bar)
    if bh > 0:
        d.rectangle((0, PLATE_H - bh, BAR_W - 1, PLATE_H), fill=LIGHT_BLUE + (255,))
    return img


def render_one(texts, path):
    """Render one animated lower-third to a transparent .mov."""
    cw = plate_width(texts) + 2
    cw += cw % 2
    proc = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{cw}x{PLATE_H}", "-r", str(FPS), "-i", "-",
        "-c:v", "qtrle", "-pix_fmt", "argb", str(path),
    ], stdin=subprocess.PIPE)
    for f in range(int(DURATION * FPS)):
        proc.stdin.write(np.asarray(render(f / FPS, texts, cw)).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit(f"ffmpeg failed on {path}")
    return path


def render_all(out_dir, speakers=SPEAKERS, prefix="lower_third"):
    """Render every lower-third; return [(path, start_sec, x, y), ...]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        (render_one(texts, out_dir / f"{prefix}_{i}.mov"), start, POS_X, BOTTOM_Y - PLATE_H)
        for i, (start, *texts) in enumerate(speakers, 1)
    ]
