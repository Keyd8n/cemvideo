"""Render a ~5 s branded intro (CEMARK brand book colours + Montserrat)
and join it to the source video with a crossfade.

Usage: python3 scripts/make_intro.py
Output: output/intro.mp4, output/Sertification_Program_2026_with_intro.mp4
"""
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import lower_thirds

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
OUT = ROOT / "output"
SRC = ASSETS / "source.mp4"

W, H, FPS = 1314, 720, 30
INTRO_SEC = 5.0
XFADE_SEC = 1.0

# Brand book p.06
NAVY = (15, 16, 59)        # Pantone 282 C
MID_BLUE = (0, 74, 155)    # Pantone 7686 C
LIGHT_BLUE = (0, 149, 214)  # Pantone 2925 C
WHITE = (255, 255, 255)

F_BOLD = str(ASSETS / "fonts/Montserrat-ExtraBold.ttf")
F_SEMI = str(ASSETS / "fonts/Montserrat-SemiBold.ttf")


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease_out_cubic(t):
    return 1 - (1 - t) ** 3


def ease_out_back(t, s=1.4):
    t -= 1
    return t * t * ((s + 1) * t + s) + 1


def progress(t, start, dur):
    return clamp((t - start) / dur)


def make_background():
    """Navy radial gradient with a soft mid-blue glow behind the badge."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2, H * 0.40
    d = np.sqrt(((x - cx) / W) ** 2 + ((y - cy) / H) ** 2)
    glow = np.clip(1 - d / 0.55, 0, 1) ** 2
    navy = np.array(NAVY, np.float32)
    mid = np.array(MID_BLUE, np.float32)
    img = navy + (mid - navy) * (glow[..., None] * 0.55)
    # slight vignette
    vig = np.clip(1 - (d - 0.35) * 0.6, 0.75, 1)[..., None]
    return Image.fromarray(np.clip(img * vig, 0, 255).astype(np.uint8), "RGB")


BG = make_background()
BADGE = Image.open(ASSETS / "cro_badge_2026.png").convert("RGBA")
BADGE_SIZE = 330
BADGE_CY = 265

# Soft shadow for the badge
_sh = Image.new("RGBA", (BADGE_SIZE + 80, BADGE_SIZE + 80), (0, 0, 0, 0))
ImageDraw.Draw(_sh).ellipse((40, 48, 40 + BADGE_SIZE, 48 + BADGE_SIZE), fill=(0, 0, 0, 150))
SHADOW = _sh.filter(ImageFilter.GaussianBlur(18))

FONT_TITLE = ImageFont.truetype(F_BOLD, 46)
FONT_SUB = ImageFont.truetype(F_SEMI, 32)
TITLE = "CRO CERTIFICATION PROGRAM"
SUB = "2026"


def render_frame(t):
    frame = BG.copy().convert("RGBA")

    # ---- Decorative ring (light blue arc sweeping around the badge) ----
    p_ring = ease_out_cubic(progress(t, 0.15, 1.1))
    if p_ring > 0:
        ring = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(ring)
        r = BADGE_SIZE / 2 + 22
        box = (W / 2 - r, BADGE_CY - r, W / 2 + r, BADGE_CY + r)
        start = -90 + 360 * 0.15 * t  # slow rotation
        rd.arc(box, start, start + 300 * p_ring, fill=LIGHT_BLUE + (220,), width=4)
        r2 = r + 14
        box2 = (W / 2 - r2, BADGE_CY - r2, W / 2 + r2, BADGE_CY + r2)
        rd.arc(box2, 180 - 360 * 0.1 * t, 180 - 360 * 0.1 * t + 110 * p_ring,
               fill=WHITE + (90,), width=2)
        frame.alpha_composite(ring)

    # ---- Badge: pop-in with ease-out-back, then slow zoom ----
    p_b = progress(t, 0.2, 0.9)
    if p_b > 0:
        s = 0.55 + 0.45 * ease_out_back(p_b)
        s *= 1 + 0.03 * progress(t, 1.1, 3.9)  # gentle push-in
        size = max(2, int(BADGE_SIZE * s))
        badge = BADGE.resize((size, size), Image.LANCZOS)
        a = ease_out_cubic(clamp(p_b * 1.6))
        if a < 1:
            badge.putalpha(badge.getchannel("A").point(lambda v: int(v * a)))
        sh = SHADOW.resize((int(SHADOW.width * s), int(SHADOW.height * s)))
        sh.putalpha(sh.getchannel("A").point(lambda v: int(v * a)))
        frame.alpha_composite(sh, (int(W / 2 - sh.width / 2), int(BADGE_CY - sh.height / 2 + 4)))
        frame.alpha_composite(badge, (int(W / 2 - size / 2), int(BADGE_CY - size / 2)))

    # ---- Divider line expanding from centre ----
    p_line = ease_out_cubic(progress(t, 1.05, 0.7))
    line_y = 485
    if p_line > 0:
        half = 170 * p_line
        ld = ImageDraw.Draw(frame)
        ld.rectangle((W / 2 - half, line_y, W / 2 + half, line_y + 3), fill=LIGHT_BLUE + (255,))

    # ---- Title and year: fade + slide up ----
    for text, font, fill, start, y in (
        (TITLE, FONT_TITLE, WHITE, 1.2, 515),
        (SUB, FONT_SUB, LIGHT_BLUE, 1.5, 585),
    ):
        p = ease_out_cubic(progress(t, start, 0.7))
        if p <= 0:
            continue
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        # letter spacing for the year
        if text == SUB:
            spaced = " ".join(text)
            tw = d.textlength(spaced, font=font)
            d.text((W / 2 - tw / 2, y + 25 * (1 - p)), spaced, font=font,
                   fill=fill + (int(255 * p),))
        else:
            tw = d.textlength(text, font=font)
            d.text((W / 2 - tw / 2, y + 25 * (1 - p)), text, font=font,
                   fill=fill + (int(255 * p),))
        frame.alpha_composite(layer)

    # ---- Fade in from black at the very start ----
    fade = ease_out_cubic(progress(t, 0, 0.35))
    out = np.asarray(frame.convert("RGB"), np.float32) * fade
    return out.astype(np.uint8)


def render_intro(path):
    n = int(INTRO_SEC * FPS)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
        "-t", str(INTRO_SEC),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(render_frame(i / FPS).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit("ffmpeg failed while encoding intro")


def join(intro, final, lower_thirds=()):
    offset = INTRO_SEC - XFADE_SEC
    # Speaker lower-thirds are overlaid on the source video (its own timeline)
    lt_inputs = []
    lt_filters = f"[1:v]settb=AVTB,fps={FPS},scale={W}:{H},setsar=1[s0];"
    for i, (path, start, x, y) in enumerate(lower_thirds):
        idx = i + 2
        lt_inputs += ["-i", str(path)]
        lt_filters += (
            f"[{idx}:v]setpts=PTS-STARTPTS+{start}/TB[lt{i}];"
            f"[s{i}][lt{i}]overlay=x={x}:y={y}:eof_action=pass:format=auto[s{i + 1}];"
        )
    fc = (
        lt_filters
        + f"[s{len(lower_thirds)}]format=yuv420p[v1];"
        f"[0:v]settb=AVTB,fps={FPS},format=yuv420p[v0];"
        f"[v0][v1]xfade=transition=fade:duration={XFADE_SEC}:offset={offset}[v];"
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo[a0];"
        f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo[a1];"
        f"[a0][a1]acrossfade=d={XFADE_SEC}:c1=tri:c2=tri[a]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(intro), "-i", str(SRC), *lt_inputs,
        "-filter_complex", fc, "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(final),
    ], check=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    intro = OUT / "intro.mp4"
    final = OUT / "Sertification_Program_2026_with_intro.mp4"
    render_intro(intro)
    join(intro, final, lower_thirds.render_all(OUT / "lower_thirds"))
    print("done:", final)
