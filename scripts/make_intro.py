"""Render a ~5 s branded intro (CEMARK brand book colours + Montserrat)
plus a CEMARK logo outro, and join them to the source video with crossfades.

Usage: python3 scripts/make_intro.py
Output: output/intro.mp4, output/Sertification_Program_2026_with_intro.mp4
"""
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import audio_mix
import insert_clip
import lower_thirds
from res import SC, SUFFIX, H, W, s

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
OUT = ROOT / "output"
SRC = ASSETS / "source.mp4"

FPS = 30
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
BADGE = Image.open(ASSETS / ("cro_badge_2026_x4.png" if SC > 1 and (ASSETS / "cro_badge_2026_x4.png").exists() else "cro_badge_2026.png")).convert("RGBA")
BADGE_SIZE = s(330)
BADGE_CY = s(265)

# Soft shadow for the badge
_sh = Image.new("RGBA", (BADGE_SIZE + s(80), BADGE_SIZE + s(80)), (0, 0, 0, 0))
ImageDraw.Draw(_sh).ellipse((s(40), s(48), s(40) + BADGE_SIZE, s(48) + BADGE_SIZE), fill=(0, 0, 0, 150))
SHADOW = _sh.filter(ImageFilter.GaussianBlur(s(18)))

FONT_TITLE = ImageFont.truetype(F_BOLD, s(46))
FONT_SUB = ImageFont.truetype(F_SEMI, s(32))
TITLE = "CRO CERTIFICATION PROGRAM"
SUB = "2026"


def render_frame(t):
    frame = BG.copy().convert("RGBA")

    # ---- Decorative ring (light blue arc sweeping around the badge) ----
    p_ring = ease_out_cubic(progress(t, 0.15, 1.1))
    if p_ring > 0:
        ring = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(ring)
        r = BADGE_SIZE / 2 + s(22)
        box = (W / 2 - r, BADGE_CY - r, W / 2 + r, BADGE_CY + r)
        start = -90 + 360 * 0.15 * t  # slow rotation
        rd.arc(box, start, start + 300 * p_ring, fill=LIGHT_BLUE + (220,), width=s(4))
        r2 = r + s(14)
        box2 = (W / 2 - r2, BADGE_CY - r2, W / 2 + r2, BADGE_CY + r2)
        rd.arc(box2, 180 - 360 * 0.1 * t, 180 - 360 * 0.1 * t + 110 * p_ring,
               fill=WHITE + (90,), width=s(2))
        frame.alpha_composite(ring)

    # ---- Badge: pop-in with ease-out-back, then slow zoom ----
    p_b = progress(t, 0.2, 0.9)
    if p_b > 0:
        k = 0.55 + 0.45 * ease_out_back(p_b)
        k *= 1 + 0.03 * progress(t, 1.1, 3.9)  # gentle push-in
        size = max(2, int(BADGE_SIZE * k))
        badge = BADGE.resize((size, size), Image.LANCZOS)
        a = ease_out_cubic(clamp(p_b * 1.6))
        if a < 1:
            badge.putalpha(badge.getchannel("A").point(lambda v: int(v * a)))
        sh = SHADOW.resize((int(SHADOW.width * k), int(SHADOW.height * k)))
        sh.putalpha(sh.getchannel("A").point(lambda v: int(v * a)))
        frame.alpha_composite(sh, (int(W / 2 - sh.width / 2), int(BADGE_CY - sh.height / 2 + s(4))))
        frame.alpha_composite(badge, (int(W / 2 - size / 2), int(BADGE_CY - size / 2)))

    # ---- Divider line expanding from centre ----
    p_line = ease_out_cubic(progress(t, 1.05, 0.7))
    line_y = s(485)
    if p_line > 0:
        half = s(170) * p_line
        ld = ImageDraw.Draw(frame)
        ld.rectangle((W / 2 - half, line_y, W / 2 + half, line_y + s(3)), fill=LIGHT_BLUE + (255,))

    # ---- Title and year: fade + slide up ----
    for text, font, fill, start, y in (
        (TITLE, FONT_TITLE, WHITE, 1.2, s(515)),
        (SUB, FONT_SUB, LIGHT_BLUE, 1.5, s(585)),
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
            d.text((W / 2 - tw / 2, y + s(25) * (1 - p)), spaced, font=font,
                   fill=fill + (int(255 * p),))
        else:
            tw = d.textlength(text, font=font)
            d.text((W / 2 - tw / 2, y + s(25) * (1 - p)), text, font=font,
                   fill=fill + (int(255 * p),))
        frame.alpha_composite(layer)

    # ---- Fade in from black at the very start ----
    fade = ease_out_cubic(progress(t, 0, 0.35))
    out = np.asarray(frame.convert("RGB"), np.float32) * fade
    return out.astype(np.uint8)


# ---------------------------------------------------------------- outro
OUTRO_SEC = 5.0
LOGO = Image.open(ASSETS / "cemark_logo_white.png").convert("RGBA")
LOGO_W = s(640)
LOGO = LOGO.resize((LOGO_W, round(LOGO.height * LOGO_W / LOGO.width)), Image.LANCZOS)
LOGO_CY = s(300)
FONT_OUTRO = ImageFont.truetype(F_SEMI, s(26))
OUTRO_TEXT = "CRO CERTIFICATION PROGRAM 2026"
BG_OUTRO = make_background()


def render_outro_frame(t):
    frame = BG_OUTRO.copy().convert("RGBA")

    # logo: fade in, rise and settle with a slight scale-up
    p = ease_out_cubic(progress(t, 0.6, 1.1))
    if p > 0:
        k = 0.92 + 0.08 * p + 0.02 * progress(t, 1.7, 2.6)
        lw, lh = int(LOGO.width * k), int(LOGO.height * k)
        logo = LOGO.resize((lw, lh), Image.LANCZOS)
        logo.putalpha(logo.getchannel("A").point(lambda v: int(v * p)))
        frame.alpha_composite(logo, (int(W / 2 - lw / 2), int(LOGO_CY - lh / 2 + s(20) * (1 - p))))

    # divider line + program name
    line_y = LOGO_CY + LOGO.height // 2 + s(55)
    pl = ease_out_cubic(progress(t, 1.4, 0.7))
    if pl > 0:
        half = s(130) * pl
        ImageDraw.Draw(frame).rectangle((W / 2 - half, line_y, W / 2 + half, line_y + s(3)),
                                        fill=LIGHT_BLUE + (255,))
    pt = ease_out_cubic(progress(t, 1.6, 0.7))
    if pt > 0:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        spaced = OUTRO_TEXT.replace(" ", "  ")
        tw = d.textlength(spaced, font=FONT_OUTRO)
        d.text((W / 2 - tw / 2, line_y + s(28) + s(15) * (1 - pt)), spaced, font=FONT_OUTRO,
               fill=WHITE + (int(230 * pt),))
        frame.alpha_composite(layer)

    # fade to black at the very end
    fade = 1 - progress(t, OUTRO_SEC - 0.9, 0.9) ** 2
    return (np.asarray(frame.convert("RGB"), np.float32) * fade).astype(np.uint8)


def render_clip(path, seconds, frame_fn):
    n = int(seconds * FPS)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
        "-t", str(seconds),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(frame_fn(i / FPS).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit(f"ffmpeg failed while encoding {path}")


def video_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    return float(out.strip())


STEMS = ASSETS / "stems"
INSERT_XFADE = 0.5


def ensure_stems():
    """Split the source audio into voice and music with Demucs (cached)."""
    wav = STEMS / "source.wav"
    if not (STEMS / "no_vocals.wav").exists():
        STEMS.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(SRC), "-vn", "-ac", "2",
                        "-ar", "44100", str(wav)], check=True)
        tmp = OUT / "demucs"
        subprocess.run(["python3", "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
                        "-d", "cpu", "-o", str(tmp), str(wav)], check=True)
        for name in ("vocals.wav", "no_vocals.wav"):
            (tmp / "htdemucs/source" / name).replace(STEMS / name)
    return wav, STEMS / "vocals.wav", STEMS / "no_vocals.wav"


def join(intro, inserts, outro, audio, final, lower_thirds=()):
    """inserts: [(video_path, duration), ...] placed between intro and source."""
    starts, t_src, t_outro, _ = timeline([d for _, d in inserts])
    n_ins = len(inserts)
    src_idx = 1 + n_ins
    lt_inputs = []
    sharpen = ",unsharp=5:5:0.5:5:5:0.0" if SC > 1 else ""
    fc = f"[{src_idx}:v]settb=AVTB,fps={FPS},scale={W}:{H}:flags=lanczos{sharpen},setsar=1[s0];"
    for i, (path, start, x, y) in enumerate(lower_thirds):
        lt_inputs += ["-i", str(path)]
        fc += (
            f"[{src_idx + 1 + i}:v]setpts=PTS-STARTPTS+{start}/TB[lt{i}];"
            f"[s{i}][lt{i}]overlay=x={x}:y={y}:eof_action=pass:format=auto[s{i + 1}];"
        )
    out_idx = src_idx + 1 + len(lower_thirds)
    fc += f"[s{len(lower_thirds)}]format=yuv420p[vs];"
    fc += f"[0:v]settb=AVTB,fps={FPS},format=yuv420p[x0];"
    for i in range(n_ins):
        fc += f"[{1 + i}:v]settb=AVTB,fps={FPS},format=yuv420p[i{i}];"
    fc += f"[{out_idx}:v]settb=AVTB,fps={FPS},format=yuv420p[vo];"
    # chain: intro -> insert 1 -> ... -> source -> outro
    segs = [f"i{i}" for i in range(n_ins)] + ["vs", "vo"]
    offs = starts + [t_src, t_outro]
    durs = [XFADE_SEC] + [INSERT_XFADE] * n_ins + [XFADE_SEC]
    last = "x0"
    for k, (seg, off, d) in enumerate(zip(segs, offs, durs)):
        out = "vv" if k == len(segs) - 1 else f"x{k + 1}"
        fc += f"[{last}][{seg}]xfade=transition=fade:duration={d}:offset={off:.3f}[{out}];"
        last = out
    # 1080p: crop the 1972 px wide layout to 16:9 for YouTube
    fc += f"[vv]crop=1920:1080:{(W - 1920) // 2}:0[v];" if W > 1920 else "[vv]null[v];"
    ins_inputs = [a for p, _ in inserts for a in ("-i", str(p))]
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(intro), *ins_inputs, "-i", str(SRC),
        *lt_inputs, "-i", str(outro), "-i", str(audio),
        "-filter_complex", fc.rstrip(";"), "-map", "[v]", "-map", f"{out_idx + 1}:a",
        *(["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-profile:v", "high",
            "-bf", "2", "-g", "15", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "384k"]
          if SC > 1 else
          ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k"]),
        "-shortest", "-movflags", "+faststart", str(final),
    ], check=True)


def timeline(insert_durs):
    """Return (insert start times, source start, outro start, total length)."""
    t = INTRO_SEC - XFADE_SEC
    starts = []
    for d in insert_durs:
        starts.append(t)
        t += d - INSERT_XFADE
    t_src = t
    t_outro = t_src + video_duration(SRC) - XFADE_SEC
    return starts, t_src, t_outro, t_outro + OUTRO_SEC


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    intro, outro = OUT / f"intro{SUFFIX}.mp4", OUT / f"outro{SUFFIX}.mp4"
    final = OUT / f"Sertification_Program_2026_with_intro{SUFFIX}.mp4"
    render_clip(intro, INTRO_SEC, render_frame)
    render_clip(outro, OUTRO_SEC, render_outro_frame)

    src_wav, vocals, music = ensure_stems()
    voice_lufs = float(audio_mix.lufs(vocals)["input_i"])
    built = [insert_clip.build(cfg, OUT / f"insert{SUFFIX}", voice_lufs) for cfg in insert_clip.INSERTS]

    starts, t_src, t_outro, total = timeline([d for _, _, d in built])
    audio = audio_mix.mix(OUT / "soundtrack.wav", source_audio=src_wav, vocals=vocals,
                          music=music, voices=[(v, t) for (_, v, _), t in zip(built, starts)],
                          t_src=t_src, t_outro=t_outro, total=total)
    join(intro, [(p, d) for p, _, d in built], outro, audio, final,
         lower_thirds.render_all(OUT / f"lower_thirds{SUFFIX}"))
    print("done:", final)
