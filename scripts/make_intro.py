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
LOGO_SEC = 4.5   # may grow by < 1 bar so the closing music lands on the beat (fit_outro_to_bars)
LOGO = Image.open(ASSETS / "cemark_logo_white.png").convert("RGBA")
LOGO_W = s(640)
LOGO = LOGO.resize((LOGO_W, round(LOGO.height * LOGO_W / LOGO.width)), Image.LANCZOS)
LOGO_CY = s(300)
FONT_OUTRO = ImageFont.truetype(F_SEMI, s(26))
OUTRO_TEXT = "CRO CERTIFICATION PROGRAM 2026"
BG_OUTRO = make_background()


def render_logo_card(t):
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
    fade = 1 - progress(t, LOGO_SEC - 0.9, 0.9) ** 2
    return (np.asarray(frame.convert("RGB"), np.float32) * fade).astype(np.uint8)


# ------------------------------------------------- closing statement + photo
STATEMENT_SEC = 12.5        # photo + text card, then 1 s crossfade into the logo card
OUTRO_SEC = STATEMENT_SEC - 1.0 + LOGO_SEC
STATEMENT = [  # (appears at, paragraph); *word* = highlighted
    (0.6, "Certification turns knowledge into proven competence, and competence "
          "into better production performance."),
    (3.4, "It is a continuous process, and our development will continue."),
    (6.2, "Together, we will *keep* *learning* and *keep* *raising* *the* *standard* "
           "across all our plants."),
]
PANEL_W = s(560)
TEXT_X, TEXT_W = s(72), s(420)
PHOTO_X, PHOTO_RAMP = PANEL_W - s(50), s(70)  # photo starts here, soft left edge
F_LIGHT = str(ASSETS / "fonts/Montserrat-Light.ttf")
FONT_ST = ImageFont.truetype(F_LIGHT, s(23))
FONT_ST_HI = ImageFont.truetype(F_SEMI, s(23))
FONT_LABEL = ImageFont.truetype(F_SEMI, s(14))
LINE_H, PARA_GAP = s(34), s(24)
PHOTO = Image.open(ASSETS / "outro_group_photo.png").convert("RGB")
PHOTO_FOCUS = (845, 650)    # centre of the group in the photo
SMALL_LOGO = LOGO.resize((s(170), round(LOGO.height * s(170) / LOGO.width)), Image.LANCZOS)


def _layout_statement():
    """Word boxes for every paragraph: [(para, x, y, word, font, colour)]."""
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    space = d.textlength(" ", font=FONT_ST)
    words, y = [], 0
    for pi, (_, text) in enumerate(STATEMENT):
        x = 0
        for raw in text.split():
            hi = raw.startswith("*")
            w = raw.strip("*")
            font = FONT_ST_HI if hi else FONT_ST
            wl = d.textlength(w, font=font)
            if x and x + wl > TEXT_W:
                x, y = 0, y + LINE_H
            words.append((pi, x, y, w, font, LIGHT_BLUE if hi else WHITE))
            x += wl + space
        y += LINE_H + PARA_GAP
    height = y - PARA_GAP
    top = (H - height) // 2 + s(10)
    return [(pi, TEXT_X + x, top + y, w, f, c) for pi, x, y, w, f, c in words], top, height


ST_WORDS, ST_TOP, ST_HEIGHT = _layout_statement()


def _photo_layer(t):
    """Right-hand photo with a slow push-in, blended into the panel."""
    pw = W - PHOTO_X
    aspect = pw / H
    ch = 1190 / (1 + 0.06 * progress(t, 0, STATEMENT_SEC))
    cw = ch * aspect
    fx, fy = PHOTO_FOCUS
    x0 = min(max(fx - cw / 2, 0), PHOTO.width - cw)
    y0 = min(max(fy - ch / 2, 0), PHOTO.height - ch)
    img = PHOTO.resize((pw, H), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch)).convert("RGBA")
    ramp = np.linspace(0, 1, PHOTO_RAMP) ** 1.5
    a = np.ones((H, pw), np.float32)
    a[:, :PHOTO_RAMP] = ramp[None, :]
    img.putalpha(Image.fromarray((a * 255).astype(np.uint8)))
    return img


def render_statement(t):
    frame = BG_OUTRO.copy().convert("RGBA")
    # photo: fade in and drift in from the right
    p = ease_out_cubic(progress(t, 0.0, 0.8))
    if p > 0:
        ph = _photo_layer(t)
        ph.putalpha(ph.getchannel("A").point(lambda v: int(v * p)))
        frame.alpha_composite(ph, (PHOTO_X + int(s(40) * (1 - p)), 0))

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # accent bar growing alongside the text
    pb = ease_out_cubic(progress(t, 0.3, 0.8))
    if pb > 0:
        d.rectangle((s(44), ST_TOP, s(44) + s(4), ST_TOP + int(ST_HEIGHT * pb)),
                    fill=LIGHT_BLUE + (255,))
    # label above, small logo below
    pl = ease_out_cubic(progress(t, 0.3, 0.6))
    if pl > 0:
        d.text((TEXT_X, ST_TOP - s(44)), "  ".join("CRO CERTIFICATION PROGRAM 2026".split()),
               font=FONT_LABEL, fill=LIGHT_BLUE + (int(255 * pl),))
        lg = SMALL_LOGO.copy()
        lg.putalpha(lg.getchannel("A").point(lambda v: int(v * pl)))
        layer.alpha_composite(lg, (TEXT_X, H - s(40) - lg.height))
    # paragraphs: fade + rise in; earlier ones dim when the next one arrives
    for pi, (start, _) in enumerate(STATEMENT):
        pin = ease_out_cubic(progress(t, start, 0.6))
        if pin <= 0:
            continue
        nxt = STATEMENT[pi + 1][0] if pi + 1 < len(STATEMENT) else None
        dim = 1 - 0.4 * (ease_out_cubic(progress(t, nxt, 0.6)) if nxt else 0)
        dy = int(s(14) * (1 - pin))
        for wpi, x, y, w, font, col in ST_WORDS:
            if wpi == pi:
                d.text((x, y + dy), w, font=font, fill=col + (int(255 * pin * dim),))
    frame.alpha_composite(layer)
    return np.asarray(frame.convert("RGB"))


def render_outro_frame(t):
    """Statement card, crossfading (1 s) into the CEMARK logo card."""
    x0 = STATEMENT_SEC - 1.0
    if t < x0:
        return render_statement(t)
    logo = render_logo_card(t - x0)
    if t >= STATEMENT_SEC:
        return logo
    k = (t - x0) / 1.0
    return (render_statement(t) * (1 - k) + logo * k).astype(np.uint8)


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
        subprocess.run(["python3", "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs_ft",
                        "-d", "cpu", "-o", str(tmp), str(wav)], check=True)
        for name in ("vocals.wav", "no_vocals.wav"):
            (tmp / "htdemucs_ft/source" / name).replace(STEMS / name)
    return wav, STEMS / "vocals.wav", STEMS / "no_vocals.wav"


# Edit order between intro and outro: an insert name (insert_clip.INSERTS) or a
# (start, end) slice of the source video, cut at its own scene changes.
SRC_CUTS = (31.1, 84.5667)  # Hodlevskyi starts / final group photo starts
TIMELINE = [
    "turchak_1",
    "milosavljevic",
    (0.0, SRC_CUTS[0]),          # Zeidel, Hutkai
    "turchak_2",
    (SRC_CUTS[0], SRC_CUTS[1]),  # Hodlevskyi, Rees
    "turchak",
    (SRC_CUTS[1], None),         # group photo
]


def fit_inserts_to_bars():
    """An insert between two source slices replaces (duration - 2 crossfades)
    of music; make that a whole number of bars by cutting head silence or
    holding the last frame (to the nearest video frame)."""
    for i, it in enumerate(TIMELINE):
        if not isinstance(it, str) or i == 0 or i == len(TIMELINE) - 1:
            continue
        if isinstance(TIMELINE[i - 1], str) or isinstance(TIMELINE[i + 1], str):
            continue
        if i == len(TIMELINE) - 2:
            continue  # the last insert is under the closing music (fit_outro_to_bars)
        cfg = next(c for c in insert_clip.INSERTS if c["name"] == it)
        d, _, _ = insert_clip.probe(cfg["clip"])
        gap = d - 2 * INSERT_XFADE
        options = [n * audio_mix.BAR - gap for n in range(1, 8)]
        # prefer cutting at most 0.9 s of head silence, else padding < 0.15 s
        delta = min((x for x in options if -0.9 <= x <= 0.15), key=abs)
        delta = round(delta * FPS) / FPS
        cfg["trim_start" if delta < 0 else "pad_end"] = abs(delta)
        print(f"{it}: {'trim' if delta < 0 else 'pad'} {abs(delta):.3f}s to fit whole bars")


def fit_outro_to_bars(insert_durs):
    """The closing music runs from the last insert to the end of the video and
    ends with the source's own clean finale. Hold the logo card a little longer
    (< 1 bar) so the jump back in the music at the last cut is whole bars."""
    global LOGO_SEC, OUTRO_SEC
    LOGO_SEC, OUTRO_SEC = 4.5, STATEMENT_SEC - 1.0 + 4.5
    items, _, total = layout(insert_durs)
    last_src = [it for it in items if it["kind"] == "src"][-2]
    e = last_src["start"] + last_src["dur"]
    shift = total - e - (video_duration(SRC) - last_src["b"])
    extra = round((math.ceil(shift / audio_mix.BAR) * audio_mix.BAR - shift) * FPS) / FPS
    LOGO_SEC += extra
    OUTRO_SEC += extra
    print(f"outro: {OUTRO_SEC:.3f}s (logo hold +{extra:.3f}s for whole bars)")


def layout(insert_durs):
    """Place every TIMELINE item. Returns (items, t_outro, total) where items are
    dicts with kind/start/dur (+ name or src slice)."""
    src_len = video_duration(SRC)
    items, t = [], INTRO_SEC - XFADE_SEC
    for i, it in enumerate(TIMELINE):
        if isinstance(it, str):
            d = insert_durs[it]
            items.append({"kind": "insert", "name": it, "start": t, "dur": d})
        else:
            a, b = it[0], src_len if it[1] is None else it[1]
            d = b - a
            items.append({"kind": "src", "a": a, "b": b, "start": t, "dur": d})
        t += d - (XFADE_SEC if i == len(TIMELINE) - 1 else INSERT_XFADE)
    return items, t, t + OUTRO_SEC


def join(intro, built, outro, audio, final, lower_thirds=()):
    """built: {insert name: (video_path, duration)}."""
    items, t_outro, _ = layout({k: d for k, (_, d) in built.items()})
    names = [it["name"] for it in items if it["kind"] == "insert"]
    slices = [it for it in items if it["kind"] == "src"]
    src_idx = 1 + len(names)
    lt_inputs = []
    sharpen = ",unsharp=5:5:0.5:5:5:0.0" if SC > 1 else ""
    fc = f"[{src_idx}:v]settb=1/{FPS},fps={FPS},scale={W}:{H}:flags=lanczos{sharpen},setsar=1[s0];"
    for i, (path, start, x, y) in enumerate(lower_thirds):
        lt_inputs += ["-i", str(path)]
        fc += (
            f"[{src_idx + 1 + i}:v]setpts=PTS-STARTPTS+{start}/TB[lt{i}];"
            f"[s{i}][lt{i}]overlay=x={x}:y={y}:eof_action=pass:format=auto[s{i + 1}];"
        )
    out_idx = src_idx + 1 + len(lower_thirds)
    fc += f"[s{len(lower_thirds)}]format=yuv420p,split={len(slices)}" + "".join(
        f"[sp{j}]" for j in range(len(slices))) + ";"
    for j, it in enumerate(slices):
        fc += (f"[sp{j}]trim=start={it['a']:.4f}:end={it['b']:.4f},"
               f"setpts=PTS-STARTPTS,settb=1/{FPS}[src{j}];")
    fc += f"[0:v]settb=1/{FPS},fps={FPS},format=yuv420p[x0];"
    for i in range(len(names)):
        fc += f"[{1 + i}:v]settb=1/{FPS},fps={FPS},format=yuv420p[i{i}];"
    fc += f"[{out_idx}:v]settb=1/{FPS},fps={FPS},format=yuv420p[vo];"

    segs, offs, durs = [], [], []
    ni = nj = 0
    for k, it in enumerate(items):
        if it["kind"] == "insert":
            segs.append(f"i{ni}"); ni += 1
        else:
            segs.append(f"src{nj}"); nj += 1
        offs.append(it["start"])
        durs.append(XFADE_SEC if k == 0 else INSERT_XFADE)
    segs.append("vo"); offs.append(t_outro); durs.append(XFADE_SEC)
    last = "x0"
    for k, (seg, off, d) in enumerate(zip(segs, offs, durs)):
        out = "vv" if k == len(segs) - 1 else f"x{k + 1}"
        fc += f"[{last}][{seg}]xfade=transition=fade:duration={d}:offset={off:.3f}[{out}];"
        last = out
    # 1080p: crop the 1972 px wide layout to 16:9 for YouTube
    fc += f"[vv]crop=1920:1080:{(W - 1920) // 2}:0[v]" if W > 1920 else "[vv]null[v]"
    ins_inputs = [a for n in names for a in ("-i", str(built[n][0]))]
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(intro), *ins_inputs, "-i", str(SRC),
        *lt_inputs, "-i", str(outro), "-i", str(audio),
        "-filter_complex", fc, "-map", "[v]", "-map", f"{out_idx + 1}:a",
        *(["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-profile:v", "high",
            "-bf", "2", "-g", "15", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "384k"]
          if SC > 1 else
          ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k"]),
        "-shortest", "-movflags", "+faststart", str(final),
    ], check=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    intro, outro = OUT / f"intro{SUFFIX}.mp4", OUT / f"outro{SUFFIX}.mp4"
    final = OUT / f"Sertification_Program_2026_with_intro{SUFFIX}.mp4"
    render_clip(intro, INTRO_SEC, render_frame)

    src_wav, vocals, music = ensure_stems()
    voice_lufs = float(audio_mix.lufs(vocals)["input_i"])
    fit_inserts_to_bars()
    built, voices = {}, {}
    for cfg in insert_clip.INSERTS:
        video, voice, dur = insert_clip.build(cfg, OUT / f"insert{SUFFIX}", voice_lufs)
        built[cfg["name"]], voices[cfg["name"]] = (video, dur), voice
    fit_outro_to_bars({k: d for k, (_, d) in built.items()})
    render_clip(outro, OUTRO_SEC, render_outro_frame)

    items, t_outro, total = layout({k: d for k, (_, d) in built.items()})
    audio = audio_mix.mix(
        OUT / "soundtrack.wav", source_audio=src_wav, vocals=vocals, music=music,
        voices=[(voices[it["name"]], it["start"]) for it in items if it["kind"] == "insert"],
        src_slices=[(it["a"], it["b"], it["start"]) for it in items if it["kind"] == "src"],
        total=total)
    join(intro, built, outro, audio, final, lower_thirds.render_all(OUT / f"lower_thirds{SUFFIX}"))
    print("done:", final)
