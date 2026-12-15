"""Prepare extra speaker clips inserted between the intro and the first
speaker of the source video (in the order of INSERTS).

* landscape clips are scaled/cropped to the main frame; vertical clips are
  centred on a blurred, enlarged copy of themselves
* subtitles are burned in with the same look as the source video
* the speaker lower-third is added
* the voice is cleaned up and loudness-matched; the background music is laid
  underneath later by audio_mix, so it runs continuously into the source.
"""
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

import lower_thirds
from res import H, SC, W, s

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"

NATALIYA = ("Turchak Nataliya", "HR Project Manager", "CEMARK, Podilskiy Cement JSC")

# "speaker": lower-third shown from "lower_third_start" s (None = no lower-third)
# "subtitles": (start, end, line1, line2) — timed to the pauses in the speech
INSERTS = [
    {
        "name": "turchak_1",
        "clip": ASSETS / "insert_turchak_1.mp4",
        "speaker": NATALIYA,
        "lower_third_start": 1.0,
        # transcribed with Whisper (word timestamps)
        "subtitles": [
            (0.80, 2.60, "The goal of the project is simple,", ""),
            (2.95, 5.80, "is to improve technical competences", "of our operators"),
            (5.80, 8.05, "and through that", "production performance."),
        ],
    },
    {
        "name": "turchak_2",
        "clip": ASSETS / "insert_turchak_2.mp4",
        "speaker": None,
        "subtitles": [
            (0.85, 5.00, "Certification makes competences", "visible and consistent."),
        ],
    },
    {
        "name": "turchak",
        "clip": ASSETS / "insert_turchak.mp4",
        "speaker": None,
        "subtitles": [
            (1.10, 5.60, "Now 8 plants take part in", "this certification"),
            (5.80, 8.45, "and we see great improvements", "at each location"),
        ],
    },
    {
        "name": "caruntu",
        "clip": ASSETS / "insert_caruntu.mp4",   # 4.95-14.75 s of the original
        "speaker": ("Caruntu Mariana", "Production Coordinator", "Hoghiz, Romania"),
        "lower_third_start": 1.0,
        "voice_stem": ASSETS / "stems/caruntu/vocals.wav",
        "noise_stem": ASSETS / "stems/caruntu/no_vocals.wav",
        "noise_db": -15,
        # transcribed with Whisper (word timestamps)
        "subtitles": [
            (0.25, 4.85, "For me, certification is about so much more",
             "than earning a certificate or checking a box."),
            (5.05, 9.55, "It's about growing skills, building confidence",
             "and creating opportunities to keep learning."),
        ],
    },
    {
        "name": "milosavljevic",
        "clip": ASSETS / "insert_milosavljevic.mp4",
        "speaker": ("Milosavljević Dragan", "Production Coach", "Popovac Plant, Moravacem, Serbia"),
        "lower_third_start": 1.0,
        # Demucs-separated voice / plant noise; the noise is kept quietly for ambience
        "voice_stem": ASSETS / "stems/milosavljevic/vocals.wav",
        "noise_stem": ASSETS / "stems/milosavljevic/no_vocals.wav",
        "noise_db": -18,
        # transcribed with Whisper (word timestamps), names corrected
        "subtitles": [
            (1.00, 6.00, "Hello everyone, I'm Dragan, production", "coach from Moravacem, Popovac."),
            (6.80, 10.20, "I'm happy to be part", "of this project"),
            (10.22, 15.40, "and share experience with colleagues", "from other seven plants and my team."),
            (16.30, 18.80, "It brings valuable knowledge", ""),
            (18.86, 22.60, "and we have already received", "positive feedback from all teams."),
        ],
    },
]

FPS = 30
SUB_FONT = ImageFont.truetype(str(FONTS / "Montserrat-Regular.ttf"), s(25))
SUB_LAST_BASELINE = s(682)  # matches the burned-in subtitles of the source
SUB_LINE_H = s(30)


def subtitle_png(line1, line2, path):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    lines = [l for l in (line1, line2) if l]
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd, d = ImageDraw.Draw(shadow), ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        y = SUB_LAST_BASELINE - SUB_LINE_H * (len(lines) - 1 - i)
        x = W / 2 - d.textlength(line, font=SUB_FONT) / 2
        sd.text((x + s(1), y + s(2)), line, font=SUB_FONT, fill=(0, 0, 0, 200), anchor="ls",
                stroke_width=s(2), stroke_fill=(0, 0, 0, 160))
        d.text((x, y), line, font=SUB_FONT, fill=(255, 255, 255, 255), anchor="ls")
    shadow = shadow.filter(ImageFilter.GaussianBlur(1.5 * SC))
    shadow.alpha_composite(img)
    shadow.save(path)
    return path


def probe(path):
    """Return (duration, displayed_width, displayed_height) honouring rotation."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:stream_side_data=rotation:format=duration", "-of", "default=nw=1",
         str(path)], capture_output=True, text=True, check=True).stdout
    kv = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
    w, h = int(kv["width"]), int(kv["height"])
    if abs(int(float(kv.get("rotation", 0)))) in (90, 270):
        w, h = h, w
    return float(kv["duration"]), w, h


def frame_filter(w, h, ai=False):
    """ffmpeg filter that turns input 0 into a W x H frame labelled [b0]."""
    sharpen = "" if ai else ",unsharp=5:5:0.6:5:5:0.0"
    if w / h >= 1.2:  # landscape: fill and crop
        return (f"[0:v]fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={W}:{H}{sharpen},setsar=1[b0];")
    # vertical / square: sharp clip centred over a blurred, darkened fill
    return (
        f"[0:v]fps={FPS},split[fg0][bg0];"
        f"[bg0]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
        f"gblur=sigma={s(40)},eq=brightness=-0.08:saturation=0.85[bg];"
        f"[fg0]scale=-2:{H}:flags=lanczos{'' if ai else ',unsharp=5:5:0.4:5:5:0.0'}[fg];"
        f"[bg][fg]overlay=x=(W-w)/2:y=0,setsar=1[b0];"
    )


def build(cfg, out_dir, voice_lufs):
    """Render one prepared clip (video only) and its cleaned-up voice track.

    voice_lufs: loudness to match the voices of the source video
    Returns (video_path, voice_wav_path, duration).
    """
    out_dir = out_dir / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    dur, cw, ch = probe(cfg["clip"])
    # optional retiming (see make_intro.fit_inserts_to_bars): cut silence at the
    # head, or hold the last frame a moment longer
    trim, pad = cfg.get("trim_start", 0.0), cfg.get("pad_end", 0.0)
    dur = dur - trim + pad
    # use the AI-upscaled picture (scripts/upscale.py) when rendering above 720p
    up = ASSETS / "upscaled" / cfg["clip"].name
    ai = SC > 1 and up.exists()
    picture = up if ai else cfg["clip"]
    subs = [subtitle_png(a, b, out_dir / f"sub_{i}.png")
            for i, (_, _, a, b) in enumerate(cfg["subtitles"])]

    inputs = ["-ss", f"{trim:.3f}", "-i", str(picture)]
    fc = frame_filter(cw, ch, ai).replace(
        "[b0];", f",tpad=stop_mode=clone:stop_duration={pad + 0.1:.3f}[b0];")
    last = "b0"
    if cfg.get("speaker"):
        lt = lower_thirds.render_one(cfg["speaker"], out_dir / "lower_third.mov")
        lt_y = lower_thirds.BOTTOM_Y - lower_thirds.PLATE_H
        inputs += ["-i", str(lt)]
        fc += (
            f"[1:v]setpts=PTS-STARTPTS+{cfg['lower_third_start'] - trim}/TB[lt];"
            f"[b0][lt]overlay=x={lower_thirds.POS_X}:y={lt_y}:eof_action=pass[b1];"
        )
        last = "b1"
    first_sub = inputs.count("-i")
    for p in subs:
        inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.3f}", "-i", str(p)]

    for i, (start, end, *_) in enumerate(cfg["subtitles"]):
        start, end = max(start - trim, 0.0), end - trim
        fc += (
            f"[{first_sub + i}:v]format=rgba,fade=t=in:st={start}:d=0.15:alpha=1,"
            f"fade=t=out:st={end - 0.15}:d=0.15:alpha=1[s{i}];"
            f"[{last}][s{i}]overlay=enable='between(t,{start},{end})'[t{i}];"
        )
        last = f"t{i}"
    fc += f"[{last}]format=yuv420p[v]"
    video = out_dir / "video.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", fc,
        "-map", "[v]", "-t", f"{dur:.3f}", "-an",
        "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p", str(video),
    ], check=True)

    # voice: (optionally separated from noise) rumble cut, light denoise, less mud,
    # more presence, gentle compression
    chain = ("highpass=f=90,afftdn=nr=10:nf=-45,"
             "equalizer=f=250:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1:g=3,"
             "acompressor=threshold=-24dB:ratio=3:attack=10:release=200:makeup=2,"
             f"loudnorm=I={voice_lufs:.1f}:TP=-2:LRA=7,aresample=44100")
    if "voice_stem" in cfg:
        src = ["-ss", f"{trim:.3f}", "-i", str(cfg["voice_stem"]),
               "-ss", f"{trim:.3f}", "-i", str(cfg["noise_stem"])]
        af = ["-filter_complex",
              f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo[v];"
              f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,"
              f"volume={cfg['noise_db']}dB[n];"
              f"[v][n]amix=inputs=2:normalize=0,{chain},apad"]
    else:
        src = ["-ss", f"{trim:.3f}", "-i", str(cfg["clip"])]
        af = ["-vn", "-af", f"aformat=sample_rates=44100:channel_layouts=stereo,{chain},apad"]
    voice = out_dir / "voice.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", *src, *af, "-t", f"{dur:.3f}",
                    "-c:a", "pcm_s16le", str(voice)], check=True)
    return video, voice, dur
