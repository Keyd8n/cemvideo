"""Prepare an extra speaker clip to be inserted between the intro and the
first speaker of the source video.

* scales/crops to the main video size (lanczos + light sharpening)
* burns in subtitles in the same look as the source video
* adds the speaker lower-third
* cleans up the voice and lays the source's background music (separated
  with Demucs) underneath, so the music runs continuously into the source.
"""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import lower_thirds

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"

CLIP = ASSETS / "insert_turchak.mp4"
SPEAKER = ("Turchak Nataliya", "HR Project Manager, Industrial", "Podilskiy Cement JSC")
LOWER_THIRD_START = 1.0
# (start, end, line1, line2) — timed to the pauses in the speech
SUBTITLES = [
    (1.10, 5.60, "Now 8 plants take part in", "this certification"),
    (5.80, 8.45, "and we see great improvements", "at each location"),
]

W, H, FPS = 1314, 720, 30
SUB_FONT = ImageFont.truetype(str(FONTS / "Montserrat-Regular.ttf"), 25)
SUB_LAST_BASELINE = 682  # matches the burned-in subtitles of the source
SUB_LINE_H = 30


def subtitle_png(line1, line2, path):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    lines = [l for l in (line1, line2) if l]
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd, d = ImageDraw.Draw(shadow), ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        y = SUB_LAST_BASELINE - SUB_LINE_H * (len(lines) - 1 - i)
        x = W / 2 - d.textlength(line, font=SUB_FONT) / 2
        sd.text((x + 1, y + 2), line, font=SUB_FONT, fill=(0, 0, 0, 200), anchor="ls",
                stroke_width=2, stroke_fill=(0, 0, 0, 160))
        d.text((x, y), line, font=SUB_FONT, fill=(255, 255, 255, 255), anchor="ls")
    shadow = shadow.filter(ImageFilter.GaussianBlur(1.5))
    shadow.alpha_composite(img)
    shadow.save(path)
    return path


def duration(path):
    return float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout)


def build(out_dir, voice_lufs):
    """Render the prepared clip (video only) and its cleaned-up voice track.

    voice_lufs: loudness to match the voices of the source video
    Returns (video_path, voice_wav_path, duration).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = duration(CLIP)
    lt = lower_thirds.render_one(SPEAKER, out_dir / "lower_third_insert.mov")
    lt_y = lower_thirds.BOTTOM_Y - lower_thirds.PLATE_H
    subs = [subtitle_png(a, b, out_dir / f"sub_{i}.png") for i, (_, _, a, b) in enumerate(SUBTITLES)]

    inputs = ["-i", str(CLIP), "-i", str(lt)]
    for p in subs:
        inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.3f}", "-i", str(p)]

    # fill the 1314x720 frame (crops the 1.5% aspect difference), sharpen a little
    fc = (
        f"[0:v]fps={FPS},scale={W}:-2:flags=lanczos,crop={W}:{H},"
        f"unsharp=5:5:0.6:5:5:0.0,setsar=1[b0];"
        f"[1:v]setpts=PTS-STARTPTS+{LOWER_THIRD_START}/TB[lt];"
        f"[b0][lt]overlay=x={lower_thirds.POS_X}:y={lt_y}:eof_action=pass[b1];"
    )
    last = "b1"
    for i, (start, end, *_) in enumerate(SUBTITLES):
        fc += (
            f"[{2 + i}:v]format=rgba,fade=t=in:st={start}:d=0.15:alpha=1,"
            f"fade=t=out:st={end - 0.15}:d=0.15:alpha=1[s{i}];"
            f"[{last}][s{i}]overlay=enable='between(t,{start},{end})'[b{i + 2}];"
        )
        last = f"b{i + 2}"
    fc += f"[{last}]format=yuv420p[v]"
    video = out_dir / "insert_video.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", fc,
        "-map", "[v]", "-t", f"{dur:.3f}", "-an",
        "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p", str(video),
    ], check=True)

    # voice: rumble cut, light denoise, less mud, more presence, gentle compression
    voice = out_dir / "insert_voice.wav"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(CLIP), "-vn", "-af",
        "aformat=sample_rates=44100:channel_layouts=stereo,"
        "highpass=f=90,afftdn=nr=10:nf=-45,"
        "equalizer=f=250:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1:g=3,"
        "acompressor=threshold=-24dB:ratio=3:attack=10:release=200:makeup=2,"
        f"loudnorm=I={voice_lufs:.1f}:TP=-2:LRA=7,aresample=44100",
        "-t", f"{dur:.3f}", "-c:a", "pcm_s16le", str(voice),
    ], check=True)
    return video, voice, dur
