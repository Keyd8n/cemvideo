"""Build the full soundtrack with numpy so every layer lands sample-exact.

The source audio is split by Demucs into voices and background music. Voices
(source slices and inserted clips) are placed where their pictures are; the
music is one continuous bed under everything, end-aligned with the video so
its finale lands on the closing statement and logo. Where the bed is longer than
the source music, a musically repeating span (period BAR_PERIOD, found by
cross-correlation) is looped in front, with in-phase crossfades.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
BAR_PERIOD = 18.2859    # music repeat period (found by cross-correlation)
MUSIC_FIRST = 3.0       # the stem is (near) silent before this


def load(path):
    x, sr = sf.read(str(path), always_2d=True)
    assert sr == SR, (path, sr)
    return x[:, :2] if x.shape[1] >= 2 else np.repeat(x, 2, axis=1)


def ramp(n, up=True):
    r = np.linspace(0, 1, n) if up else np.linspace(1, 0, n)
    return r[:, None]


def place(track, clip, at_sec, gain=None):
    i = int(round(at_sec * SR))
    clip = clip[: max(0, len(track) - i)]
    if gain is not None:
        clip = clip * gain[: len(clip)]
    track[i:i + len(clip)] += clip


def lufs(path):
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af", "loudnorm=print_format=json",
         "-f", "null", "-"], capture_output=True, text=True).stderr
    return json.loads(out[out.rindex("{"):])


def best_period(mono, s0):
    """Exact repeat length near BAR_PERIOD for the span starting at s0 (sec)."""
    a = mono[int(s0 * SR): int((s0 + 3) * SR)]
    best = (-2.0, 0)
    for d in range(-int(0.05 * SR), int(0.05 * SR)):
        i = int((s0 + BAR_PERIOD) * SR) + d
        b = mono[i:i + len(a)]
        c = float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))
        best = max(best, (c, d))
    return best[0], int(BAR_PERIOD * SR) + best[1]


def music_bed(mus, length):
    """Continuous music of `length` samples ending with the end of the stem."""
    mono = mus.mean(1)
    if length <= len(mus) - int(MUSIC_FIRST * SR):
        return mus[-length:]
    # pick the loop start with the most seamless repeat
    corr, s0 = max((best_period(mono, s)[0], s) for s in np.arange(MUSIC_FIRST, 8.0, 0.25))
    _, per = best_period(mono, s0)
    i0, xf = int(s0 * SR), int(0.25 * SR)
    loop, tail = mus[i0:i0 + per], mus[i0:]
    n = int(np.ceil((length - len(tail)) / per))
    print(f"music: looping {per / SR:.3f}s from {s0:.2f}s x{n}, seam correlation {corr:.3f}")
    bed = tail.copy()
    for _ in range(n):  # prepend one loop at a time, crossfading over the seam
        head = loop.copy()
        bed[:xf] = head[-xf:] * ramp(xf, False) + bed[:xf] * ramp(xf)
        bed = np.concatenate([head[:-xf], bed])
    return bed[-length:]


def mix(out_wav, *, vocals, music, voices, src_slices, music_from, t_outro, total):
    """voices: [(wav, start)] of inserted clips; src_slices: [(a, b, start)] of
    the source video; music_from: where the bed starts; t_outro: outro start."""
    track = np.zeros((int(total * SR) + SR, 2))
    voc, mus = load(vocals), load(music)
    fade = int(0.25 * SR)

    # 1. inserted speakers' voices, gain-matched to the source speakers
    target = float(lufs(vocals)["input_i"])
    for path, at in voices:
        vo = load(path)
        match = 10 ** ((target - float(lufs(path)["input_i"])) / 20)
        g = np.full((len(vo), 1), match); g[-int(0.3 * SR):] *= ramp(int(0.3 * SR), False)
        place(track, vo, at, g)

    # 2. source voices, slice by slice, with short fades at the cuts
    for a, b, at in src_slices:
        v = voc[int(a * SR): int(b * SR)]
        g = np.ones((len(v), 1))
        if a > 0:
            g[:fade] *= ramp(fade)
        g[-fade:] *= ramp(fade, False)
        place(track, v, at, g)

    # 3. one continuous music bed ending with the video, so the music's finale
    #    plays under the closing statement and logo
    bed = music_bed(mus, int((total - music_from) * SR))
    g = np.ones((len(bed), 1))
    g[: int(0.8 * SR)] *= ramp(int(0.8 * SR))          # fade in under the intro crossfade
    g[-int(1.5 * SR):] *= ramp(int(1.5 * SR), False)    # fade out with the picture
    place(track, bed, music_from, g)

    track = track[: int(total * SR)]
    raw = Path(out_wav).with_name("mix_raw.wav")
    sf.write(str(raw), track.astype(np.float32), SR, subtype="FLOAT")

    # mastering: clean low end, gentle glue compression, then one static gain to
    # -16 LUFS and a peak limiter (a dynamic normaliser would duck the opening)
    pre = "highpass=f=60,acompressor=threshold=-20dB:ratio=2:attack=15:release=250:makeup=1"
    pre_wav = Path(out_wav).with_name("mix_pre.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af", pre,
                    "-c:a", "pcm_f32le", str(pre_wav)], check=True)
    gain = -16.0 - float(lufs(pre_wav)["input_i"])
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(pre_wav), "-af",
        f"volume={gain:.2f}dB,alimiter=limit=0.84:attack=2:release=50:level=false,aresample={SR}",
        "-c:a", "pcm_s16le", str(out_wav)], check=True)
    return out_wav
