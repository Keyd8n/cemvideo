"""Build the full soundtrack with numpy so every layer lands sample-exact.

The source's background music (Demucs 'no_vocals' stem) repeats every
BAR_PERIOD seconds, so we can run it *backwards in time* under the inserted
clips: music at output time u = stem[(u - source_start) + k * BAR_PERIOD], with
the smallest k that keeps us out of the silent start of the stem. k*BAR_PERIOD
is refined by cross-correlation so the hand-over into the original audio, a
few seconds into the source, is in phase and has no audible seam.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
BAR_PERIOD = 18.2859    # music repeat period (found by cross-correlation)
MUSIC_FIRST = 3.0       # the stem is (near) silent before this
JOIN_AT, JOIN_LEN = 3.0, 0.4  # seconds into the source where we hand over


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


def loop_offset(mus, lead):
    """k * BAR_PERIOD, refined to the sample, for a music lead of `lead` s."""
    k = 1
    while k * BAR_PERIOD - lead < MUSIC_FIRST:
        k += 1
    mono = mus.mean(1)
    a = mono[int(JOIN_AT * SR): int((JOIN_AT + 3) * SR)]
    best = (-2.0, 0)
    for d in range(-int(0.05 * SR), int(0.05 * SR)):
        i = int((JOIN_AT + k * BAR_PERIOD) * SR) + d
        b = mono[i:i + len(a)]
        c = float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))
        best = max(best, (c, d))
    print(f"music: lead {lead:.2f}s, offset {k} x {BAR_PERIOD}s, join correlation {best[0]:.3f}")
    return k * BAR_PERIOD + best[1] / SR


def mix(out_wav, *, source_audio, vocals, music, voices, t_src, t_outro, total):
    """voices: [(voice_wav, start_sec), ...] of the inserted clips, in order."""
    track = np.zeros((int(total * SR) + SR, 2))
    src, voc, mus = load(source_audio), load(vocals), load(music)
    j0, jn = int(JOIN_AT * SR), int(JOIN_LEN * SR)

    # 1. inserted speakers' voices, gain-matched to the source speakers
    target = float(lufs(vocals)["input_i"])
    for path, at in voices:
        vo = load(path)
        match = 10 ** ((target - float(lufs(path)["input_i"])) / 20)
        g = np.full((len(vo), 1), match); g[-int(0.3 * SR):] *= ramp(int(0.3 * SR), False)
        place(track, vo, at, g)

    # 2. continuous music from the first insert up to the hand-over point
    t_voice = voices[0][1]
    offset = loop_offset(mus, t_src - t_voice)
    m_start = (t_voice - t_src) + offset
    m = mus[int(m_start * SR): int((offset + JOIN_AT + JOIN_LEN) * SR)]
    g = np.ones((len(m), 1))
    g[: int(0.8 * SR)] *= ramp(int(0.8 * SR))          # fade in under the intro crossfade
    g[-jn:] *= ramp(jn, False)
    place(track, m, t_voice, g)

    # 3. source vocals before the hand-over (its own music only starts later)
    v = voc[: j0 + jn]
    g = np.ones((len(v), 1)); g[-jn:] *= ramp(jn, False)
    place(track, v, t_src, g)

    # 4. original source audio from the hand-over on, faded out into the outro
    s = src[j0:]
    g = np.ones((len(s), 1)); g[:jn] *= ramp(jn)
    fo_start = int((t_outro - (t_src + JOIN_AT)) * SR)
    fo = min(SR, len(s) - fo_start)
    if 0 < fo_start < len(s):
        g[fo_start:fo_start + fo] *= ramp(fo, False)
        g[fo_start + fo:] = 0
    place(track, s, t_src + JOIN_AT, g)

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
