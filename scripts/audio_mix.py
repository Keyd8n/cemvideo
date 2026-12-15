"""Build the full soundtrack with numpy so every layer lands sample-exact.

The source's background music (Demucs 'no_vocals' stem) is a loop with a
period of LOOP_PERIOD seconds, so we can run it *backwards in time* under the
inserted clip: music at output time u = stem[(u - source_start) + LOOP_PERIOD].
Near the start of the source it is crossfaded, in phase, into the original
audio, so the music plays continuously with no audible seam.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
LOOP_PERIOD = 18.2859   # two 4-bar loops, found by cross-correlation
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


def mix(out_wav, *, source_audio, vocals, music, voice, t_voice, t_src, t_outro, total):
    track = np.zeros((int(total * SR) + SR, 2))
    src, voc, mus, vo = load(source_audio), load(vocals), load(music), load(voice)
    j0, jn = int(JOIN_AT * SR), int(JOIN_LEN * SR)

    # 1. inserted speaker's voice, gain-matched to the source speakers
    match = 10 ** ((float(lufs(vocals)["input_i"]) - float(lufs(voice)["input_i"])) / 20)
    g = np.full((len(vo), 1), match); g[-int(0.3 * SR):] *= ramp(int(0.3 * SR), False)
    place(track, vo, t_voice, g)

    # 2. looped music from the start of the insert up to the hand-over point
    m_start = (t_voice - t_src) + LOOP_PERIOD
    m = mus[int(m_start * SR): int((LOOP_PERIOD + JOIN_AT + JOIN_LEN) * SR)]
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
