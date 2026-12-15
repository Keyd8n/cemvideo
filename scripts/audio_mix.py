"""Build the full soundtrack with numpy so every layer lands sample-exact.

Under the source speakers the ORIGINAL audio is used untouched. Demucs'
separated music (which has artifacts where voices were removed) is only used
under the inserted clips, where their own voice masks it:

* before the first source slice the music is run backwards in time by a
  multiple of its repeat period and handed over, in phase, to the original;
* an insert placed at a source cut T repeats the music that led up to T, so
  it ends exactly where the original resumes. Those inserts are retimed (see
  make_intro.fit_inserts_to_bars) so that repeat is a whole number of bars;
* the closing statement uses only ORIGINAL audio: the voice-free group-photo
  section, one bar of it looped, then its own natural ending at the very end.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
BAR_PERIOD = 18.2859    # music repeat period, 8 bars (found by cross-correlation)
BAR = BAR_PERIOD / 8
JOIN_AT, JOIN_LEN = 3.0, 0.4  # hand-over into the original, seconds into the source
XF = 0.5                      # audio crossfade at every cut (= video crossfade)
MUSIC_FIRST = 3.0       # the stem is (near) silent before this
LOOP = (85.09, 85.09 + BAR)  # best one-bar loop in the clean finale (seam correlation)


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


def lead_offset(mus, lead):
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
    print(f"music lead: {lead:.2f}s, offset {k} x {BAR_PERIOD}s, join correlation {best[0]:.3f}")
    return k * BAR_PERIOD + best[1] / SR


def env(n, fade_in=0, fade_out=0):
    g = np.ones((n, 1))
    if fade_in:
        g[:fade_in] *= ramp(fade_in)
    if fade_out:
        g[-fade_out:] *= ramp(fade_out, False)
    return g


def mix(out_wav, *, source_audio, vocals, music, voices, src_slices, total):
    """voices: [(wav, start)] of inserted clips; src_slices: [(a, b, start)] of
    the source video in edit order (contiguous: each slice starts where the
    previous one ended)."""
    track = np.zeros((int(total * SR) + SR, 2))
    src, voc, mus = load(source_audio), load(vocals), load(music)
    xf = int(XF * SR)

    # 1. inserted speakers' voices, gain-matched to the source speakers
    target = float(lufs(vocals)["input_i"])
    for path, at in voices:
        vo = load(path)
        match = 10 ** ((target - float(lufs(path)["input_i"])) / 20)
        place(track, vo * match, at, env(len(vo), 0, int(0.3 * SR)))

    # 2. lead-in: music under the inserts before the first source slice
    a0, b0, t0 = src_slices[0]
    t_first = min(at for _, at in voices) if voices else t0
    if t_first < t0:
        j0, jn = int(JOIN_AT * SR), int(JOIN_LEN * SR)
        off = lead_offset(mus, t0 - t_first)
        m = mus[int((t_first - t0 + off) * SR): int((off + JOIN_AT + JOIN_LEN) * SR)]
        place(track, m, t_first, env(len(m), int(0.8 * SR), jn))
        v = voc[: j0 + jn]                      # the source's own music starts late
        place(track, v, t0, env(len(v), 0, jn))
        first_from = JOIN_AT
    else:
        first_from = a0

    # 3. original audio of every source slice, crossfaded at the cuts
    tail = len(src_slices) > 1
    body = src_slices[:-1] if tail else src_slices      # last slice: see 5.
    for k, (a, b, at) in enumerate(body):
        start = first_from if k == 0 else a
        s = src[int(start * SR): int(b * SR)]
        last = k == len(body) - 1 and not tail
        fin = int(JOIN_LEN * SR) if (k == 0 and first_from > a) else (xf if k else 0)
        place(track, s, at + (start - a), env(len(s), fin, 0 if last else xf))

    # 4. music under inserts that sit between two slices: repeat what led up to
    #    the cut T, so it lands back on T exactly where the original resumes
    for (a, b, at), (a2, _, at2) in zip(src_slices, src_slices[1:]):
        T, e = b, at + (b - a)                   # cut point, its output time
        gap = at2 - e                            # music time to fill (whole bars)
        print(f"insert at {T:.2f}s: gap {gap:.3f}s = {gap / BAR:.2f} bars")
        m = mus[int((T - gap - XF) * SR): int((T + XF) * SR)]
        place(track, m, e - XF, env(len(m), xf, xf))

    # 5. closing music: the original, voice-free group-photo audio, from the
    #    last cut on; one bar of it is looped, then it plays out to its own
    #    natural ending exactly at the end of the video
    if tail:
        T, end_src, at = src_slices[-1]
        la, lb = LOOP
        n = int(round(((total - at) - (end_src - T)) / BAR))
        sl = lambda a, b: src[int(round(a * SR)): int(round(b * SR))]
        parts = [sl(T, lb)] + [sl(la, lb)] * (n - 1) + [sl(la, end_src)]
        sx = int(0.06 * SR)                      # tiny crossfade at each loop seam
        bed = parts[0]
        for p in parts[1:]:
            p = p.copy()
            tail_in = src[int(round(lb * SR)):][:sx]     # what would have followed lb
            p[:sx] = p[:sx] * ramp(sx) + tail_in * ramp(sx, False)
            bed = np.concatenate([bed, p])
        print(f"closing music: original, 1 bar looped {n - 1}x, ends "
              f"{at + len(bed) / SR - total:+.3f}s vs video end")
        place(track, bed, at, env(len(bed), xf, 0))

    track = track[: int(total * SR)]
    track *= env(len(track), 0, int(0.4 * SR))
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
