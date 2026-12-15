"""AI upscaling with Real-ESRGAN (realesr-general-x4v3, SRVGGNetCompact).

The network is small enough to run on CPU. Frames are decoded with ffmpeg,
upscaled x4, scaled down to the wanted size (lanczos) and encoded again.

Usage as a module: upscale_video(src, dst, out_w, out_h, denoise=0.5)
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/realesr-general-x4v3.pth"
WDN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth"


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList([nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_feat)])
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def load_model(denoise=0.5):
    """denoise: 0 = keep grain/detail (wdn model), 1 = full denoise (base model)."""
    def weights(path):
        sd = torch.load(path, map_location="cpu")
        return sd.get("params", sd.get("params_ema", sd))
    sd = weights(MODEL)
    if denoise < 1:
        wdn = MODEL.with_name("realesr-general-wdn-x4v3.pth")
        if not wdn.exists():
            subprocess.run(["curl", "-sSfL", "-o", str(wdn), WDN_URL], check=True)
        sd2 = weights(wdn)
        sd = {k: denoise * sd[k] + (1 - denoise) * sd2[k] for k in sd}
    net = SRVGGNetCompact()
    net.load_state_dict(sd, strict=True)
    return net.eval()


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate:stream_side_data=rotation:format=duration",
         "-of", "default=nw=1", str(path)], capture_output=True, text=True, check=True).stdout
    kv = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
    w, h = int(kv["width"]), int(kv["height"])
    if abs(int(float(kv.get("rotation", 0)))) in (90, 270):
        w, h = h, w
    num, den = kv["r_frame_rate"].split("/")
    return w, h, float(num) / float(den), float(kv["duration"])


@torch.inference_mode()
def upscale_video(src, dst, out_w, out_h, denoise=0.5, batch=1):
    """Upscale src (video only) to out_w x out_h; keeps the frame rate."""
    torch.set_num_threads(max(1, torch.get_num_threads()))
    net = load_model(denoise)
    w, h, fps, dur = probe(src)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w * 4}x{h * 4}", "-r", f"{fps}", "-i", "-",
        "-vf", f"scale={out_w}:{out_h}:flags=lanczos", "-c:v", "libx264", "-preset", "slow",
        "-crf", "12", "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
    size, n, t0 = w * h * 3, 0, time.time()
    total = int(dur * fps)
    while True:
        buf = dec.stdout.read(size)
        if len(buf) < size:
            break
        x = torch.from_numpy(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy())
        x = x.permute(2, 0, 1)[None].float() / 255
        y = net(x).clamp_(0, 1)[0].permute(1, 2, 0).mul_(255).round_().byte().numpy()
        enc.stdin.write(y.tobytes())
        n += 1
        if n % 30 == 0:
            el = time.time() - t0
            print(f"  {Path(src).name}: {n}/{total} frames, {el / n:.2f}s/frame", flush=True)
    enc.stdin.close()
    if enc.wait() or dec.wait():
        raise SystemExit(f"upscale failed for {src}")
    return dst


if __name__ == "__main__":
    upscale_video(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
