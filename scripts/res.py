"""Output resolution. Layout is designed for 1314x720; CEM_SCALE=1.5 renders
everything natively at 1972x1080 (cropped to 1920x1080 for YouTube)."""
import os

SC = float(os.environ.get("CEM_SCALE", "1"))
W, H = int(round(1314 * SC / 2)) * 2, int(round(720 * SC / 2)) * 2
SUFFIX = "" if SC == 1 else f"_{H}p"


def s(v):
    """Scale a layout value designed for 720p."""
    return int(round(v * SC))
