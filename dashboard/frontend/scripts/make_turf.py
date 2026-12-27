"""Generate src/assets/turf.webp, the grass under every pitch (needs numpy, scipy, ffmpeg).

The image covers the 120 x 80 pitch plus a 4-unit apron, so mowing bands and worn
patches line up with the markings drawn on top in Pitch.jsx.
Run: ../../../venv/bin/python scripts/make_turf.py
"""
import pathlib
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter

S = 14                                   # pixels per pitch unit
W, H = 128 * S, 88 * S
rng = np.random.default_rng(7)
x = np.arange(W) / S - 4
y = (np.arange(H) / S - 4)[:, None]
X, Y = np.broadcast_to(x, (H, W)), np.broadcast_to(y, (H, W))


def noise(sy, sx):
    n = gaussian_filter(rng.standard_normal((H, W)), (sy, sx), mode="wrap")
    return n / n.std()


def bands(v, size):                      # -1..1 stripes with slightly soft edges
    return np.tanh(np.sin(np.pi * v / size) * 9)


def blob(cx, cy, rx, ry):
    return np.exp(-(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2))


ragged = noise(5, 2) * 0.10 + noise(16, 9) * 0.12        # mower never cuts a perfect edge
long_cut = bands(X + ragged, 10)
cross_cut = bands(Y + 0 * X + ragged, 80 / 6)

blades = 0.6 * noise(2.6, 0.55) + 0.4 * noise(0.6, 0.6)
tufts = noise(6, 4)
patches = 0.6 * noise(30, 34) + 0.4 * noise(85, 95)

light = 0.5 + 0.165 * long_cut + 0.05 * cross_cut + 0.085 * blades + 0.022 * tufts + 0.03 * patches
dark, bright = np.array([34, 104, 42.0]), np.array([98, 190, 78.0])
rgb = dark + (bright - dark) * np.clip(light, 0, 1.2)[..., None]

# Wear where boots actually go: goal mouths, penalty spots, centre circle.
wear = (0.62 * (blob(1.5, 40, 3.6, 5.5) + blob(118.5, 40, 3.6, 5.5))
        + 0.28 * (blob(12, 40, 2.4, 2.4) + blob(108, 40, 2.4, 2.4)) + 0.22 * blob(60, 40, 3.5, 3.5))
wear = np.clip(wear * (0.75 + 0.3 * noise(9, 7) + 0.12 * blades), 0, 0.6)[..., None]
rgb = rgb * (1 - wear) + (np.array([150, 146, 84.0]) + 7 * blades[..., None]) * wear

# Four floodlights and falloff towards the stands; the apron sits a shade lower.
pool = sum(blob(cx, cy, 44, 36) for cx in (18, 102) for cy in (8, 72))
shade = 0.80 + 0.26 * np.clip(pool, 0, 1.1)
out = np.maximum(np.maximum(-X, X - 120), np.maximum(-Y, Y - 80))
shade = shade * (1 - 0.30 * 1 / (1 + np.exp(-(out - 0.9) * 5)))
rgb = np.clip(rgb * shade[..., None], 0, 255).astype(np.uint8)

dst = pathlib.Path(__file__).resolve().parent.parent / "src/assets/turf.webp"
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-i", "-",
                "-c:v", "libwebp", "-quality", "86", str(dst)], input=rgb.tobytes(), check=True)
print(dst, dst.stat().st_size // 1024, "KB")
