"""The film: ten sensors near the wall against ninety sensors further away. It uses results/heat.npz.

python near_and_far.py               writes near_and_far.mp4 and near_and_far.gif (needs ffmpeg)
python near_and_far.py frame 30      writes one frame only, with 30 sensors, to frame.png
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
INK, SOFT, BLUE, PALE, RED, GOLD = "#1b2733", "#6b7683", "#1f5aa6", "#c9dbef", "#8c2341", "#e0a800"
HEAT = LinearSegmentedColormap.from_list("heat", ["#dfe9f5", "#fdf3dc", "#f4ca3e", "#d9822b", "#b5482a"])
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9aa3ae", "text.color": INK})
FPS, HOLD_LAST = 24, 5.0
PRIOR_SD, WIDTH = 0.5, 0.15

# --- the wall and its band with the first k sensors of a list: the same formula as in heat.py
d = np.load(HERE.parents[1] / "results" / "heat.npz")
x, y, u, sigma, G, line = d["x"], d["y"], d["u"], float(d["sigma"]), d["G"], d["line"]
B = np.exp(-0.5 * ((line[:, None] - np.linspace(0, 1, 15)) / WIDTH) ** 2)
middle = (line > 0.1) & (line < 0.9)
columns = np.argsort(x).reshape(10, 10)                              # the nearest ten first; inside ten, spread over the wall
order = np.concatenate([c[np.argsort(y[c])][[0, 9, 4, 7, 2, 5, 1, 8, 3, 6]] for c in columns])
near, far = order[:10], order[10:]


def wall(sensors):
    """Mean and standard deviation of the wall temperature from these sensors."""
    g = G[sensors]
    cov = np.linalg.inv(g.T @ g / sigma**2 + np.eye(15) / PRIOR_SD**2)
    return B @ cov @ g.T @ u[sensors] / sigma**2, np.sqrt(np.einsum("ij,jk,ik->i", B, cov, B))


near_fits = [wall(near[:k]) for k in range(11)]
far_fits = [wall(far[:k]) for k in range(91)]

# --- the picture: 1280 x 720, two rows: the plate with its sensors, and the wall that they give
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
sky = fig.add_axes([0, 0, 1, 1])
sky.set(xlim=(0, 1280), ylim=(0, 720))
sky.axis("off")
sky.text(60, 672, "Which sensors tell us the temperature of the wall?", fontsize=25, weight="bold", va="center")
message = sky.text(640, 22, "", fontsize=17, weight="bold", color=BLUE, ha="center", va="center")


class Row:
    """One plate, its sensors, and the wall temperature with its 90 % band."""

    def __init__(self, bottom, name, colour, sensors, fits):
        self.sensors, self.fits, self.area = sensors, fits, None
        sky.text(60, bottom + 262, name, fontsize=17, weight="bold", color=colour, va="center")
        self.number = sky.text(1216, bottom + 262, "", fontsize=17, weight="bold", color=colour, ha="right", va="center")
        plate = fig.add_axes([70 / 1280, bottom / 720, 240 / 1280, 240 / 720])
        plate.imshow(d["plate"].T, origin="lower", extent=(0, 1, 0, 1), cmap=HEAT, vmin=0, vmax=0.62, interpolation="bilinear")
        plate.plot([0, 0], [0, 1], color=RED, lw=9, solid_capstyle="butt", clip_on=False)
        plate.set(xlim=(0, 1), ylim=(0, 1))
        plate.axis("off")
        plate.plot(x, y, "o", ms=3.4, color="#8d96a1", alpha=0.6)
        self.dots, = plate.plot([], [], "o", ms=8, color=INK, mec="white", mew=1)
        self.chart = fig.add_axes([420 / 1280, (bottom + 30) / 720, 790 / 1280, 205 / 720])
        self.chart.set(xlim=(0, 1), ylim=(-0.75, 1.35), xticks=[], yticks=[0, 1])
        self.chart.tick_params(length=0, labelsize=13, colors=SOFT)
        self.chart.spines["bottom"].set_visible(False)
        self.mean, = self.chart.plot([], [], color=BLUE, lw=3)
        self.truth, = self.chart.plot([], [], "o", ms=8, color=RED, mec="white", mew=1, zorder=5)

    def show(self, k):
        k = min(k, len(self.sensors))
        mean, sd = self.fits[k]
        if self.area is not None:
            self.area.remove()
        self.area = self.chart.fill_between(line, mean - 1.645 * sd, mean + 1.645 * sd, color=PALE, lw=0)
        self.mean.set_data(line, mean)
        self.dots.set_data(x[self.sensors[:k]], y[self.sensors[:k]])
        self.number.set_text(f"{k} sensor{'s' if k != 1 else ''}:  wall known to ± {1.645 * sd[middle].mean():.2f}")


rows = [Row(358, "the 10 nearest", BLUE, near, near_fits), Row(62, "the other 90", SOFT, far, far_fits)]
rows[1].chart.set_xticks([0, 1], ["bottom of the wall", "top of the wall"])
for label, side in zip(rows[1].chart.get_xticklabels(), ("left", "right")):
    label.set_ha(side)
sky.text(64, 46, "the unknown wall", fontsize=13, color=RED, va="center")
sky.fill_between([690, 722], 70, 84, color=PALE)
sky.text(730, 77, "90 % band", fontsize=13, color=SOFT, va="center")
sky.plot([850], [77], "o", ms=8, color=RED)
sky.text(864, 77, "true values", fontsize=13, color=SOFT, va="center")


def draw(k, last=False):
    """The picture after k sensors in each row."""
    for row in rows:
        row.show(k)
        row.truth.set_data(*((d["y_true"], d["f_true"]) if last else ([], [])))
    message.set_text("Ten sensors close to the wall say more than ninety further away." if last else "")


if __name__ == "__main__":
    if sys.argv[1:2] == ["frame"]:
        draw(int(sys.argv[2]), last=int(sys.argv[2]) >= 90)
        fig.savefig("frame.png")
        sys.exit()
    counts = [0] * FPS + [k for k in range(1, 11) for _ in range(11)] + [k for k in range(11, 91) for _ in range(3)] + [90]
    with tempfile.TemporaryDirectory() as folder:

        for f, k in enumerate(counts):
            draw(k, last=f == len(counts) - 1)
            fig.savefig(f"{folder}/{f:04d}.png")
        hold = f"tpad=stop_mode=clone:stop_duration={HOLD_LAST}"
        source = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%04d.png"]
        out = HERE.parent / "near_and_far"
        subprocess.run([*source, "-vf", hold, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        "-map_metadata", "-1", f"{out}.mp4"], check=True)
        small = f"{hold},fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=none"
        subprocess.run([*source, "-vf", small, "-loop", "0", f"{out}.gif"], check=True)
    print("near_and_far.mp4 and near_and_far.gif")
