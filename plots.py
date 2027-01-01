"""The figures of the README, the report and the notebook, from results/heat.npz (heat.py) and results/nuts.npz (check_nuts.py).

    python plots.py      writes figures/*.png, and figures/pdf/*.pdf for the report
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

COLUMN, PAGE = 3.45, 7.1                                        # inches: the width of one column, and of the page
NAVY, BLUE, PALE, GOLD, RED, GREY = "#0B3156", "#3D6FA5", "#D5E2F1", "#E0A800", "#8C2341", "#6B7480"
HEAT = LinearSegmentedColormap.from_list("heat", ["#0B3156", "#3D6FA5", "#D5E2F1", "#F4CA3E", "#C4502E"])
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": "#333", "axes.edgecolor": "#9AA3AE", "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": "#555", "ytick.color": "#555", "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False, "legend.fontsize": 7.5,
    "lines.linewidth": 1.6, "pdf.fonttype": 42})
d = np.load("results/heat.npz")
Z90 = 1.645
line, f, sd, prior = d["line"], d["f_mean"], d["f_sd"], d["f_prior_sd"]
POSITION, TEMPERATURE = "position y on the wall", "wall temperature f(y)"
Path("figures/pdf").mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=250, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(f"figures/pdf/{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)


def sensors(ax):
    """The plate with the 100 sensors, coloured by what they measured."""
    points = ax.scatter(d["x"], d["y"], c=d["u"], cmap=HEAT, s=26, edgecolor="white", linewidth=0.4, zorder=3)
    ax.plot([0, 1, 1, 0], [0, 0, 1, 1], color=GREY, lw=1)
    ax.plot([0, 0], [0, 1], color=RED, lw=4, solid_capstyle="butt", clip_on=False)
    ax.text(-0.065, 0.5, "unknown wall", rotation=90, ha="center", va="center", color=RED, fontweight="bold")
    ax.set(xlim=(-0.12, 1.01), ylim=(-0.02, 1.02), aspect="equal", xticks=[], yticks=[])
    ax.spines[["left", "bottom"]].set_visible(False)
    return points


def wall(ax):
    """The inferred wall, its 90 % band, and the ten true values."""
    ax.fill_between(line, f - Z90 * sd, f + Z90 * sd, color=PALE, lw=0, label="90 % band")
    ax.plot(line, f, color=NAVY, label="posterior mean")
    ax.scatter(d["y_true"], d["f_true"], color=RED, s=18, zorder=4, edgecolor="white", linewidth=0.5, label="true values (not used)")
    ax.set(xlabel=POSITION, ylabel=TEMPERATURE, xlim=(0, 1))
    ax.legend(loc="lower left")


# --- the README: what is measured, and what is inferred
fig, (left_ax, right_ax) = plt.subplots(1, 2, figsize=(PAGE, 2.5), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.42})
bar = fig.colorbar(sensors(left_ax), cax=left_ax.inset_axes([1.03, 0.1, 0.035, 0.8]), ticks=[0, 0.1, 0.2, 0.3])
bar.outline.set_visible(False)
left_ax.set_title("Measured: 100 temperatures in the plate")
wall(right_ax)
right_ax.set_title("Inferred: the temperature of the wall")
save(fig, "overview")

# --- 1. the data: where the sensors are and what they show
fig, ax = plt.subplots(figsize=(COLUMN, 2.7))
fig.colorbar(sensors(ax), ax=ax, shrink=0.8, pad=0.03, label="measured temperature").outline.set_visible(False)
save(fig, "1_data")

# --- 2. the answer: the wall, its band, and the true values
fig, ax = plt.subplots(figsize=(COLUMN, 2.25))
wall(ax)
save(fig, "2_wall")

# --- 3. the plate that belongs to this wall
fig, ax = plt.subplots(figsize=(COLUMN, 2.8))
edge = np.linspace(0, 1, len(d["plate"]))
image = ax.contourf(edge, edge, d["plate"].T, levels=np.linspace(-0.04, 0.56, 25), cmap=HEAT)
ax.contour(edge, edge, d["plate"].T, levels=[0.05, 0.1, 0.2, 0.3, 0.4], colors="white", linewidths=0.6, alpha=0.8)
ax.set(aspect="equal", xlabel="x", ylabel="y")
ax.spines[["left", "bottom"]].set_visible(False)
fig.colorbar(image, ax=ax, shrink=0.8, ticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5], label="temperature (posterior mean)", pad=0.03).outline.set_visible(False)
save(fig, "3_plate")

# --- 4. prior and posterior
fig, ax = plt.subplots(figsize=(COLUMN, 2.1))
ax.fill_between(line, -Z90 * prior, Z90 * prior, color="#ECEEF2", lw=0)
ax.fill_between(line, f - Z90 * sd, f + Z90 * sd, color=BLUE, lw=0)
ax.text(0.5, 1.1, "prior: 90 % band before the measurements", ha="center", color=GREY)
ax.text(0.5, 0.58, "posterior: 90 % band after them", ha="center", color=NAVY)
ax.set(xlabel=POSITION, ylabel=TEMPERATURE, xlim=(0, 1))
save(fig, "4_prior_posterior")

# --- 5. identifiability: what is left of the prior, for each combination of the coefficients
left = d["left_over"]
fig, ax = plt.subplots(figsize=(COLUMN, 2.1))
ax.bar(np.arange(1, 16), left, color=[NAVY if v < 0.1 else GOLD if v < 0.9 else "#C9CED6" for v in left], width=0.72)
ax.text(2.9, 0.09, "determined", ha="center", color=NAVY, fontweight="bold")
ax.text(5.9, 0.72, "partly", ha="right", color="#8F6B00", fontweight="bold")
ax.text(11.5, 1.04, "undetermined", ha="center", color=GREY, fontweight="bold")
ax.set(xlabel="combination of the coefficients", ylabel="posterior / prior variance", ylim=(0, 1.16), xticks=[1, 5, 10, 15])
save(fig, "5_identifiability")

# --- 6. the wall patterns behind the bars
fig, axes = plt.subplots(1, 4, figsize=(PAGE, 1.7), sharey=True)
for ax, k in zip(axes, (0, 2, 5, 9)):
    p = d["patterns"][k] / np.abs(d["patterns"][k]).max()
    ax.axhline(0, color="#C9CED6", lw=0.7)
    ax.plot(line, p, color=NAVY if left[k] < 0.1 else "#A97F00" if left[k] < 0.9 else GREY)
    ax.set(xlabel="y", xticks=[0, 1], yticks=[], title=f"combination {k + 1}", ylim=(-1.6, 1.15))
    ax.spines["left"].set_visible(False)
    ax.text(0.5, -1.45, f"{100 * (1 - left[k]):.0f} % of the variance removed", ha="center", fontsize=7.5, color="#555")
save(fig, "6_patterns")

# --- 7. the recovery test
fig, ax = plt.subplots(figsize=(COLUMN, 1.9))
ax.axhline(90, color=RED, lw=1, ls="--")
ax.plot(line, 100 * d["coverage"], color=NAVY)
ax.text(0.02, 91.6, "expected: 90 %", color=RED)
ax.set(xlabel=POSITION, ylabel="true wall inside\nthe band (%)", xlim=(0, 1), ylim=(80, 100))
save(fig, "7_recovery")

# --- 8. sensors that were held back
fig, ax = plt.subplots(figsize=(COLUMN, 3.0))
low, half = d["predicted"], Z90 * d["predicted_sd"]
inside = np.abs(d["u"] - low) < half
ax.plot([-0.1, 0.5], [-0.1, 0.5], color=GREY, lw=0.8)
for some, colour, name in ((inside, NAVY, "inside"), (~inside, RED, "outside")):
    ax.errorbar(low[some], d["u"][some], xerr=half[some], fmt="o", ms=3, color=colour, elinewidth=0.5, label=f"{some.sum()} {name} their 90 % interval")
ax.set(xlabel="predicted from the other sensors", ylabel="measured")
ax.legend(loc="upper left")
save(fig, "8_held_back")

# --- 9. other prior widths: the curve stays, the band does not
fig, (top_ax, low_ax) = plt.subplots(2, 1, figsize=(COLUMN, 3.5), sharex=True, gridspec_kw={"hspace": 0.28})
for p, m, s, c in zip(d["other_priors"], d["other_means"], d["other_sds"], ("#8FB0D3", NAVY, GOLD, RED)):
    top_ax.plot(line, m, color=c)
    low_ax.plot(line, Z90 * s, color=c, label=f"{p:g}")
top_ax.set(ylabel=TEMPERATURE, xlim=(0, 1), title="Posterior mean")
low_ax.set(xlabel=POSITION, ylabel="half width", xlim=(0, 1), ylim=(0, 0.3), title="Half width of the 90 % band")
low_ax.legend(title=r"prior standard deviation $\sigma_\alpha$", title_fontsize=7.5, loc="upper center", ncol=4, columnspacing=1.2, handlelength=1.4)
save(fig, "9_other_priors")

# --- 10. where to put ten sensors
fig, ax = plt.subplots(figsize=(COLUMN, 1.75))
ax.plot(d["distance"], d["design_n"], color=NAVY, marker="o", ms=3)
ax.set(xlabel="distance of the ten sensors from the wall", ylabel="combinations determined", ylim=(0, 7), xlim=(0, 0.95))
save(fig, "10_design")

# --- 11. the sampler against the exact answer
draws = np.load("results/nuts.npz")["draws"].reshape(-1, 15)
B = np.exp(-0.5 * ((line[:, None] - np.linspace(0, 1, 15)) / 0.15) ** 2)
walls = draws @ B.T
fig, ax = plt.subplots(figsize=(COLUMN, 2.25))
ax.fill_between(line, f - Z90 * sd, f + Z90 * sd, color=PALE, lw=0, label="exact 90 % band")
ax.plot(line, f, color=NAVY, lw=2.2, label="exact mean")
ax.plot(line, walls.mean(0), color=GOLD, lw=1.1, ls=(0, (4, 3)), label="NUTS")
for q in (5, 95):
    ax.plot(line, np.percentile(walls, q, axis=0), color=GOLD, lw=1, ls=(0, (4, 3)))
ax.set(xlabel=POSITION, ylabel=TEMPERATURE, xlim=(0, 1))
ax.legend(loc="lower left")
save(fig, "11_nuts")

# --- 12. why the readings are G times the coefficients: the plate is a sum of simple plates
fig, axes = plt.subplots(1, 4, figsize=(PAGE, 1.75), gridspec_kw={"wspace": 0.35})
plates = [*d["single"], d["single"].sum(0)]
levels = np.linspace(-0.02, plates[-1].max() + 0.02, 27)
for ax, plate, name, sign in zip(axes, plates, ("basis function 3", "basis function 9", "basis function 14", "sum of the three"), ("+", "+", "=", "")):
    ax.contourf(edge, edge, plate.T, levels=levels, cmap=HEAT)
    ax.set(aspect="equal", xticks=[], yticks=[], title=name)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.text(1.17, 0.5, sign, transform=ax.transAxes, fontsize=14, color=NAVY, ha="center", va="center")
save(fig, "12_superposition")

# --- 13. why fine detail is lost: a wall pattern sin(n pi y) fades with the distance from the wall
depth = np.linspace(0, 0.995, 300)
fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
for n, c, at in ((1, NAVY, 0.62), (3, BLUE, 0.70), (6, "#A97F00", 0.365), (12, RED, 0.19)):
    amplitude = np.sinh(n * np.pi * (1 - depth)) / np.sinh(n * np.pi)
    ax.plot(depth, amplitude, color=c)
    ax.text(at, 0.2 if n == 1 else 0.0014, f"n = {n}", color=c, fontweight="bold")
ax.axvline(d["x"].min(), color=GREY, lw=0.8, ls=":")
ax.text(d["x"].min() - 0.01, 0.0014, "first sensors", color=GREY, fontsize=7, rotation=90, ha="right")
ax.set(xlabel="distance x from the wall", ylabel="amplitude left", xlim=(0, 1), ylim=(1e-3, 1.1), yscale="log")
ax.set_yticks([1, 0.1, 0.01, 0.001], ["100 %", "10 %", "1 %", "0.1 %"])
ax.minorticks_off()
save(fig, "13_decay")
