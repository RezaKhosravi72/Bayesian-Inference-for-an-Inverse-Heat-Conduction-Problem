"""The figures, from results/heat.npz (heat.py) and results/nuts.npz (check_nuts.py).

    python plots.py      writes figures/*.png
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

NAVY, BLUE, PALE, GOLD, RED, GREY = "#0B3156", "#3D6FA5", "#D5E2F1", "#E0A800", "#8C2341", "#78808C"
HEAT = LinearSegmentedColormap.from_list("heat", ["#0B3156", "#3D6FA5", "#D5E2F1", "#F4CA3E", "#C4502E"])
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": NAVY, "axes.labelcolor": "#333", "axes.edgecolor": "#9AA3AE", "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": "#555", "ytick.color": "#555", "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.12})
d = np.load("results/heat.npz")
Z90 = 1.645
line, f, sd, prior = d["line"], d["f_mean"], d["f_sd"], d["f_prior_sd"]


def save(fig, name):
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)


# --- 1. the data: where the sensors are and what they show
fig, ax = plt.subplots(figsize=(5.4, 4.5))
points = ax.scatter(d["x"], d["y"], c=d["u"], cmap=HEAT, s=48, edgecolor="white", linewidth=0.6, zorder=3)
ax.plot([0, 0], [0, 1], color=RED, lw=5, solid_capstyle="butt", clip_on=False)
ax.plot([0, 1, 1, 0], [0, 0, 1, 1], color=GREY, lw=1.4)
ax.text(-0.045, 0.5, "unknown wall temperature f(y)", rotation=90, ha="center", va="center", color=RED, fontweight="bold")
ax.set(xlim=(-0.09, 1.01), ylim=(-0.02, 1.02), aspect="equal", xlabel="x", title="100 noisy temperatures inside the plate")
ax.set_yticks([]); ax.spines[["left", "bottom"]].set_visible(False)
fig.colorbar(points, ax=ax, shrink=0.75, label="measured temperature", pad=0.03).outline.set_visible(False)
save(fig, "1_data")

# --- 2. the answer: the wall, its band, and the true values
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.fill_between(line, f - Z90 * sd, f + Z90 * sd, color=PALE, label="90 % band")
ax.plot(line, f, color=NAVY, lw=2.4, label="posterior mean")
ax.scatter(d["y_true"], d["f_true"], color=RED, s=42, zorder=4, edgecolor="white", linewidth=0.8, label="true values, not used in the fit")
ax.set(xlabel="position y on the wall", ylabel="wall temperature f(y)", xlim=(0, 1), title="The temperature of the wall, from the sensors inside")
ax.legend(loc="lower left")
save(fig, "2_wall")

# --- 3. the plate that belongs to this wall
fig, ax = plt.subplots(figsize=(5.4, 4.3))
edge = np.linspace(0, 1, len(d["plate"]))
image = ax.contourf(edge, edge, d["plate"].T, levels=np.linspace(-0.04, 0.56, 25), cmap=HEAT)
ax.contour(edge, edge, d["plate"].T, levels=[0.05, 0.1, 0.2, 0.3, 0.4], colors="white", linewidths=0.8, alpha=0.8)
ax.set(aspect="equal", xlabel="x", ylabel="y", title="Away from the wall, the pattern is smoothed out")
ax.spines[["left", "bottom"]].set_visible(False)
fig.colorbar(image, ax=ax, shrink=0.8, ticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5], label="temperature (posterior mean)", pad=0.03).outline.set_visible(False)
save(fig, "3_plate")

# --- 4. prior and posterior
fig, ax = plt.subplots(figsize=(7.2, 3.9))
ax.fill_between(line, -Z90 * prior, Z90 * prior, color="#ECEEF2")
ax.fill_between(line, f - Z90 * sd, f + Z90 * sd, color=BLUE)
ax.text(0.5, 1.12, "before the data: prior, 90 % band", ha="center", color=GREY, fontweight="bold")
ax.annotate("after the data: posterior, 90 % band", (0.62, 0.36), (0.5, 0.78), ha="center", color=NAVY, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=NAVY, lw=1))
ax.set(xlabel="position y on the wall", ylabel="wall temperature f(y)", xlim=(0, 1), title="What the 100 readings added")
save(fig, "4_prior_posterior")

# --- 5. identifiability: what is left of the prior, for each combination of the coefficients
left = d["left_over"]
fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.bar(np.arange(1, 16), left, color=[NAVY if v < 0.1 else GOLD if v < 0.9 else "#C9CED6" for v in left], width=0.72)
ax.axhline(1, color=GREY, lw=0.8, ls=":")
ax.text(3, 0.12, "fixed by the data", ha="center", color=NAVY, fontweight="bold")
ax.text(5.55, 0.74, "partly", ha="center", color="#A97F00", fontweight="bold")
ax.text(11.5, 1.04, "left as the prior", ha="center", color=GREY, fontweight="bold")
ax.set(xlabel="combination of the 15 coefficients, from smooth to finely varying", ylabel="posterior variance / prior variance",
       ylim=(0, 1.14), xticks=[1, 5, 10, 15], title="The data determine about six combinations out of fifteen")
save(fig, "5_identifiability")

# --- 6. the wall patterns behind the bars
fig, axes = plt.subplots(1, 4, figsize=(9.4, 2.35), sharey=True)
for ax, k in zip(axes, (0, 2, 5, 9)):
    p = d["patterns"][k] / np.abs(d["patterns"][k]).max()
    ax.axhline(0, color="#C9CED6", lw=0.8)
    ax.plot(line, p, color=NAVY if left[k] < 0.1 else "#A97F00" if left[k] < 0.9 else GREY, lw=2.2)
    ax.set_title(f"combination {k + 1}", fontsize=11)
    ax.set(xlabel="y", xticks=[0, 1], yticks=[])
    ax.spines["left"].set_visible(False)
    ax.text(0.5, -1.38, f"{100 * (1 - left[k]):.0f} % of the variance removed", ha="center", fontsize=9.5, color="#555")
    ax.set_ylim(-1.55, 1.15)
fig.tight_layout()
save(fig, "6_patterns")

# --- 7. the recovery test
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.axhline(90, color=RED, lw=1.4, ls="--")
ax.plot(line, 100 * d["coverage"], color=NAVY, lw=2.2)
ax.text(0.02, 91.2, "expected: 90 %", color=RED)
ax.set(xlabel="position y on the wall", ylabel="tests with the true wall\ninside the band (%)", xlim=(0, 1), ylim=(80, 100),
       title="Recovery test: 2000 made-up walls")
save(fig, "7_recovery")

# --- 8. sensors that were held back
fig, ax = plt.subplots(figsize=(4.6, 4.3))
low, half = d["predicted"], Z90 * d["predicted_sd"]
inside = np.abs(d["u"] - low) < half
ax.plot([-0.1, 0.5], [-0.1, 0.5], color=GREY, lw=1)
ax.errorbar(low[inside], d["u"][inside], xerr=half[inside], fmt="o", ms=4, color=NAVY, elinewidth=0.6, alpha=0.75)
ax.errorbar(low[~inside], d["u"][~inside], xerr=half[~inside], fmt="o", ms=5, color=RED, elinewidth=0.8)
ax.text(0.03, 0.95, f"{inside.sum()} of 100 inside their 90 % interval", transform=ax.transAxes, color=NAVY, fontweight="bold")
ax.text(0.97, 0.05, f"{(~inside).sum()} outside", transform=ax.transAxes, color=RED, fontweight="bold", ha="right")
ax.set(xlabel="predicted from the other sensors", ylabel="measured", title="Every sensor held back once")
save(fig, "8_held_back")

# --- 9. other prior widths: the curve stays, the band does not
fig, (left_ax, right_ax) = plt.subplots(1, 2, figsize=(9.4, 3.6))
for p, m, s, c in zip(d["other_priors"], d["other_means"], d["other_sds"], ("#9DBAD9", NAVY, GOLD, RED)):
    left_ax.plot(line, m, color=c, lw=2)
    right_ax.plot(line, Z90 * s, color=c, lw=2)
    right_ax.text(1.015, Z90 * s[-1], f"{p:g}", color=c, fontweight="bold", va="center")
right_ax.text(1.0, 0.315, "prior standard\ndeviation", ha="center", fontsize=9.5, color="#555")
left_ax.set(xlabel="position y on the wall", ylabel="wall temperature f(y)", xlim=(0, 1), title="Four priors, one curve ...")
right_ax.set(xlabel="position y on the wall", ylabel="half width of the 90 % band", xlim=(0, 1), ylim=(0, 0.3), title="... but not one band")
fig.tight_layout(w_pad=3)
save(fig, "9_other_priors")

# --- 10. where to put ten sensors
fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.plot(d["distance"], d["design_n"], color=NAVY, lw=2.4, marker="o", ms=4)
ax.annotate("close: fine detail is still there", (d["distance"][0], d["design_n"][0]), (0.17, d["design_n"][0] - 0.1), color=NAVY,
            va="center", arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
ax.annotate("far: only a broad average is left", (d["distance"][13], d["design_n"][13]), (0.52, d["design_n"][13] + 1.5), color=GREY,
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
ax.set(xlabel="distance of the ten sensors from the unknown wall", ylabel="number of combinations\nthe data determine", ylim=(0, None),
       xlim=(0, 0.95), title="Ten sensors say more when they are close to the wall")
save(fig, "10_design")

# --- 11. the sampler against the exact answer
draws = np.load("results/nuts.npz")["draws"].reshape(-1, 15)
B = np.exp(-0.5 * ((line[:, None] - np.linspace(0, 1, 15)) / 0.15) ** 2)
walls = draws @ B.T
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.fill_between(line, f - Z90 * sd, f + Z90 * sd, color=PALE, label="exact 90 % band")
ax.plot(line, f, color=NAVY, lw=3, label="exact mean")
ax.plot(line, walls.mean(0), color=GOLD, lw=1.6, ls=(0, (4, 3)), label="NUTS mean and 90 % band")
for q in (5, 95):
    ax.plot(line, np.percentile(walls, q, axis=0), color=GOLD, lw=1.2, ls=(0, (4, 3)))
ax.set(xlabel="position y on the wall", ylabel="wall temperature f(y)", xlim=(0, 1), title="NUTS gives the exact answer back")
ax.legend(loc="lower left")
save(fig, "11_nuts")

# --- 12. why the readings are G times the coefficients: the plate is a sum of simple plates
fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7))
plates = [*d["single"], d["single"].sum(0)]
levels = np.linspace(-0.02, plates[-1].max() + 0.02, 27)
for ax, plate, name, sign in zip(axes, plates, ("only bump 3", "only bump 9", "only bump 14", "all three together"), ("+", "+", "=", "")):
    ax.contourf(edge, edge, plate.T, levels=levels, cmap=HEAT)
    ax.set_title(name, fontsize=11, color=RED if name.startswith("all") else NAVY)
    ax.set(aspect="equal", xticks=[], yticks=[], xlabel="x", ylabel="y")
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.text(1.12, 0.5, sign, transform=ax.transAxes, fontsize=20, color=NAVY, ha="center", va="center")
fig.tight_layout(w_pad=2)
save(fig, "12_superposition")

# --- 13. why fine detail is lost: a wall pattern sin(n pi y) fades with the distance from the wall
depth = np.linspace(0, 0.995, 300)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for n, c, at in ((1, NAVY, 0.60), (3, BLUE, 0.735), (6, "#C79200", 0.37), (12, RED, 0.187)):
    left = np.sinh(n * np.pi * (1 - depth)) / np.sinh(n * np.pi)
    ax.plot(depth, left, color=c, lw=2.3)
    ax.text(at, 0.2 if n == 1 else 0.0013, "one broad arch" if n == 1 else f"{n} arches", color=c, fontweight="bold")
ax.axvline(d["x"].min(), color=GREY, lw=1, ls=":")
ax.text(d["x"].min() - 0.008, 0.0014, "first sensors", color=GREY, fontsize=9.5, rotation=90, ha="right")
ax.set(xlabel="distance x from the wall", ylabel="part of the pattern that is left", xlim=(0, 1), ylim=(1e-3, 1.1), yscale="log",
       title="The finer the pattern on the wall, the faster it fades")
ax.set_yticks([1, 0.1, 0.01, 0.001], ["100 %", "10 %", "1 %", "0.1 %"])
ax.minorticks_off()
save(fig, "13_decay")
