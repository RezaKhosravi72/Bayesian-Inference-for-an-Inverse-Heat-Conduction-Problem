"""Test the sampler on a problem whose answer is known: NUTS in PyMC against the exact posterior of heat.py.

    python check_nuts.py      about one minute; needs pymc and arviz, and results/heat.npz
"""
import arviz as az
import numpy as np
import pymc as pm

d = np.load("results/heat.npz")
G, u, sigma, mean, cov = d["G"], d["u"], float(d["sigma"]), d["mean"], d["cov"]

with pm.Model():
    a = pm.Normal("a", 0, 0.5, shape=G.shape[1])             # the same prior as in heat.py
    pm.Normal("reading", pm.math.dot(G, a), sigma, observed=u)
    idata = pm.sample(1000, tune=1500, chains=4, random_seed=1, progressbar=False)

draws = idata.posterior["a"].values                          # (chains, draws, coefficients)
flat = draws.reshape(-1, draws.shape[-1])
summary = az.summary(idata).astype(float)
print("largest R-hat", summary["r_hat"].max(), "  smallest effective sample size", summary[["ess_bulk", "ess_tail"]].min().min())
print("divergences", int(idata.sample_stats["diverging"].sum()))
print("largest difference of a mean, in posterior standard deviations", np.abs((flat.mean(0) - mean) / np.sqrt(np.diag(cov))).max().round(3))
print("ratio of the standard deviations, smallest and largest", (flat.std(0) / np.sqrt(np.diag(cov))).min().round(3), (flat.std(0) / np.sqrt(np.diag(cov))).max().round(3))
np.savez("results/nuts.npz", draws=draws)
