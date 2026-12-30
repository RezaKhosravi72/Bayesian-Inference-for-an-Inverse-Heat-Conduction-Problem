# Bayesian inference for an inverse heat conduction problem

One wall of a square plate has an unknown temperature. This project infers it from 100 noisy temperatures measured inside the
plate, with the heat equation as the model and Bayes' rule for the uncertainty.

![The problem](figures/0_setup.png)

## The answer

![The inferred wall temperature](figures/2_wall.png)

The band is the 90 % band of the posterior. The red points are ten true wall temperatures that come with the data. They were not used in the fit.

## The model

| Part | Choice |
|---|---|
| wall temperature | a sum of 15 Gaussian functions with unknown coefficients `alpha` |
| physics | Laplace equation, solved with finite differences; it is linear, so the readings are `G alpha` + noise |
| noise | normal, standard deviation 0.02, given with the data |
| prior | normal, standard deviation 0.5 for each coefficient |
| posterior | normal, in closed form; no sampling is needed |

## What it shows

1. **Heat conduction smooths.** Fine detail on the wall fades before it reaches the sensors. The readings determine about six of the
   fifteen combinations of the coefficients.
2. **The prior decides the rest.** Another prior leaves the curve in place, but it changes the width of the band. The fit to the readings does not show this.
3. **The place of a sensor counts more than the number of sensors.** The ten sensors nearest to the wall give almost the same uncertainty as all 100.

![Another prior changes the band, not the curve](figures/9_other_priors.png)

## Checks

| Check | Result |
|---|---|
| solver against an exact solution | largest error 0.0002 for a wall temperature of 1 |
| 2000 made-up walls, fitted again | at each position, the true wall is in the 90 % band in 90 % of the tests |
| every sensor held back once | 89 of 100 readings inside their 90 % interval |
| ten true wall temperatures | 10 of 10 inside the 90 % band |
| NUTS (PyMC) against the exact posterior | the same mean and band |

The derivations, the other figures and the limits are in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt
python heat.py          # the whole analysis, about one second
python plots.py         # the figures
python check_nuts.py    # optional: the sampler test, about one minute
```

`heat.ipynb` is the same code as `heat.py`, cell by cell, with the figures.

## Files

| File | Content |
|---|---|
| `heat.py` | solver, posterior, checks, identifiability, prior, sensor positions |
| `plots.py` | the figures, from the saved results |
| `check_nuts.py` | the sampler test |
| `heat.ipynb` | the notebook |
| `data/measurements.npz` | positions and values of the readings, noise level, ten true wall temperatures |
| `results/` | the saved results |
| `figures/`, `report/` | figures with their sources, report |

The data come from a coding challenge on Bayesian inference.

Author: Reza Khosravi. Tools: see [`TOOLS.md`](TOOLS.md).
