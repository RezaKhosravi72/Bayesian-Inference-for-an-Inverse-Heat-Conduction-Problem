# Bayesian inference for an inverse heat conduction problem

**One wall of a plate has an unknown temperature. I infer it from 100 noisy temperatures measured inside the plate, together with its uncertainty.**

![The 100 measurements in the plate, and the inferred temperature of the wall](figures/overview.png)

*Left: the measurements, and the wall whose temperature is unknown. Right: the inferred temperature along this wall. The red points are true values that were not used in the fit.*

## Problem

The plate is in a steady state, and three of its walls are kept at zero. Computing the inside from the wall is easy. Here the question is reversed: which wall temperature explains the measurements?

Heat conduction smooths out fine detail, so several walls can explain the same measurements. The answer therefore needs an uncertainty.

## Method

1. **Describe the wall.** Its temperature is a sum of 15 Gaussian functions with unknown coefficients $\alpha$.
2. **Link it to the sensors.** The heat equation is linear, so the measurements are $u = G\alpha + \varepsilon$. Each column of $G$ comes from one solution of the equation, and $\varepsilon$ is the noise.
3. **Apply Bayes' rule.** With normal noise and a normal prior, the posterior has a closed form. No sampling is needed.

## Results

- All ten true values lie inside the 90 % band.
- The measurements determine only about six of the fifteen unknowns. The prior decides the rest.
- The ten sensors nearest to the wall are almost as informative as all 100.

## Run

```bash
pip install -r requirements.txt
python heat.py      # the analysis, about one second
python plots.py     # the figures
```

## Read more

- [Report](report/report.pdf) (3 pages): the derivation, the tests and the limitations
- [Notebook](heat.ipynb): the same analysis, step by step
- [Second project](https://github.com/RezaKhosravi72/inverse-heat-band-test): what happens to the band when an assumption is wrong?

The data come from a coding challenge on Bayesian inference. Author: Reza Khosravi. [Statement of tools](TOOLS.md).
