# Bayesian inference for an inverse heat conduction problem

One wall of a plate has an unknown temperature. This project finds it from 100 noisy temperatures measured inside the plate, and says how certain the answer is.

![Ten sensors near the wall against ninety further away](animations/near_and_far.gif)

*Black: the sensors used so far. Right: the wall temperature that they give, with its 90 % band. The ten true values (red) were not used in the fit.*

## The model

The wall temperature is a sum of 15 smooth bumps with unknown heights. The heat equation is linear, so the 100 readings are a matrix times these heights, plus normal noise. With a normal prior, the posterior is exact and needs no sampling.

## What it shows

1. **The plate hides the details.** Heat conduction smooths them out, so the readings determine only about six of the fifteen unknowns.
2. **The prior decides the rest.** Another prior hardly moves the curve, but it changes the width of the band.
3. **The place of a sensor counts more than the number.** The ten sensors nearest to the wall are almost as good as all 100.

The band was tested on 2000 made-up walls: at each position it holds the true wall in 90 % of the cases.

## Run it

```bash
pip install -r requirements.txt
python heat.py          # the whole analysis, about one second
python plots.py         # the figures
```

`heat.ipynb` holds the same code with the figures. `check_nuts.py` compares the exact posterior with NUTS in PyMC.

## Read more

- [The report](report/report.pdf): derivations, checks and limits
- [Version 2](https://github.com/RezaKhosravi72/inverse-heat-band-test): is the band still right when an assumption is wrong?

The data come from a coding challenge on Bayesian inference.

Author: Reza Khosravi. Tools: [TOOLS.md](TOOLS.md).
