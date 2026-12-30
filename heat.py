"""Find the unknown temperature along one wall of a square plate from 100 noisy temperatures inside it.

    python heat.py      everything below, in about a second; numbers on the screen and in results/heat.npz
    python plots.py     the figures
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# --- 1. settings
N_GRID = 40            # inner grid points per direction
N_BUMPS = 15           # unknown coefficients: one bump function each
WIDTH = 0.15           # standard deviation of a bump, in units of the side of the plate
SENSOR = 0.03          # a sensor averages the plate over this distance
PRIOR_SD = 0.5         # prior standard deviation of each coefficient
Z90 = 1.645            # a normal distribution has 90 % of its mass within 1.645 standard deviations
rng = np.random.default_rng(1)

# --- 2. the data
data = np.load("data/measurements.npz")
x, y, u, sigma = data["x_meas"], data["y_meas"], data["u_meas"], float(data["sigma"])
y_true, f_true = data["f_true_y"], data["f_true_vals"]      # ten true wall values: used in part 7 only
centres = np.linspace(0, 1, N_BUMPS)


def bumps(y):
    """Value of every bump function at the positions y, shape (len(y), N_BUMPS)."""
    return np.exp(-0.5 * ((np.asarray(y)[:, None] - centres) / WIDTH) ** 2)


# --- 3. the physics: steady heat conduction, Laplace equation with the wall temperature at x = 0
def solve_plate(wall, n=N_GRID):
    """Temperature on the grid (x, y), edges included; the other three walls are at zero."""
    second = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n))              # second difference in one direction
    laplace = sp.kron(second, sp.eye(n)) + sp.kron(sp.eye(n), second)    # sum over both directions
    rhs = np.zeros((n, n))
    rhs[0] = -wall[1:-1]                                                 # the known neighbour at x = 0
    plate = np.zeros((n + 2, n + 2))
    plate[0] = wall
    plate[1:-1, 1:-1] = spla.spsolve(laplace.tocsc(), rhs.ravel()).reshape(n, n)
    return plate


def read_sensors(plate, x, y):
    """What sensors at (x, y) show: a weighted mean of the grid temperatures around each sensor."""
    grid = np.linspace(0, 1, len(plate))
    wx = np.exp(-0.5 * ((grid - x[:, None]) / SENSOR) ** 2)
    wy = np.exp(-0.5 * ((grid - y[:, None]) / SENSOR) ** 2)
    wx, wy = wx / wx.sum(1, keepdims=True), wy / wy.sum(1, keepdims=True)
    return np.einsum("ki,ij,kj->k", wx, plate, wy)


def forward_matrix(x, y, n=N_GRID):
    """The equation is linear, so the sensors read G @ coefficients. Column j: only bump j, with height one."""
    edge = np.linspace(0, 1, n + 2)
    return np.column_stack([read_sensors(solve_plate(b, n), x, y) for b in bumps(edge).T])


G = forward_matrix(x, y)                                                 # (100 sensors, 15 coefficients)


# --- 4. Bayes: linear model, normal noise and normal prior give a normal posterior in closed form
def posterior(G, u, prior_sd=PRIOR_SD):
    """Mean and covariance of the coefficients."""
    precision = G.T @ G / sigma**2 + np.eye(N_BUMPS) / prior_sd**2       # data information + prior information
    cov = np.linalg.inv(precision)
    return cov @ G.T @ u / sigma**2, cov


def on_the_wall(mean, cov, y):
    """Mean and standard deviation of the wall temperature at the positions y."""
    B = bumps(y)
    return B @ mean, np.sqrt(np.einsum("ij,jk,ik->i", B, cov, B))


mean, cov = posterior(G, u)
line = np.linspace(0, 1, 201)
f_mean, f_sd = on_the_wall(mean, cov, line)
f_prior_sd = PRIOR_SD * np.sqrt((bumps(line) ** 2).sum(1))
misfit = np.sqrt(np.mean((u - G @ mean) ** 2)) / sigma
print(f"fit: typical residual / noise = {misfit:.2f}")

# --- 5. check of the solver against an exact solution
edge = np.linspace(0, 1, N_GRID + 2)
exact = np.sinh(np.pi * (1 - edge[:, None])) / np.sinh(np.pi) * np.sin(np.pi * edge)
solver_error = np.abs(solve_plate(np.sin(np.pi * edge)) - exact).max()
print(f"solver: largest error {solver_error:.5f} of a wall temperature of 1")
fine, _ = on_the_wall(*posterior(forward_matrix(x, y, n=2 * N_GRID), u), line)
print(f"solver: with a grid twice as fine the wall moves by at most {np.abs(fine - f_mean).max():.4f}")

# --- 6. recovery: 2000 made-up walls from the prior, their data, and the fit. How often is the wall in its 90 % band?
n_test = 2000
B = bumps(line)
truth = rng.normal(0, PRIOR_SD, (n_test, N_BUMPS))
fake = truth @ G.T + rng.normal(0, sigma, (n_test, len(u)))
fitted = fake @ G @ cov / sigma**2                                       # the posterior means of all tests
coverage = np.mean(np.abs((fitted - truth) @ B.T) < Z90 * f_sd, axis=0)
print(f"recovery: at each position, the true wall is in the 90 % band in {100 * coverage.mean():.0f} % of the tests")

# --- 7. two tests on the real data
group = rng.permutation(len(u)) % 5                                      # every sensor is held back once
predicted, predicted_sd = np.zeros(len(u)), np.zeros(len(u))
for k in range(5):
    out = group == k
    m, c = posterior(G[~out], u[~out])
    predicted[out] = G[out] @ m
    predicted_sd[out] = np.sqrt(np.einsum("ij,jk,ik->i", G[out], c, G[out]) + sigma**2)
held_back = int(np.sum(np.abs(u - predicted) < Z90 * predicted_sd))
m, s = on_the_wall(mean, cov, y_true)
true_inside = int(np.sum(np.abs(m - f_true) < Z90 * s))
print(f"held-back sensors in their 90 % band: {held_back} of {len(u)}")
print(f"true wall values in the 90 % band: {true_inside} of {len(y_true)}")

# --- 8. identifiability: which combinations of the coefficients do the data determine?
_, strength, patterns = np.linalg.svd(G, full_matrices=False)            # patterns: one combination per row
left_over = 1 / (1 + (PRIOR_SD * strength / sigma) ** 2)                 # posterior variance / prior variance
determined = np.sum(1 - left_over)
print(f"the 100 sensors determine about {determined:.1f} of the {N_BUMPS} combinations")

# --- 9. the prior: what happens to the wall and to its band with another prior width?
middle = (line > 0.1) & (line < 0.9)
other_priors = np.array([0.25, 0.5, 1.0, 2.0])
other_means, other_sds = [], []
for p in other_priors:
    other = posterior(G, u, p)
    m, s = on_the_wall(*other, line)
    m_true, s_true = on_the_wall(*other, y_true)
    other_means.append(m)
    other_sds.append(s)
    spread = sigma**2 * np.eye(len(u)) + p**2 * G @ G.T                  # the covariance of the readings, before they are seen
    root = np.linalg.cholesky(spread)
    evidence = -0.5 * np.sum(np.linalg.solve(root, u) ** 2) - np.log(np.sqrt(2 * np.pi) * np.diag(root)).sum()    # log marginal likelihood
    print(f"prior {p:4.2f}: residual / noise {np.sqrt(np.mean((u - G @ other[0]) ** 2)) / sigma:.2f}, "
          f"wall moves by at most {np.abs(m - f_mean)[middle].max():.3f}, its standard deviation is {s[middle].mean():.3f}, "
          f"{np.sum(np.abs(m_true - f_true) < Z90 * s_true)} of {len(y_true)} true values inside, "
          f"log marginal likelihood {evidence:.1f}")

# --- 10. design: ten sensors in one column. How much do they say about the wall, by distance?
distance = np.linspace(0.05, 0.9, 18)
ten = np.linspace(0.05, 0.95, 10)
design_sd, design_n = [], []
for d in distance:
    g = forward_matrix(np.full(10, d), ten)
    c = posterior(g, np.zeros(10))[1]                                    # the covariance does not need the readings
    design_sd.append(on_the_wall(mean, c, line)[1][middle].mean())
    design_n.append(N_BUMPS - np.trace(c) / PRIOR_SD**2)
near, far = x < 0.1, x > 0.1
for name, use in (("10 sensors nearest to the wall", near), ("the other 90 sensors", far)):
    c = posterior(G[use], u[use])[1]
    print(f"{name}: mean standard deviation of the wall {on_the_wall(mean, c, line)[1][middle].mean():.3f}")
print(f"all 100 sensors: {f_sd[middle].mean():.3f}")

# --- 11. three walls with one bump each, and their sum: the equation is linear
single = np.array([solve_plate(b) for b in bumps(edge).T[[2, 8, 13]]])

np.savez("results/heat.npz", x=x, y=y, u=u, sigma=sigma, y_true=y_true, f_true=f_true, G=G, mean=mean, cov=cov, line=line,
         f_mean=f_mean, f_sd=f_sd, f_prior_sd=f_prior_sd, plate=solve_plate(bumps(edge) @ mean), coverage=coverage,
         predicted=predicted, predicted_sd=predicted_sd, left_over=left_over, patterns=patterns @ B.T,
         other_priors=other_priors, other_means=other_means, other_sds=other_sds, distance=distance, design_sd=design_sd, design_n=design_n, single=single)
