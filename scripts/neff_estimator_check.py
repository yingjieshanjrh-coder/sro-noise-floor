"""Behaviour of the windowed autocorrelation estimate of n_eff on short series.

The estimator previously applied to the Tamm trajectories (integrated
autocorrelation summed while every component stays above 0.05, window at most
a quarter of the series) is applied to AR(1) series with six components and a
known integrated autocorrelation time.  Once the series is not much longer
than tau, the estimate stays at n_eff of about four to five whatever the true
value, so it cannot be used for runs of a few hundred correlated snapshots.

Output: data/neff_estimator_check.csv
"""
import csv
import os

import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def tau_window(x):
    x = x - x.mean(0)
    v = (x * x).mean(0)
    t = np.full(x.shape[1], 0.5)
    alive = np.ones(x.shape[1], bool)
    for k in range(1, len(x) // 4):
        r = (x[:-k] * x[k:]).mean(0) / v
        alive &= r > 0.05
        if not alive.any():
            break
        t += np.where(alive, r, 0)
    return float(np.mean(t))


def ar1(phi, n, m, rng, burn=2000):
    e = rng.normal(size=(n + burn, m))
    x = np.empty_like(e)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for k in range(1, len(x)):
        x[k] = phi * x[k - 1] + e[k]
    return x[burn:]


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    rows = []
    for tau in (5, 50, 500, 5000):
        phi = (2 * tau - 1) / (2 * tau + 1)     # tau_int = (1+phi)/(2(1-phi))
        for n in (63, 275, 1525):
            est = [max(1.0, n / (2 * tau_window(ar1(phi, n, 6, rng))))
                   for _ in range(200)]
            rows.append(dict(tau_true=tau, n_snapshots=n,
                             n_eff_true=round(max(1.0, n / (2 * tau)), 2),
                             n_eff_estimated_median=round(float(np.median(est)), 2),
                             n_eff_estimated_q10=round(float(np.quantile(est, 0.1)), 2),
                             n_eff_estimated_q90=round(float(np.quantile(est, 0.9)), 2)))
            print(rows[-1], flush=True)
    with open(os.path.join(DATA, "neff_estimator_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
