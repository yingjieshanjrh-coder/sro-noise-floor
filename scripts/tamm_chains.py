"""Monte Carlo trajectories of Tamm et al. (DFT-MC, NiCrCo and NiCrCoFe, 108
atoms) analysed against the exact random-cell null.

Data: A. Tamm, "Short-range order structures of Ni-based FCC ternary and
quaternary alloys", DATADOI (2025), doi:10.23673/RE-518 (CC BY 4.0).  Download
the dataset and pass the path of 2015-MC-DFT_structures.tar.gz:

    python3 tamm_chains.py /path/to/2015-MC-DFT_structures.tar.gz

According to the dataset README these are mostly preliminary runs, not the
production runs of the 2015 paper, and the POSCAR files are the trial
structures of the Metropolis chain.  The accepted chain is reconstructed from
the site differences between consecutive trials: a trial that is followed by
a structure one exchange away from it was accepted.

Effective number of independent configurations.  The runs are too short for
a reliable autocorrelation time: windowed estimators return n_eff of about
four to five whatever the true value once the series is not much longer than
its correlation time (see neff_estimator_check.py).  Instead an upper bound
is used.  On a chain that samples the random state, where every exchange is
accepted, one independent configuration of the 108-site cell takes about
0.42 exchanges per atom (snapshot_averaging.py).  An ordering chain at finite
temperature decorrelates more slowly per accepted exchange, so

    n_eff <= max(1, accepted exchanges per atom / 0.42).

Output: data/tamm_chains.csv, data/tamm_equilibration.csv,
figures/fig6_tamm_chains.{png,pdf}.
"""
import csv
import glob
import os
import re
import sys
import tarfile
import tempfile

import numpy as np
from scipy import stats

from _style import C, DATA, INK2, MK, panel_label, plt, save
from sronoise import WCNull, from_positions, warren_cowley


def read_poscar(path):
    L = open(path).read().split("\n")
    scale = float(L[1])
    lat = np.array([[float(x) for x in L[i].split()] for i in (2, 3, 4)]) * scale
    counts = [int(x) for x in L[6].split()]
    n = sum(counts)
    pos = np.array([[float(x) for x in L[8 + i].split()[:3]] for i in range(n)])
    if L[7].strip().lower().startswith("c"):
        pos = pos @ np.linalg.inv(lat)
    return lat, pos % 1.0, np.repeat(np.arange(len(counts)), counts)


def grid_keys(pos):
    # 108-site fcc cell = 3x3x3 conventional cubes: sites on a 1/6 grid
    g = np.round(pos * 6).astype(int) % 6
    assert np.abs(pos * 6 - np.round(pos * 6)).max() < 0.5
    return [tuple(k) for k in g]


def ham(a, b):
    return int((a != b).sum())


def accepted_chain(t):
    s, cur = [t[0]], t[0]
    n_acc = 0
    for k in range(1, len(t)):
        if ham(t[k], cur) and k + 1 < len(t):
            if ham(t[k + 1], t[k]) in (0, 2) and ham(t[k + 1], cur) != 2:
                cur = t[k]
                n_acc += 1
        s.append(cur)
    return np.array(s), n_acc


def exchanges_per_config():
    """Exchanges per atom per independent configuration of the random-state
    chain, 2 tau m / N, from data/snapshot_averaging.csv (rows with tau
    resolved, i.e. tau > 0.6 snapshots)."""
    with open(os.path.join(DATA, "snapshot_averaging.csv")) as f:
        r = [row for row in csv.DictReader(f) if float(row["tau"]) > 0.6]
    return float(np.mean([2 * float(x["tau"]) * int(x["swaps_between"])
                          for x in r])) / 108.0


def n_accepted(s, start, stop):
    return sum(1 for k in range(max(start, 1), stop) if (s[k] != s[k - 1]).any())


def global_test(alpha, null, scale=1.0):
    labs = null.labels()
    keep = np.array([a <= b for (_, a, b) in labs])
    d = alpha.reshape(-1)[keep] - null.mean("standard")[keep]
    w, V = np.linalg.eigh(null.cov("standard")[np.ix_(keep, keep)] / scale)
    g = w > w.max() * 1e-9
    q = float(np.sum((V[:, g].T @ d) ** 2 / w[g]))
    return q, int(g.sum()), float(stats.chi2.sf(q, int(g.sum())))


def main(tarpath):
    work = tempfile.mkdtemp()
    with tarfile.open(tarpath) as tf:
        tf.extractall(work, filter="data")
    root = glob.glob(os.path.join(work, "*", "MC-DFT"))[0]
    dirs = sorted(d for d in glob.glob(root + "/**/simulation_*", recursive=True)
                  if os.path.isdir(d + "/structures"))
    lat, pos, _ = read_poscar(sorted(glob.glob(dirs[0] + "/structures/POSCAR_*"))[0])
    keys = sorted(set(grid_keys(pos)))
    index = {k: i for i, k in enumerate(keys)}
    cell = from_positions(np.array(keys) / 6.0, lat, n_shells=1, cartesian=False)
    assert cell.n_sites == 108 and cell.coordination(0) == 12

    def config(path):
        lat, pos, spec = read_poscar(path)
        cfg = np.empty(108, dtype=np.int32)
        for k, s in zip(grid_keys(pos), spec):
            cfg[index[k]] = s
        return cfg

    x_per = exchanges_per_config()
    print("exchanges per atom per independent configuration (random chain): "
          "%.2f" % x_per)
    rows, chains, nulls = [], {}, {}
    for d in dirs:
        alloy = "NiCrCo" if "/NiCrCo/" in d else "NiCrCoFe"
        T = int(re.search(r"/(\d{4})K/", d).group(1))
        sim = int(d[-1])
        t = np.array([config(f) for f in sorted(glob.glob(d + "/structures/POSCAR_*"))])
        K = int(t.max()) + 1
        if K not in nulls:
            nulls[K] = WCNull(cell, list(np.bincount(t[0], minlength=K)), [0])
        null = nulls[K]
        s, n_acc = accepted_chain(t)
        al = warren_cowley(cell, s, [0], K, "standard").reshape(len(s), K, K)
        iu = np.triu_indices(K)
        h0 = len(al) // 2
        half = al[h0:]
        acc2 = n_accepted(s, h0 + 1, len(s)) / 108
        neff = max(1.0, acc2 / x_per)
        p_chain = [global_test(a, null)[2] for a in al]
        chains[(alloy, T, sim)] = dict(alpha=al, s=s, p=np.array(p_chain), n_acc=n_acc, neff=neff)
        rows.append(dict(alloy=alloy, T=T, sim=sim, trials=len(t), accepted=n_acc,
                         accepted_per_atom=round(n_acc / 108, 2),
                         p_start=p_chain[0], p_final=p_chain[-1],
                         n_snapshots_second_half=len(half),
                         accepted_per_atom_second_half=round(acc2, 2),
                         n_eff_upper=round(neff, 1),
                         p_second_half_neff1=global_test(half.mean(0), null, 1.0)[2],
                         p_second_half_neff_upper=global_test(half.mean(0), null, neff)[2]))
        print(rows[-1], flush=True)

    with open(os.path.join(DATA, "tamm_chains.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    neffs = [r["n_eff_upper"] for r in rows]
    print("n_eff upper bound, second halves: %.1f-%.1f, median %.1f"
          % (min(neffs), max(neffs), np.median(neffs)))

    # equilibration: average over 4-6 trials per atom (the budget of the
    # production runs) against the last quarter, for runs of >= 20 trials/atom
    erows = []
    for (alloy, T, sim), ch in sorted(chains.items()):
        al, s = ch["alpha"], ch["s"]
        n = len(al)
        if n < 20 * 108:
            continue
        K = al.shape[1]
        sd = np.sqrt(np.diag(nulls[K].cov("standard"))).reshape(K, K)
        iu = np.triu_indices(K)
        w1, w2 = (4 * 108, 6 * 108), (3 * n // 4, n)
        ne1 = max(1.0, n_accepted(s, w1[0] + 1, w1[1]) / 108 / x_per)
        ne2 = max(1.0, n_accepted(s, w2[0] + 1, w2[1]) / 108 / x_per)
        d = (al[w1[0]:w1[1]].mean(0) - al[w2[0]:w2[1]].mean(0))[iu]
        for lab, (n1, n2) in (("1", (1.0, 1.0)), ("upper", (ne1, ne2))):
            z = d / (sd[iu] * np.sqrt(1 / n1 + 1 / n2))
            erows.append(dict(alloy=alloy, T=T, sim=sim, n_eff=lab,
                              n_eff_window_4_6=round(n1, 1), n_eff_last_quarter=round(n2, 1),
                              rms_difference=float(np.sqrt(np.mean(d ** 2))),
                              max_abs_z=float(np.abs(z).max()),
                              z_CrCr=float(z[list(zip(*iu)).index((1, 1))])))
            print(erows[-1])
    with open(os.path.join(DATA, "tamm_equilibration.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(erows[0]))
        w.writeheader()
        w.writerows(erows)

    # figure: Cr-Cr along the accepted chain and single-configuration p values
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    K = 3
    sd = np.sqrt(np.diag(nulls[K].cov("standard"))).reshape(K, K)
    mu = nulls[K].mean("standard").reshape(K, K)
    ax = axes[0]
    ax.axhspan(mu[1, 1] - 2 * sd[1, 1], mu[1, 1] + 2 * sd[1, 1], color="#ececec", zorder=0,
               label="random cell, $\\pm2\\sigma$")
    for i, T in enumerate((500, 800, 1200)):
        ch = chains[("NiCrCo", T, 1)]
        x = np.arange(len(ch["alpha"])) / 108.0
        ax.plot(x, ch["alpha"][:, 1, 1], color=C[i], lw=1.4, label=f"{T} K")
    ax.set_xlabel("Monte Carlo trials per atom")
    ax.set_ylabel("Cr–Cr $\\alpha$ (first shell)")
    panel_label(ax, "a")
    ax = axes[1]
    for i, T in enumerate((500, 800, 1200)):
        ch = chains[("NiCrCo", T, 1)]
        x = np.arange(len(ch["p"])) / 108.0
        ax.semilogy(x, np.clip(ch["p"], 1e-8, 1), color=C[i], lw=1.2, label=f"{T} K")
    ax.axhline(0.05, color=INK2, lw=0.8, ls="--")
    ax.text(1.01, 0.05, "0.05", color=INK2, fontsize=7, va="center", transform=ax.get_yaxis_transform())
    ax.set_xlabel("Monte Carlo trials per atom")
    ax.set_ylabel("$p$, single configuration")
    ax.set_ylim(1e-8, 2)
    panel_label(ax, "b")
    fig.tight_layout()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.98))
    save(fig, "fig6_tamm_chains")


if __name__ == "__main__":
    main(sys.argv[1])
