"""Empirical false-positive rate of the spin (68-parcel, as used in the paper), BrainSMASH (68, Euclidean) and Moran spectral nulls,
and of the left-hemisphere-only spin and BrainSMASH nulls, for pairs of INDEPENDENT maps simulated with the spatial autocorrelation
and hemispheric symmetry of the principal gradient (x) and the adult MDD map (y). Outputs ../salidas/calibracion_nulos.json."""
import json, sys, numpy as np
from scipy.stats import rankdata
from comun11 import *

NSIM = int(sys.argv[1]) if len(sys.argv) > 1 else 200
NSUR = 300
d = cargar(); g = d["H"]["GRADIENT1"]; y = d["E"]["MDD_GROSOR"]
D = A.distancias_euclideas(); DL = D[:34, :34]; perms = A.permutaciones_spin()[:2000]
permsL = spin_perms_hemi(A.CENTS["L"], 2000, 99)
W = np.where(D > 0, 1 / np.where(D > 0, D, 1), 0)
def moran(v):
    vc = v - v.mean(); return len(v) / W.sum() * (vc @ W @ vc) / (vc @ vc)
rng = np.random.default_rng(2026)
def sim(Lsc, sym_r, n=1):
    C = np.exp(-DL / Lsc); Lc = np.linalg.cholesky(C + 1e-8 * np.eye(34))
    left = (Lc @ rng.normal(size=(34, n))).T
    noise_sd = np.sqrt(1 / sym_r ** 2 - 1) if sym_r < 1 else 0
    right = left + noise_sd * (Lc @ rng.normal(size=(34, n))).T
    return np.hstack([left, right])
target = {"x": (moran(g), np.corrcoef(g[:34], g[34:])[0, 1]), "y": (moran(y), np.corrcoef(y[:34], y[34:])[0, 1])}
fit = {}
for k, (I0, sr) in target.items():
    best = None
    for Lsc in [5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 130, 160]:
        Is = np.mean([moran(v) for v in sim(Lsc, sr, 200)])
        if best is None or abs(Is - I0) < abs(best[1] - I0): best = (Lsc, Is)
    fit[k] = {"moran_target": float(I0), "length_mm": best[0], "moran_sim": float(best[1]), "sym_r": float(sr)}
print(fit, flush=True)
P = {k: [] for k in ("spin68", "smash68", "msr68", "spinL", "smashL")}
for i in range(NSIM):
    x = sim(fit["x"]["length_mm"], fit["x"]["sym_r"])[0]; yy = sim(fit["y"]["length_mm"], fit["y"]["sym_r"])[0]
    r = np.corrcoef(rankdata(x), rankdata(yy))[0, 1]
    P["spin68"].append(p2(r, corr_null(rankdata(x), rankdata(yy)[perms])))
    S = np.apply_along_axis(rankdata, 1, smash(x, D, NSUR, seed=i)); P["smash68"].append(p2(r, corr_null(rankdata(yy), S)))
    Mx = np.apply_along_axis(rankdata, 1, msr(x, D, 1000, i)); P["msr68"].append(p2(r, corr_null(rankdata(yy), Mx)))
    xl, yl = x[:34], yy[:34]; rl = np.corrcoef(rankdata(xl), rankdata(yl))[0, 1]
    P["spinL"].append(p2(rl, corr_null(rankdata(xl), rankdata(yl)[permsL])))
    SL = np.apply_along_axis(rankdata, 1, smash(xl, DL, NSUR, seed=10000 + i)); P["smashL"].append(p2(rl, corr_null(rankdata(yl), SL)))
    if i % 20 == 0: print(i, {k: float(np.mean(np.array(v) < .05)) for k, v in P.items()}, flush=True)
out = {"n_sim": NSIM, "n_surrogates_smash": NSUR, "n_rot": 2000, "fit": fit,
       "false_positive_rate_alpha05": {k: float(np.mean(np.array(v) < .05)) for k, v in P.items()},
       "false_positive_rate_alpha01": {k: float(np.mean(np.array(v) < .01)) for k, v in P.items()},
       "binomial_se_at_05": float(np.sqrt(.05 * .95 / NSIM))}
(OUT / "calibracion_nulos.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print(out)
