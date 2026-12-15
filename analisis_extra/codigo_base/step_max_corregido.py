"""Fase 3 (statistical review obs. 3): corrected max-over-cut-offs test of the quintile step model.
The earlier code compared the observed dR2 at the 20% cut-off with the null maximum over cut-offs (10-50%);
the correct max-statistic test compares the observed MAXIMUM over the same cut-offs with the null maximum.
Uses the same 5,000 rotations and 5,000 variogram surrogates of the gradient as analisis_principal.py (seed/files unchanged)."""
import json
import numpy as np
from comun11 import *

d = cargar(); g = d["H"]["GRADIENT1"]; y = d["E"]["MDD_GROSOR"]
perms = A.permutaciones_spin()
SG = np.load(SURR_PREV / "smash_g.npy").astype(float)
cuts = np.arange(10, 55, 5)

def best_step(gg):
    lin = r2(y, gg)[0]
    return np.array([r2(y, np.column_stack([(gg <= np.percentile(gg, c)).astype(float), gg]))[0] - lin for c in cuts])

obs = best_step(g)
nr = np.array([best_step(g[p]) for p in perms[:5000]]); ns = np.array([best_step(s) for s in SG[:5000]])
res = {"cuts_pct": cuts.tolist(), "dR2_obs": obs.round(4).tolist(), "obs_max": float(obs.max()),
       "obs_argmax_pct": int(cuts[obs.argmax()]), "dR2_at_20": float(obs[2]),
       "p_spin_max_correct": p1(obs.max(), nr.max(1)), "p_smash_max_correct": p1(obs.max(), ns.max(1)),
       "p_spin_at20_vs_nullmax_old": p1(obs[2], nr.max(1)), "p_smash_at20_vs_nullmax_old": p1(obs[2], ns.max(1)),
       "p_spin_at20_fixed": p1(obs[2], nr[:, 2]), "p_smash_at20_fixed": p1(obs[2], ns[:, 2]),
       "n_null": [len(nr), len(ns)]}
(OUT / "step_max_corregido.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
