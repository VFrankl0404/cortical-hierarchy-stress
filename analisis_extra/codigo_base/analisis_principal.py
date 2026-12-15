"""Project 11 statistical re-analysis: null-model comparison, FDR families, incremental variance with spatial nulls of dR2,
collinearity, left-hemisphere-only check, step cut-point selection, mediation under variogram null. Outputs in ../salidas."""
import csv
import json
import numpy as np
from scipy.stats import rankdata
from comun11 import *

NS = 10000
d = cargar(); H, E, PET, M, genes = d["H"], d["E"], d["PET"], d["M"], d["genes"]
g = H["GRADIENT1"]; y = E["MDD_GROSOR"]; st = d["estres"]; pet1 = d["pet_pc1"]
D = A.distancias_euclideas(); perms = A.permutaciones_spin()
CL = A.CENTS["L"]; DL = D[:34, :34]; permsL = spin_perms_hemi(CL, NS, 99)


def surr(nombre, x, Dm, n=NS):
    f = OUT / f"smash_{nombre}.npy"
    if (SURR_PREV / f.name).exists():  # fase 3: reuse the cached surrogates of the November run (same seed)
        return np.load(SURR_PREV / f.name).astype(float)
    if f.exists():
        return np.load(f).astype(float)
    s = smash(x, Dm, n); np.save(f, s.astype(np.float32)); return s


def rk_rows(S):
    return np.apply_along_axis(rankdata, 1, S)


SG = surr("g", g, D); SY = surr("y", y, D); SS = surr("stress", st, D)
MG = msr(g, D, NS, 3); MY = msr(y, D, NS, 4); MS = msr(st, D, NS, 5)
RSG, RSY, RSS, RMG, RMY, RMS = rk_rows(SG), rk_rows(SY), rk_rows(SS), rk_rows(MG), rk_rows(MY), rk_rows(MS)
res = {}


def hemi_r(v):
    return float(np.corrcoef(v[:34], v[34:])[0, 1])


res["symmetry"] = {"real": {"gradient": hemi_r(g), "mdd": hemi_r(y), "stress": hemi_r(st)},
                   "smash_median": {"gradient": float(np.median([hemi_r(s) for s in SG[:2000]])),
                                    "mdd": float(np.median([hemi_r(s) for s in SY[:2000]])),
                                    "stress": float(np.median([hemi_r(s) for s in SS[:2000]]))},
                   "msr_median": {"gradient": float(np.median([hemi_r(s) for s in MG[:2000]]))},
                   "spin_median": {"gradient": float(np.median([hemi_r(g[p]) for p in perms[:2000]]))}}


def key(x, yv, Sx=None, Sy=None, Mx=None, My=None):
    r = A.spearman(x, yv)[0]; out = {"rho": r}
    out["p_spin_rot_y"] = p2(r, corr_null(rankdata(x), rankdata(yv)[perms]))
    if Sx is not None: out["p_smash_surr_x"] = p2(r, corr_null(rankdata(yv), Sx))
    if Sy is not None: out["p_smash_surr_y"] = p2(r, corr_null(rankdata(x), Sy))
    if Mx is not None: out["p_msr_surr_x"] = p2(r, corr_null(rankdata(yv), Mx))
    if My is not None: out["p_msr_surr_y"] = p2(r, corr_null(rankdata(x), My))
    return out


FK = M[:, genes.index("FKBP5")]
res["key_associations"] = {
    "gradient_vs_mdd": key(g, y, RSG, RSY, RMG, RMY),
    "gradient_vs_stress": key(g, st, RSG, RSS, RMG, RMS),
    "gradient_vs_FKBP5": key(g, FK, RSG, None, RMG, None),
    "stress_vs_mdd": key(st, y, RSS, RSY, RMS, RMY)}

# Table 1 recomputed with three nulls; FDR pooled (as coded) vs within family (as described in Methods)
biol = {**{x: M[:, genes.index(x)] for x in GENES if x in genes}, "Stress-gene index (PC1)": st, "PET receptor PC1": pet1,
        **{f"PET {k}": v for k, v in PET.items()}, **{EJES[k]: H[k] for k in EJES if k != "GRADIENT1"}}
t1 = []
for k, v in biol.items():
    r = A.spearman(g, v)[0]
    t1.append({"map": k, "rho": r, "p_spin": p2(r, corr_null(rankdata(g), rankdata(v)[perms])),
               "p_smash": p2(r, corr_null(rankdata(v), RSG)), "p_msr": p2(r, corr_null(rankdata(v), RMG)),
               "family": "hierarchy" if k in EJES.values() else ("PET" if k.startswith("PET") else "molecular")})
for col in ("p_spin", "p_smash", "p_msr"):
    q = A.fdr([t[col] for t in t1])
    for t, qq in zip(t1, q): t[col.replace("p_", "q_pooled_")] = float(qq)
    for fam in ("molecular", "PET", "hierarchy"):
        idx = [i for i, t in enumerate(t1) if t["family"] == fam]
        q = A.fdr([t1[i][col] for i in idx])
        for i, qq in zip(idx, q): t1[i][col.replace("p_", "q_family_")] = float(qq)
res["table1"] = t1
with open(OUT / "tabla1_tres_nulos_fdr.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(t1[0])); w.writeheader(); w.writerows(t1)

# Table 2: FDR across the 30 disorder x axis spin tests (not applied in the original code)
t2 = []
for dd, nom in TRASTORNOS.items():
    for k in EJES:
        r = A.spearman(E[dd], H[k])[0]
        t2.append({"disorder": nom, "axis": EJES[k], "rho": r,
                   "p_spin": p2(r, corr_null(rankdata(E[dd]), rankdata(H[k])[perms]))})
for t, q in zip(t2, A.fdr([t["p_spin"] for t in t2])): t["q_spin_30"] = float(q)
res["table2_fdr"] = t2
with open(OUT / "tabla2_fdr.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(t2[0])); w.writeheader(); w.writerows(t2)

# collinearity among predictors
others = [H[k] for k in EJES if k != "GRADIENT1"] + [pet1]
names = [EJES[k] for k in EJES if k != "GRADIENT1"] + ["PET PC1"]
Xall = np.column_stack(others + [g, st]); nall = names + ["Gradient", "Stress index"]
Zs = (Xall - Xall.mean(0)) / Xall.std(0)
Rm = np.corrcoef(Zs.T); vif = np.diag(np.linalg.inv(Rm)); ev = np.linalg.eigvalsh(Rm)
R6 = np.corrcoef(Zs[:, :6].T)
res["collinearity"] = {"names": nall, "pearson_r": Rm.round(3).tolist(),
                       "spearman": np.corrcoef(np.apply_along_axis(rankdata, 0, Xall).T).round(3).tolist(),
                       "VIF_all7": dict(zip(nall, vif.round(2).tolist())),
                       "condition_number_all7": float(np.sqrt(ev.max() / ev.min())),
                       "VIF_paper_model_6": dict(zip(nall[:6], np.diag(np.linalg.inv(R6)).round(2).tolist()))}


def dR2(yv, base, add):
    if base is None:
        return r2(yv, add)[0]
    return r2(yv, np.column_stack([base, add]))[0] - r2(yv, base)[0]


def resid(x, B):
    X1 = np.column_stack([np.ones(len(x)), B]); return x - X1 @ np.linalg.lstsq(X1, x, rcond=None)[0]


def inc_test(nombre, base, add, Sadd, Madd):
    obs = dR2(y, base, add)
    out = {"dR2": obs, "r2_base": (r2(y, base)[0] if base is not None else 0.0)}
    out["p_rot_added"] = p1(obs, np.array([dR2(y, base, add[p]) for p in perms]))
    out["p_smash_added"] = p1(obs, np.array([dR2(y, base, s) for s in Sadd]))
    out["p_msr_added"] = p1(obs, np.array([dR2(y, base, s) for s in Madd]))
    if base is not None:
        ra = resid(add, base); f = OUT / f"smash_resid_{nombre}.npy"
        if (SURR_PREV / f.name).exists():
            f = SURR_PREV / f.name
        if f.exists():
            Sr = np.load(f).astype(float)
        else:
            Sr = smash(ra, D, 5000); np.save(f, Sr.astype(np.float32))
        out["p_smash_residualised_added"] = p1(obs, np.array([dR2(y, base, s) for s in Sr]))
        out["partial_r"] = float(np.corrcoef(resid(y, base), ra)[0, 1])
        Br = np.apply_along_axis(rankdata, 0, base.reshape(len(y), -1))
        out["partial_spearman"] = float(np.corrcoef(resid(rankdata(y), Br), resid(rankdata(add), Br))[0, 1])
    return out


B_oth = np.column_stack(others)
Hc, vH = pc1(np.column_stack([H[k] for k in EJES]), 0)
if A.spearman(Hc, g)[0] < 0: Hc = -Hc
res["incremental"] = {
    "stress_beyond_gradient (paper)": inc_test("st_g", g[:, None], st, SS, MS),
    "gradient_beyond_other_axes_PET (paper)": inc_test("g_oth", B_oth, g, SG, MG),
    "stress_beyond_all_axes_PET_gradient (new)": inc_test("st_all", np.column_stack([B_oth, g]), st, SS, MS),
    "stress_beyond_myelin_timescale_gradient (new)": inc_test("st_core", np.column_stack([H["MYELIN"], H["MEG_TIMESCALE"], g]), st, SS, MS),
    "stress_beyond_hierarchy_PC1 (new)": inc_test("st_hpc", Hc[:, None], st, SS, MS),
    "gradient_beyond_stress (new)": inc_test("g_st", st[:, None], g, SG, MG),
    "stress_single (new)": inc_test("st0", None, st, SS, MS),
    "gradient_single (new)": inc_test("g0", None, g, SG, MG)}
k1 = B_oth.shape[1] + 2
r_all = r2(y, np.column_stack([B_oth, g, st]))[0]
res["incremental"]["stress_beyond_all_axes_PET_gradient (new)"].update({"r2_full": r_all, "adj_r2_full": 1 - (1 - r_all) * 67 / (68 - k1 - 1)})
res["incremental"]["stress_beyond_hierarchy_PC1 (new)"].update({"hierarchy_pc1_variance": vH, "rho_hpc1_gradient": A.spearman(Hc, g)[0]})


def med(xx, mm, yy):
    a = np.polyfit(z(xx), z(mm), 1)[0]; _, bb = r2(z(yy), np.column_stack([z(mm), z(xx)])); return a * bb[1]


ind = med(g, st, y)
res["mediation_registered"] = {"indirect": ind, "p_spin": p2(ind, np.array([med(g[p], st, y) for p in perms])),
                               "p_smash_exposure": p2(ind, np.array([med(s, st, y) for s in SG])),
                               "p_smash_mediator": p2(ind, np.array([med(g, s, y) for s in SS])),
                               "p_msr_exposure": p2(ind, np.array([med(s, st, y) for s in MG]))}

cuts = np.arange(10, 55, 5)


def best_step(gg):
    lin = r2(y, gg)[0]
    return np.array([r2(y, np.column_stack([(gg <= np.percentile(gg, c)).astype(float), gg]))[0] - lin for c in cuts])


obs = best_step(g)
nr = np.array([best_step(g[p]) for p in perms[:5000]]); ns = np.array([best_step(s) for s in SG[:5000]])
res["step_cutpoints"] = {"cuts_pct": cuts.tolist(), "dR2_step_beyond_linear": obs.round(4).tolist(), "dR2_at_20": float(obs[2]),
                         "p_spin_at20_fixed": p1(obs[2], nr[:, 2]), "p_smash_at20_fixed": p1(obs[2], ns[:, 2]),
                         "p_spin_max_over_cuts": p1(obs[2], nr.max(1)), "p_smash_max_over_cuts": p1(obs[2], ns.max(1))}

# LEFT HEMISPHERE ONLY (34 regions; all six AHBA donors sampled the left hemisphere)
L = slice(0, 34)
gl, yl, sl, fl = g[L], y[L], st[L], FK[L]
SGL = surr("g_L", gl, DL); SYL = surr("y_L", yl, DL); SSL = surr("stress_L", sl, DL)
MGL = msr(gl, DL, NS, 13); MSL = msr(sl, DL, NS, 15)


def keyL(x, yv, Sx, Mx):
    r = A.spearman(x, yv)[0]
    return {"rho": r, "p_spin": p2(r, corr_null(rankdata(x), rankdata(yv)[permsL])),
            "p_smash_surr_x": p2(r, corr_null(rankdata(yv), rk_rows(Sx))), "p_msr_surr_x": p2(r, corr_null(rankdata(yv), rk_rows(Mx)))}


res["left_only"] = {"gradient_vs_mdd": keyL(gl, yl, SGL, MGL), "gradient_vs_stress": keyL(gl, sl, SGL, MGL),
                    "gradient_vs_FKBP5": keyL(gl, fl, SGL, MGL), "stress_vs_mdd": keyL(sl, yl, SSL, MSL)}
stL, _ = pc1(M[L][:, d["gi"]], 0)
res["left_only"]["stress_index_left_pc1_vs_full_r"] = float(np.corrcoef(stL, sl)[0, 1])


def dR2L(base, add):
    return r2(yl, np.column_stack([base, add]))[0] - r2(yl, base)[0]


for nm, BL in (("stress_beyond_gradient", gl[:, None]),
               ("stress_beyond_all_axes_PET", np.column_stack([H[k][L] for k in EJES] + [pet1[L]]))):
    o = dR2L(BL, sl)
    res["left_only"][nm] = {"dR2": o, "p_spin": p1(o, np.array([dR2L(BL, sl[p]) for p in permsL])),
                            "p_smash": p1(o, np.array([dR2L(BL, s) for s in SSL]))}

(OUT / "reanalisis_11.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k not in ("table1", "table2_fdr")}, indent=1, default=float))
