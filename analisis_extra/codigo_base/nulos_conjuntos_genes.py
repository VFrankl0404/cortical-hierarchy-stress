"""Project 11, final-submission analyses (15-Dec-2026), requested by the 14-Dec audit.

1. Gene-set nulls for the eight-gene stress index (Fulcher et al. 2021, Nat Commun 12:2669):
   a) random-gene null: 10,000 random sets of 8 genes from all AHBA genes; the index of each set is its PC1 (sign arbitrary,
      so |rho| with the gradient is compared);
   b) spatial-autocorrelation-matched null: each stress gene is replaced by a random gene from the same decile of Moran's I
      (inverse-distance weights, 68 regions), so the random sets are as smooth as the real one;
   c) as (b) and also matched for within-set co-expression (PC1 variance explained within +/-0.05 of the observed value);
   d) ensemble-based (spatial) null: |rho| of the observed index with 10,000 variogram-matched (BrainSMASH) surrogates of the
      gradient, reused read-only from the 17-Nov re-analysis (= p_SMASH reported in the paper) - reported for completeness;
   e) the same for FKBP5 alone: percentile of |rho(FKBP5, gradient)| among all genes and among Moran-matched genes.
   All tests are repeated in the left hemisphere (34 regions; primary analysis of the paper) using the whole-cortex PC1.
   The same nulls are applied to the index-MDD association.
2. Cell-composition check (audit): partial association of the stress index with the gradient and with adult MDD thinning
   controlling for PVALB (and for PVALB+SST+VIP), tested against 10,000 rotations and 10,000 variogram surrogates of the
   gradient (or of the MDD map) - the covariates stay fixed.
Outputs: ../salidas/nulos_conjuntos_genes.json and .log
Run with: python nulos_conjuntos_genes.py"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
from comun11 import A, OUT, SURR_PREV, cargar, corr_null, msr, p2, spin_perms_hemi  # noqa: E402
from analisis_11 import INDICE, pc1  # noqa: E402

t0 = time.time()
NSET = 10000
rng = np.random.default_rng(20261215)
d = cargar()
H, E, M, genes = d["H"], d["E"], d["M"].astype(np.float64), d["genes"]
g = H["GRADIENT1"]; y = E["MDD_GROSOR"]; st = d["estres"]
gi = d["gi"]
L = slice(0, 34)
D = A.distancias_euclideas()
perms = A.permutaciones_spin()
permsL = spin_perms_hemi(A.CENTS["L"], 10000, 99)  # same seed as the 17-Nov re-analysis
print("stress genes present:", [genes[i] for i in gi], "n genes total:", M.shape[1])

# --- gene filter: genes with finite values in all 68 regions
okg = np.isfinite(M).all(0)
Mg = M[:, okg]; gnames = [g_ for g_, k in zip(genes, okg) if k]
gi2 = [gnames.index(genes[i]) for i in gi]
print("genes with complete data:", Mg.shape[1])

# --- Moran's I per gene (inverse distance)
W = np.where(D > 0, 1.0 / np.where(D > 0, D, 1), 0.0)
Zc = Mg - Mg.mean(0)
moran = (len(W) / W.sum()) * np.einsum("ij,ij->j", Zc, W @ Zc) / np.einsum("ij,ij->j", Zc, Zc)
dec_edges = np.percentile(moran, np.arange(10, 100, 10))
dec = np.digitize(moran, dec_edges)
by_dec = {k: np.where(dec == k)[0] for k in np.unique(dec)}
moran_stress = {gnames[j]: float(moran[j]) for j in gi2}
print("Moran's I of stress genes:", {k: round(v, 3) for k, v in moran_stress.items()}, "median all genes:", round(float(np.median(moran)), 3))


def index_of(cols):
    X = Mg[:, cols]
    Z = (X - X.mean(0)) / X.std(0)
    u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    return u[:, 0] * s[0], float(s[0] ** 2 / (s ** 2).sum())


st_chk, var_obs = index_of(gi2)
assert abs(abs(np.corrcoef(st_chk, st)[0, 1]) - 1) < 1e-6
rg, rgL = rankdata(g), rankdata(g[L])
ry, ryL = rankdata(y), rankdata(y[L])


def rho(a, rb):
    return float(np.corrcoef(rankdata(a), rb)[0, 1])


obs = {"grad_whole": rho(st, rg), "grad_left": rho(st[L], rgL), "mdd_whole": rho(st, ry), "mdd_left": rho(st[L], ryL)}
print("observed:", {k: round(v, 3) for k, v in obs.items()}, "PC1 var", round(var_obs, 3))


def draw(kind):
    if kind == "random":
        return rng.choice(Mg.shape[1], size=len(gi2), replace=False)
    return np.array([rng.choice(by_dec[dec[j]]) for j in gi2])


nulls = {}
null_arrays = {}
for kind in ("random", "moran", "moran_coexpr"):
    vals = {k: [] for k in obs}; vars_ = []; tries = 0
    while len(vars_) < NSET:
        tries += 1
        cols = draw("random" if kind == "random" else "moran")
        if len(set(cols)) < len(cols) or set(cols) & set(gi2):
            continue
        idx, v = index_of(cols)
        if kind == "moran_coexpr" and abs(v - var_obs) > 0.05:
            if tries > 3_000_000:
                break
            continue
        vars_.append(v)
        vals["grad_whole"].append(rho(idx, rg)); vals["grad_left"].append(rho(idx[L], rgL))
        vals["mdd_whole"].append(rho(idx, ry)); vals["mdd_left"].append(rho(idx[L], ryL))
    out = {"n_sets": len(vars_), "draws": tries, "median_pc1_var": float(np.median(vars_))}
    for k in obs:
        a = np.abs(np.array(vals[k]))
        out[k] = {"p_abs": float((1 + np.sum(a >= abs(obs[k]))) / (1 + len(a))), "null_median_abs": float(np.median(a)),
                  "null_95pct_abs": float(np.percentile(a, 95)), "percentile_of_obs": float(100 * np.mean(a < abs(obs[k])))}
    nulls[kind] = out
    for k in obs:
        null_arrays[f"{kind}__{k}"] = np.array(vals[k], dtype=np.float32)
    print(kind, json.dumps(out), f"{time.time() - t0:.0f}s", flush=True)

# --- (d) ensemble/spatial null (reuse read-only BrainSMASH surrogates of the gradient)
SG = np.load(SURR_PREV / "smash_g.npy").astype(np.float64)
SGL = np.load(SURR_PREV / "smash_g_L.npy").astype(np.float64)
RSG = np.apply_along_axis(rankdata, 1, SG); RSGL = np.apply_along_axis(rankdata, 1, SGL)
ens = {"grad_whole_p_smash": p2(obs["grad_whole"], corr_null(rankdata(st), RSG)),
       "grad_left_p_smash": p2(obs["grad_left"], corr_null(rankdata(st[L]), RSGL))}
nulls["ensemble_spatial"] = ens

# --- (e) FKBP5 alone
jf = gnames.index("FKBP5")
rho_all = np.array([np.corrcoef(rankdata(Mg[:, j]), rg)[0, 1] for j in range(Mg.shape[1])])
rho_allL = np.array([np.corrcoef(rankdata(Mg[L, j]), rgL)[0, 1] for j in range(Mg.shape[1])])
same = by_dec[dec[jf]]
fk = {"rho_whole": float(rho_all[jf]), "rho_left": float(rho_allL[jf]),
      "pct_genes_abs_ge_whole": float(np.mean(np.abs(rho_all) >= abs(rho_all[jf])) * 100),
      "pct_genes_abs_ge_left": float(np.mean(np.abs(rho_allL) >= abs(rho_allL[jf])) * 100),
      "pct_moran_matched_abs_ge_whole": float(np.mean(np.abs(rho_all[same]) >= abs(rho_all[jf])) * 100),
      "pct_moran_matched_abs_ge_left": float(np.mean(np.abs(rho_allL[same]) >= abs(rho_allL[jf])) * 100),
      "moran_FKBP5": float(moran[jf]), "n_moran_decile": int(len(same)),
      "pct_all_genes_abs_rho_ge_0.5_whole": float(np.mean(np.abs(rho_all) >= 0.5) * 100)}
nulls["FKBP5_single_gene"] = fk
print("FKBP5", json.dumps(fk), flush=True)

# --- 2. cell-composition check
PV = Mg[:, gnames.index("PVALB")]; SS_ = Mg[:, gnames.index("SST")]; VI = Mg[:, gnames.index("VIP")]


def resid(v, B):
    X1 = np.column_stack([np.ones(len(v)), B])
    return v - X1 @ np.linalg.lstsq(X1, v, rcond=None)[0]


def partial_rank(a, b, B):
    """Spearman partial correlation (Pearson on rank residuals)."""
    Br = np.column_stack([rankdata(c) for c in np.atleast_2d(B.T if B.ndim > 1 else B[None, :])])
    return float(np.corrcoef(resid(rankdata(a), Br), resid(rankdata(b), Br))[0, 1])


def partial_tests(a, b, covs, perm_set, surr_b, sl=slice(None)):
    a, b, covs = a[sl], b[sl], covs[sl]
    obs_ = partial_rank(a, b, covs)
    nr = np.array([partial_rank(a, b[p], covs) for p in perm_set])
    ns = np.array([partial_rank(a, s, covs) for s in surr_b])
    return {"partial_rho": obs_, "p_spin": p2(obs_, nr), "p_smash": p2(obs_, ns)}


SY = np.load(SURR_PREV / "smash_y.npy").astype(np.float64)
SYL = np.load(SURR_PREV / "smash_y_L.npy").astype(np.float64)
NP = 5000
cell = {"rho_index_PVALB_whole": float(np.corrcoef(rankdata(st), rankdata(PV))[0, 1]),
        "rho_index_PVALB_left": float(np.corrcoef(rankdata(st[L]), rankdata(PV[L]))[0, 1]),
        "rho_PVALB_gradient_left": float(np.corrcoef(rankdata(PV[L]), rgL)[0, 1]),
        "rho_PVALB_mdd_whole": float(np.corrcoef(rankdata(PV), ry)[0, 1]),
        "rho_PVALB_mdd_left": float(np.corrcoef(rankdata(PV[L]), ryL)[0, 1])}
C1 = PV[:, None]; C3 = np.column_stack([PV, SS_, VI])
cell["index_gradient_given_PVALB_whole"] = partial_tests(st, g, C1, perms[:NP], SG[:NP])
# left hemisphere: permutations/surrogates are 34-long
aL, gL, C1L, C3L = st[L], g[L], C1[L], C3[L]
cell["index_gradient_given_PVALB_left"] = partial_tests(aL, gL, C1L, permsL[:NP], SGL[:NP])
cell["index_gradient_given_3markers_whole"] = partial_tests(st, g, C3, perms[:NP], SG[:NP])
cell["index_gradient_given_3markers_left"] = partial_tests(aL, gL, C3L, permsL[:NP], SGL[:NP])
cell["index_mdd_given_PVALB_whole"] = partial_tests(st, y, C1, perms[:NP], SY[:NP])
cell["index_mdd_given_PVALB_left"] = partial_tests(aL, y[L], C1L, permsL[:NP], SYL[:NP])
cell["FKBP5_gradient_given_PVALB_left"] = partial_tests(Mg[L, jf], gL, C1L, permsL[:NP], SGL[:NP])
cell["PVALB_gradient_given_index_left"] = partial_tests(PV[L], gL, aL[:, None], permsL[:NP], SGL[:NP])
cell["mdd_gradient_given_PVALB_left"] = partial_tests(y[L], gL, C1L, permsL[:NP], SGL[:NP])
nulls["cell_composition"] = cell
print("cell", json.dumps(cell), flush=True)

res = {"observed": obs, "pc1_variance_observed": var_obs, "moran_stress_genes": moran_stress,
       "moran_median_all_genes": float(np.median(moran)), "n_genes": int(Mg.shape[1]), "nulls": nulls,
       "seconds": time.time() - t0}
np.savez_compressed(OUT / "nulos_conjuntos_genes_distribuciones.npz", **null_arrays, rho_all_genes_whole=rho_all.astype(np.float32), rho_all_genes_left=rho_allL.astype(np.float32), moran=moran.astype(np.float32), moran_decile=dec, FKBP5_index=jf)
(OUT / "nulos_conjuntos_genes.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("DONE", f"{time.time() - t0:.0f}s")
