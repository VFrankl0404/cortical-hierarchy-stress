"""Project 11 — Cortical hierarchy and regional vulnerability to stress and depression. Reproduces tables and figures of 11_extended_results.docx."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent / "comun"))
import analisis as A  # noqa: E402

FIG = AQUI.parent / "salidas"  # COPY: not used for writing here
OUT = AQUI.parent / "salidas"
GENES = ["NR3C1", "NR3C2", "FKBP5", "CRHR1", "SGK1", "TSC22D3", "HSD11B1", "PVALB", "SST", "VIP"]
INDICE = ["NR3C1", "NR3C2", "FKBP5", "SGK1", "TSC22D3", "HSD11B1", "CRHR1", "CRHR2", "CRHBP"]
EJES = {"GRADIENT1": "Principal functional gradient", "MYELIN": "T1w/T2w myelin", "EVO_EXPANSION": "Evolutionary expansion",
        "DEV_EXPANSION": "Developmental expansion", "MEG_TIMESCALE": "MEG intrinsic timescale"}
TRASTORNOS = {"MDD_GROSOR": "MDD adults", "MDDREC_GROSOR": "MDD recurrent", "MDDADOL_GROSOR": "MDD adolescents",
              "BD_GROSOR": "BD", "SCZ_GROSOR": "SCZ", "TOC_GROSOR": "OCD"}


def z(v):
    return (v - np.nanmean(v)) / np.nanstd(v)


def pc1(Mat, ref):
    Z = (Mat - Mat.mean(0)) / Mat.std(0)
    u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    v = u[:, 0] * s[0]
    return (v if np.corrcoef(v, Mat[:, ref])[0, 1] > 0 else -v), float(s[0] ** 2 / (s ** 2).sum())


def r2(y, X):
    X1 = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X1, y, rcond=None)[0]
    return float(1 - np.sum((y - X1 @ b) ** 2) / np.sum((y - y.mean()) ** 2)), b


def main():
    perms = A.permutaciones_spin()
    H = {k: A.vector(v) for k, v in A.tabla(AQUI / "salidas" / "11_hierarchy_dk.csv").items()}
    # orientation: high values = transmodal (gradient anticorrelates with myelin)
    if A.spearman(H["GRADIENT1"], H["MYELIN"])[0] > 0:
        H["GRADIENT1"] = -H["GRADIENT1"]
    g = H["GRADIENT1"]
    E, PET = A.enigma(), A.pet()
    genes, M, Mdon, donantes = A.ahba()
    gi = [genes.index(x) for x in INDICE if x in genes]
    estres, var_idx = pc1(M[:, gi], 0)
    pet_mat = np.column_stack([z(v) for v in PET.values()])
    pet_pc1, var_pet = pc1(pet_mat, 0)
    if A.spearman(pet_pc1, g)[0] < 0:
        pet_pc1 = -pet_pc1
    # 1) biology along the gradient
    biol = {**{x: M[:, genes.index(x)] for x in GENES if x in genes}, "Stress-gene index (PC1)": estres,
            "PET receptor PC1": pet_pc1, **{f"PET {k}": v for k, v in PET.items()},
            **{EJES[k]: H[k] for k in EJES if k != "GRADIENT1"}}
    t1 = []
    for k, v in biol.items():
        r, p, n = A.p_spin(g, v, perms); t1.append({"map": k, "rho_gradient": r, "p_spin": p})
    for t, q in zip(t1, A.fdr([t["p_spin"] for t in t1])):
        t["q_spin"] = float(q)
    for t in t1:
        if t["map"] in ("Stress-gene index (PC1)", "NR3C1", "FKBP5", "NR3C2", "CRHR1", "PET receptor PC1"):
            t["p_smash"] = A.p_smash(g, biol[t["map"]])
    # 2) disorders along hierarchy axes
    t2 = []
    for d, nombre in TRASTORNOS.items():
        fila = {"disorder": nombre}
        for k in EJES:
            r, p, _ = A.p_spin(E[d], H[k], perms); fila[f"rho_{k}"], fila[f"p_{k}"] = r, p
        fila["p_smash_GRADIENT1"] = A.p_smash(E[d], g) if d in ("MDD_GROSOR", "MDDREC_GROSOR", "MDDADOL_GROSOR") else None
        t2.append(fila)
    y = E["MDD_GROSOR"]
    # gradient bins (quintiles) for the profile figure
    cortes = np.nanpercentile(g, [20, 40, 60, 80]); b = np.digitize(g, cortes)
    perfil = [{"bin": int(i + 1), "mean_d": float(np.nanmean(y[b == i])), "sem": float(np.nanstd(y[b == i]) / np.sqrt((b == i).sum())),
               "mean_stress_index": float(np.mean(z(estres)[b == i]))} for i in range(5)]
    # 3) spatial mediation: stress index -> gradient-independent? a = g~stress, b = y~g|stress, indirect a*b vs spin null
    ok = np.isfinite(y) & np.isfinite(g)
    def efectos(xx, mm, yy):
        a = np.polyfit(z(xx), z(mm), 1)[0]
        _, bb = r2(z(yy), np.column_stack([z(mm), z(xx)]))
        return a * bb[1], bb[2], a, bb[1]
    ind, dirc, a_, b_ = efectos(estres[ok], g[ok], y[ok])
    tot = np.polyfit(z(estres[ok]), z(y[ok]), 1)[0]
    nul = np.array([efectos(estres[pm][ok], g[ok], y[ok])[0] for pm in perms[:10000]])
    med = {"a_stress_to_gradient": float(a_), "b_gradient_to_mdd": float(b_), "indirect": float(ind), "direct": float(dirc), "total": float(tot),
           "proportion_mediated": float(ind / tot) if tot else None, "p_spin_indirect": float((1 + np.sum(np.abs(nul) >= abs(ind))) / (1 + len(nul)))}
    # 4) model comparison: R2 of each axis, and Delta R2 of gradient over the other axes, spin null on Delta R2
    comp = {}
    for k in EJES:
        rr, _ = r2(y[ok], H[k][ok]); comp[EJES[k]] = rr
    comp["Stress-gene index"] = r2(y[ok], estres[ok])[0]; comp["PET receptor PC1"] = r2(y[ok], pet_pc1[ok])[0]
    otros = np.column_stack([H[k] for k in EJES if k != "GRADIENT1"] + [pet_pc1])[ok]
    r_base, _ = r2(y[ok], otros); r_full, _ = r2(y[ok], np.column_stack([otros, g[ok]]))
    nul_d = np.array([r2(y[ok], np.column_stack([otros, g[pm][ok]]))[0] - r_base for pm in perms[:5000]])
    r_g, _ = r2(y[ok], g[ok]); r_gs, _ = r2(y[ok], np.column_stack([g[ok], estres[ok]]))
    nul_s = np.array([r2(y[ok], np.column_stack([g[ok], estres[pm][ok]]))[0] - r_g for pm in perms[:5000]])
    modelos = {"r2_single": comp, "r2_other_axes": r_base, "r2_other_axes_plus_gradient": r_full, "delta_r2_gradient": r_full - r_base,
               "p_spin_delta_gradient": float((1 + np.sum(nul_d >= r_full - r_base)) / (1 + len(nul_d))),
               "r2_gradient": r_g, "r2_gradient_plus_stress": r_gs, "delta_r2_stress": r_gs - r_g,
               "p_spin_delta_stress": float((1 + np.sum(nul_s >= r_gs - r_g)) / (1 + len(nul_s)))}
    # 5) leave-one-donor-out for the stress index along the gradient
    lodo = {}
    for i, d in enumerate(donantes):
        keep = [j for j in range(len(donantes)) if j != i]
        Md = np.nanmean(np.stack([Mdon[j] for j in keep]), 0)[: len(A.REGIONES)]
        okd = np.isfinite(Md[:, gi]).all(1)
        e_d = np.full(len(A.REGIONES), np.nan); e_d[okd] = pc1(Md[okd][:, gi], 0)[0]
        lodo[str(d)] = A.spearman(g, e_d)[0]
    res = {"gradient_vs_biology": t1, "disorders_vs_axes": t2, "profile": perfil, "mediation": med, "models": modelos,
           "lodo_stress_gradient": lodo, "stress_index_variance": var_idx, "pet_pc1_variance": var_pet,
           "mdd_vs_gradient": dict(zip(("rho", "p_spin", "n"), A.p_spin(y, g, perms)))}
    res["mdd_vs_gradient"]["p_smash"] = A.p_smash(y, g)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A.figura_cortex(z(g), "Principal functional gradient (high = transmodal)", FIG / "fig1_gradient")
    A.figura_cortex(z(estres), "Stress-gene index (AHBA, PC1)", FIG / "fig2_stress_index")
    st = next(t for t in t1 if t["map"] == "Stress-gene index (PC1)")
    A.figura_dispersion(g, estres, "Principal gradient (sensorimotor → transmodal)", "Stress-gene index", "Stress genes along the hierarchy",
                        FIG / "fig3_scatter_stress", f"ρ = {st['rho_gradient']:.2f}; p_spin = {st['p_spin']:.4f}")
    mg = res["mdd_vs_gradient"]
    A.figura_dispersion(g, y, "Principal gradient (sensorimotor → transmodal)", "Cohen's d (thickness, adult MDD)", "Depression along the hierarchy",
                        FIG / "fig4_scatter_mdd", f"ρ = {mg['rho']:.2f}; p_spin = {mg['p_spin']:.4f}")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.errorbar([p["bin"] for p in perfil], [p["mean_d"] for p in perfil], yerr=[p["sem"] for p in perfil], fmt="o-", color="#2b5d8a", capsize=3)
    ax.axhline(0, color="grey", lw=0.6); ax.set_xticks(range(1, 6)); ax.set_xticklabels(["1\nsensorimotor", "2", "3", "4", "5\ntransmodal"])
    ax.set_xlabel("Gradient quintile"); ax.set_ylabel("Mean Cohen's d (adult MDD)"); ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIG / "fig5_profile.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG / "fig5_profile.svg", bbox_inches="tight"); plt.close(fig)
    A.figura_barras([t["map"] for t in t1], [t["rho_gradient"] for t in t1], [t["q_spin"] < 0.05 for t in t1],
                    "Correlation with the principal gradient", FIG / "fig6_biology_gradient")
    (OUT / "11_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for nombre, filas in (("11_gradient_vs_biology.csv", t1), ("11_disorders_vs_axes.csv", t2)):
        with open(OUT / nombre, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    for t in t1:
        print(t["map"], round(t["rho_gradient"], 3), t["p_spin"], round(t["q_spin"], 3), t.get("p_smash"))
    for t in t2:
        print(t["disorder"], {k: round(t[f"rho_{k}"], 2) for k in EJES}, {k: round(t[f"p_{k}"], 4) for k in EJES}, t["p_smash_GRADIENT1"])
    print(perfil); print(med); print(modelos); print(lodo); print(mg)


if __name__ == "__main__":
    main()
