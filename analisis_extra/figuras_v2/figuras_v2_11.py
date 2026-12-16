"""Article 11 (Cerebral Cortex), figures v2 (16 Dec 2026). Priorities P1/P2 of the figure review.
Uses the data and the saved statistics of the final submission (no new analysis; null distributions shown in Fig. 4C and Fig. S2 are
re-drawn with the same functions, seeds and cached surrogates as analisis_principal.py and are checked against the saved p values).
Run with the brainrender venv:  python figuras_v2_11.py [1 2 3 4 5 S1 S2 S3]
Output: ../../figuras/ (PNG 300 ppi, vector PDF, TIFF RGB 600 ppi, TIFF CMYK)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from scipy.stats import rankdata, gaussian_kde, t as tdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "codigo_base"))
import figuras_final as FF  # noqa: E402  (loads the data once; defines g, st, y, PV, J, T1, T2, N, Z, helpers)
import comun11 as C  # noqa: E402

A = C.A
FIG = HERE.parents[1] / "figuras"; FIG.mkdir(exist_ok=True)
SAL = HERE.parent / "salidas"
SALN = HERE.parent / "revision_estadistica_nov" / "salidas"
MM, W = FF.MM, FF.W
OI, f, fp, zs = FF.OI, FF.f, FF.fp, FF.zs
g, st, y, PV, M, genes, J, T1, T2, N, Z = FF.g, FF.st, FF.y, FF.PV, FF.M, FF.genes, FF.J, FF.T1, FF.T2, FF.N, FF.Z
L = slice(0, 34)
MINUS = "−"
plt.rcParams.update(FF.plt.rcParams)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "pdf.fonttype": 42})
QCOL = [plt.cm.viridis(v) for v in np.linspace(0.02, 0.92, 5)]  # quintile colours (1 = sensorimotor ... 5 = transmodal)
SEQ = ["#FFFFFF", "#9ECAE1", "#3182BD", "#08306B"]  # fill by number of nulls passed (0-3)
gz, stz, pvz = zs(g), zs(st), zs(PV)
cortes = np.nanpercentile(g, [20, 40, 60, 80]); QB = np.digitize(g, cortes)  # quintile index 0..4 over the 68 regions


def save(fig, name):
    from PIL import Image, ImageCms
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", facecolor="white")
    tmp = FIG / f"_{name}_tmp.png"
    fig.savefig(tmp, dpi=600, facecolor="white")
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    im.save(FIG / f"{name}.tif", compression="tiff_lzw", dpi=(600, 600))
    cmyk = ImageCms.getOpenProfile(r"C:\Windows\System32\spool\drivers\color\USWebCoatedSWOP.icc")
    ImageCms.profileToProfile(im, ImageCms.createProfile("sRGB"), cmyk, outputMode="CMYK").save(
        FIG / f"{name}_CMYK.tif", compression="tiff_lzw", dpi=(600, 600))
    im.close(); tmp.unlink()
    print("saved", name, flush=True)


def tag(fig, x, yy, s):
    fig.text(x, yy, s, fontsize=10, fontweight="bold", va="top")


# ------------------------------------------------------------------------------------------------ nulls (re-drawn, checked)
_NUL = {}


def nulls():
    """Null distributions of the Spearman rho (gradient vs adult MDD d), as in analisis_principal.py (same seeds/surrogates)."""
    if _NUL:
        return _NUL
    NS = 10000
    D = A.distancias_euclideas(); perms = A.permutaciones_spin()
    CL = A.CENTS["L"]; DL = D[:34, :34]; permsL = C.spin_perms_hemi(CL, NS, 99)
    rk = lambda S: np.apply_along_axis(rankdata, 1, S)  # noqa: E731
    SG = rk(np.load(C.SURR_PREV / "smash_g.npy").astype(float)); SY = rk(np.load(C.SURR_PREV / "smash_y.npy").astype(float))
    SGL = rk(np.load(C.SURR_PREV / "smash_g_L.npy").astype(float))
    MG = rk(C.msr(g, D, NS, 3)); MGL = rk(C.msr(g[L], DL, NS, 13))
    rg, ry, rgL, ryL = rankdata(g), rankdata(y), rankdata(g[L]), rankdata(y[L])
    r68 = A.spearman(g, y)[0]; rL = A.spearman(g[L], y[L])[0]
    rows = [
        ("Whole cortex (68 regions; protocol analysis)", "Rotation", r68, C.corr_null(ry, rg[perms])),
        ("", "Variogram, gradient surrogates", r68, C.corr_null(ry, SG)),
        ("", "Variogram, MDD-map surrogates", r68, C.corr_null(rg, SY)),
        ("", "Moran, gradient surrogates", r68, C.corr_null(ry, MG)),
        ("Left hemisphere (34 regions; post hoc)", "Rotation", rL, C.corr_null(rgL, ryL[permsL])),
        ("", "Variogram, gradient surrogates", rL, C.corr_null(ryL, SGL)),
        ("", "Moran, gradient surrogates", rL, C.corr_null(ryL, MGL)),
    ]
    out = []
    for grp, nm, r, nul in rows:
        out.append((grp, nm, r, nul, C.p2(r, nul)))
    # check against the saved statistics
    wc, lo = J["key_associations"]["gradient_vs_mdd"], J["left_only"]["gradient_vs_mdd"]
    t2 = T2[(T2.disorder == "MDD adults") & (T2.axis == "Principal functional gradient")].iloc[0]
    exp = [t2["p_spin"], wc["p_smash_surr_x"], wc["p_smash_surr_y"], wc["p_msr_surr_x"], lo["p_spin"], lo["p_smash_surr_x"], lo["p_msr_surr_x"]]
    for (_, nm, _, _, p), e in zip(out, exp):
        assert abs(p - e) < 1e-9, (nm, p, e)
    _NUL["rows"] = out
    return _NUL


# ------------------------------------------------------------------------------------------------ Figure 1
def fig1():
    import nibabel as nib
    from nilearn import datasets, plotting
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    LIM = 2.5
    mapas = [("A", "Principal functional gradient (z; high = transmodal)", gz, LIM, "z"),
             ("B", "Adult MDD, cortical thickness (Cohen's d; negative = thinner)", y, float(np.nanmax(np.abs(y))), "d"),
             ("C", "Stress-gene index (z; PC1 of eight genes, Allen Human Brain Atlas)", stz, LIM, "z"),
             ("D", "PVALB expression (z; parvalbumin interneuron marker)", pvz, LIM, "z")]
    vistas = [("L", "left", "lateral"), ("L", "left", "medial"), ("R", "right", "lateral"), ("R", "right", "medial")]
    ant_left = {("L", "lateral"): True, ("L", "medial"): False, ("R", "lateral"): False, ("R", "medial"): True}  # anterior at the left edge?
    fig = plt.figure(figsize=(W * MM, 168 * MM))
    pitch, h = 0.228, 0.168
    y0 = 0.745
    for k, (lado, hm, vista) in enumerate(vistas):  # view labels above row A + anterior/posterior marks
        xc = k * 0.212 + 0.106
        fig.text(xc, 0.968, f"{'Left' if lado == 'L' else 'Right'} {vista}", fontsize=8, ha="center", fontweight="bold")
        a_l = ant_left[(lado, vista)]
        fig.text(xc - 0.085, 0.948, "A" if a_l else "P", fontsize=8, ha="center", color="0.25")
        fig.text(xc + 0.085, 0.948, "P" if a_l else "A", fontsize=8, ha="center", color="0.25")
        fig.add_artist(plt.Line2D([xc - 0.07, xc + 0.07], [0.9545, 0.9545], color="0.25", lw=0.6))
    q1 = QB == 0
    for i, (lab, tit, v, vlim, un) in enumerate(mapas):
        top = y0 - i * pitch
        for k, (lado, hm, vista) in enumerate(vistas):
            ax = fig.add_axes([0.0 + k * 0.212, top, 0.212, h], projection="3d")
            lab_, _, nn = nib.freesurfer.read_annot(A.ATLAS / "freesurfer_icbm152" / "fsaverage_label" / f"{'lh' if lado == 'L' else 'rh'}.aparc.annot")
            lab_ = lab_[:10242]
            dato = np.full(lab_.shape, np.nan); roi = np.zeros(lab_.shape, int)
            for j, nombre in enumerate(nn):
                r = f"{nombre.decode()}_{lado}"
                if r in A.REGIONES:
                    ix = A.REGIONES.index(r); dato[lab_ == j] = v[ix]; roi[lab_ == j] = int(q1[ix])
            plotting.plot_surf_stat_map(fs[f"infl_{hm}"], dato, hemi=hm, view=vista, bg_map=fs[f"sulc_{hm}"], cmap="RdBu_r", vmax=vlim,
                                        symmetric_cbar=True, colorbar=False, axes=ax, figure=fig)
            try:
                plotting.plot_surf_contours(fs[f"infl_{hm}"], roi, hemi=hm, view=vista, levels=[1], colors=["black"], axes=ax, figure=fig)
            except Exception as e:  # keep going without the contour, but say so
                print("contour failed:", e)
        cax = fig.add_axes([0.885, top + 0.03, 0.014, 0.105])
        sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-vlim, vlim))
        cb = fig.colorbar(sm, cax=cax); cb.ax.tick_params(labelsize=8, length=2)
        if un == "d":
            cb.set_ticks([-0.1, 0, 0.1]); cb.set_ticklabels([MINUS + "0.1", "0", "0.1"])
        else:
            cb.set_ticks([-2, 0, 2]); cb.set_ticklabels([MINUS + "2", "0", "2"])
        fig.text(0.885 + 0.007, top + 0.15, un, fontsize=8, ha="center", style="italic" if un == "d" else "normal")
        tag(fig, 0.005, top + h + 0.012, lab)
        fig.text(0.04, top + h + 0.0, tit, fontsize=8, va="top")
    fig.text(0.5, 0.004, "Black outline: the 13 or 14 most sensorimotor regions (gradient quintile 1). z-scores share one scale (±2.5) in A, C and D. "
             "A, anterior; P, posterior.", fontsize=8, ha="center", va="bottom", wrap=True)
    save(fig, "Figure1")


# ------------------------------------------------------------------------------------------------ Figure 2
def boot_ci(x, yv, B=2000, seed=7):
    rng = np.random.default_rng(seed); n = len(x); out = np.empty(B)
    for b in range(B):
        ix = rng.integers(0, n, n)
        a, c = rankdata(x[ix]), rankdata(yv[ix])
        out[b] = np.corrcoef(a, c)[0, 1] if a.std() > 0 and c.std() > 0 else np.nan
    return np.nanpercentile(out, [2.5, 97.5])


def map_vectors():
    d = FF.D
    H, PET = d["H"], d["PET"]
    gi = FF.C.INDICE
    biol = {**{x: M[:, genes.index(x)] for x in FF.C.GENES if x in genes}, "Stress-gene index (PC1)": st, "PET receptor PC1": d["pet_pc1"],
            **{f"PET {k}": v for k, v in PET.items()}, **{FF.C.EJES[k]: H[k] for k in FF.C.EJES if k != "GRADIENT1"}}
    return biol


GROUPS = [("Hierarchy markers", ["MEG intrinsic timescale", "T1w/T2w myelin", "Evolutionary expansion", "Developmental expansion"]),
          ("Stress-pathway genes", ["Stress-gene index (PC1)", "FKBP5", "HSD11B1", "NR3C1", "NR3C2", "TSC22D3", "SGK1"]),
          ("Interneuron markers", ["PVALB", "SST", "VIP"]),
          ("PET receptor maps", ["PET receptor PC1", "PET 5HT1A", "PET 5HT1B", "PET 5HT2A", "PET 5HT4", "PET 5HT6", "PET 5HTT",
                                                  "PET D1", "PET D2", "PET DAT", "PET FDOPA", "PET NET", "PET GABAA", "PET NMDA", "PET MGLUR5",
                                                  "PET CB1", "PET MOR", "PET H3", "PET A4B2", "PET M1", "PET VACHT"])]


def pretty(m):
    return (m.replace("Stress-gene index (PC1)", "Stress-gene index").replace("PET 5HT", "5-HT").replace("PET ", "")
            .replace("MEG intrinsic timescale", "MEG timescale").replace("Evolutionary expansion", "Evolutionary exp.")
            .replace("Developmental expansion", "Developmental exp.").replace("T1w/T2w myelin", "Myelin (T1w/T2w)"))


def fig2():
    lo = J["left_only"]["gradient_vs_stress"]; wc = J["key_associations"]["gradient_vs_stress"]
    fig = plt.figure(figsize=(W * MM, 178 * MM))
    a1 = fig.add_axes([0.095, 0.545, 0.33, 0.30])
    a1.scatter(gz[34:], stz[34:], s=11, facecolor="white", edgecolor=OI["grey"], lw=0.6, label="Right hemisphere")
    a1.scatter(gz[L], stz[L], s=12, color=OI["blue"], edgecolor="white", lw=0.3, label="Left hemisphere (34)")
    b = np.polyfit(gz[L], stz[L], 1); xs = np.linspace(gz.min(), gz.max(), 10)
    a1.plot(xs, np.polyval(b, xs), color="0.55", lw=1.0, ls=(0, (4, 3)))
    a1.set_xlabel("Principal gradient (z)\nsensorimotor → transmodal"); a1.set_ylabel("Stress-gene index (z of PC1)")
    a1.spines[["top", "right"]].set_visible(False)
    a1.set_xticks([-2, -1, 0, 1, 2]); a1.set_xticklabels([MINUS + "2", MINUS + "1", "0", "1", "2"])
    a1.set_yticks([-2, 0, 2]); a1.set_yticklabels([MINUS + "2", "0", "2"])
    a1.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.5, borderaxespad=0.1)
    a1.text(-0.2, 1.17, f"Left (34): ρ = {f(lo['rho'])}; p(spin) {fp(lo['p_spin'])};\np(SMASH) {fp(lo['p_smash_surr_x'])}; p(Moran) {fp(lo['p_msr_surr_x'])}\n"
            f"Whole cortex (68): ρ = {f(wc['rho'])}; p(spin) {fp(wc['p_spin_rot_y'])}", transform=a1.transAxes, va="bottom", ha="left", fontsize=8)
    fig.text(0.01, 0.43, "Dashed grey line: fit to the left hemisphere, shown\nfor orientation only; it is not robust to the SMASH\nand Moran nulls and the pattern is not specific (Fig. 3).",
             va="top", ha="left", fontsize=8, color="0.25")
    # B: forest by family
    biol = map_vectors(); perms = A.permutaciones_spin(); rg = rankdata(g)
    T = T1.set_index("map")
    a2 = fig.add_axes([0.715, 0.065, 0.265, 0.865])
    ypos, labels, ycur = [], [], 0.0
    heads = []
    for gi_, (gname, members) in enumerate(GROUPS):
        heads.append((ycur, gname)); ycur += 1.0
        for m in members:
            v = biol[m]; r = T.loc[m, "rho"]
            nul = C.corr_null(rg, rankdata(v)[perms])
            lo_n, hi_n = np.percentile(nul, [2.5, 97.5])
            ci = boot_ci(g, v)
            k = sum(int(T.loc[m, c] < 0.05) for c in ("p_spin", "p_smash", "p_msr"))
            a2.plot([lo_n, hi_n], [ycur, ycur], color="#D9D9D9", lw=5.0, solid_capstyle="butt", zorder=1)
            a2.plot(ci, [ycur, ycur], color="k", lw=0.8, zorder=2)
            a2.scatter([r], [ycur], s=26, facecolor=SEQ[k], edgecolor="k", lw=0.7, zorder=3)
            ypos.append(ycur); labels.append(pretty(m)); ycur += 1.0
        ycur += 0.6
    a2.set_ylim(ycur - 0.2, -1.0)
    a2.set_yticks(ypos); a2.set_yticklabels(labels, fontsize=8)
    for yh, name in heads:
        a2.text(-1.0, yh, name, fontsize=8, fontweight="bold", ha="left", va="center", transform=a2.get_yaxis_transform() if False else a2.transData)
    a2.set_xlim(-1.0, 1.0); a2.axvline(0, color="k", lw=0.5); a2.set_xlabel("Spearman ρ with the gradient")
    a2.spines[["top", "right"]].set_visible(False); a2.tick_params(axis="y", length=2)
    lg = [Line2D([], [], marker="o", ls="", mfc=SEQ[0], mec="k", ms=5, label="p ≥ 0.05 under all three nulls"),
          Line2D([], [], marker="o", ls="", mfc=SEQ[1], mec="k", ms=5, label="p < 0.05 under one null"),
          Line2D([], [], marker="o", ls="", mfc=SEQ[2], mec="k", ms=5, label="p < 0.05 under two nulls"),
          Line2D([], [], marker="o", ls="", mfc=SEQ[3], mec="k", ms=5, label="p < 0.05 under all three nulls"),
          Line2D([], [], color="#D9D9D9", lw=5, label="95% range of the rotation null"),
          Line2D([], [], color="k", lw=0.8, label="95% bootstrap CI of ρ over regions")]
    fig.legend(handles=lg, loc="lower left", bbox_to_anchor=(0.01, 0.17), frameon=False, title="Panel B", title_fontsize=8, alignment="left",
               handletextpad=0.4, labelspacing=0.35)
    fig.text(0.01, 0.145, "Nulls: rotation, variogram (SMASH), Moran. The rotation\nnull gave about 17% false positives at α = 0.05 (Table\nS2): only dark symbols are robust. Allen expression\nwas mirrored across hemispheres (effective n ≤ 34).\nThe bootstrap CI treats the 68 regions as independent.",
             fontsize=8, va="top", color="0.25")
    tag(fig, 0.005, 0.985, "A"); tag(fig, 0.60, 0.985, "B")
    a2.text(-0.9, -0.0, "", fontsize=8)
    save(fig, "Figure2")


# ------------------------------------------------------------------------------------------------ Figure 3 (retouched)
def fig3():
    fig, ax = plt.subplots(1, 3, figsize=(W * MM, 100 * MM))
    obs = N["observed"]
    cols = {"random": OI["grey"], "moran": OI["sky"], "moran_coexpr": OI["orange"]}
    labs = {"random": "Random", "moran": "Moran-matched", "moran_coexpr": "Moran + co-expr."}
    for a, k, tit in ((ax[0], "grad_left", "Index vs gradient (left)"), (ax[1], "mdd_left", "Index vs adult MDD (left)")):
        bins = np.linspace(0, 1, 41)
        for kind in ("random", "moran", "moran_coexpr"):
            a.hist(np.abs(Z[f"{kind}__{k}"]), bins=bins, histtype="step", lw=1.1, color=cols[kind], density=True,
                   label=f"{labs[kind]} (p = {N['nulls'][kind][k]['p_abs']:.3f})")
        a.axvline(abs(obs[k]), color=OI["verm"], lw=1.3, ls="--", label=f"Observed |ρ| = {abs(obs[k]):.2f}")
        a.set_xlabel("|ρ| of random\neight-gene indices"); a.set_ylabel("Density"); a.set_xlim(0, 1)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.25, 1.01), handlelength=1.0, handletextpad=0.3,
                 title=tit, title_fontsize=8, alignment="left", borderaxespad=0.1)
    c = N["nulls"]["cell_composition"]; a = ax[2]
    a.scatter(pvz[34:], stz[34:], s=10, facecolor="white", edgecolor=OI["grey"], lw=0.6, label="Right hemisphere")
    a.scatter(pvz[L], stz[L], s=11, color=OI["blue"], edgecolor="white", lw=0.3, label="Left hemisphere")
    a.set_xlabel("PVALB expression (z)"); a.set_ylabel("Stress-gene index (z)")
    a.legend(handles=[Line2D([], [], marker="o", ls="", mfc=OI["blue"], mec=OI["blue"], ms=4.5, label="Left hemisphere"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec=OI["grey"], ms=4.5, label="Right hemisphere")],
             frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.1)
    a.text(-0.25, 1.03, f"Index vs PVALB\nρ = {f(c['rho_index_PVALB_whole'])} (68); {f(c['rho_index_PVALB_left'])} (left)\n"
                        f"Index–gradient given PVALB (left):\npartial ρ = {f(c['index_gradient_given_PVALB_left']['partial_rho'])}, "
                        f"p(spin) = {c['index_gradient_given_PVALB_left']['p_spin']:.2f}", transform=a.transAxes, va="bottom", ha="left", fontsize=8)
    a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.5)
    for a_, l in zip(ax, "ABC"):
        fig.text(max(a_.get_position().x0 - 0.075, 0.005), 0.955, l, fontsize=10, fontweight="bold")
    save(fig, "Figure3")


# ------------------------------------------------------------------------------------------------ Figure 4 (principal)
def fig4():
    NU = nulls()["rows"]
    lo = J["left_only"]["gradient_vs_mdd"]
    t = T2[(T2.disorder == "MDD adults") & (T2.axis == "Principal functional gradient")].iloc[0]
    fig = plt.figure(figsize=(W * MM, 176 * MM))
    a1 = fig.add_axes([0.125, 0.585, 0.30, 0.30]); a2 = fig.add_axes([0.58, 0.585, 0.40, 0.30]); a3 = fig.add_axes([0.40, 0.125, 0.50, 0.33])
    # A
    for s, mk, filled in ((slice(34, 68), "s", False), (L, "o", True)):
        for q in range(5):
            ix = np.where(QB[s] == q)[0] + (34 if s != L else 0)
            if filled:
                a1.scatter(gz[ix], y[ix], s=15, marker=mk, color=QCOL[q], edgecolor="white", lw=0.3, zorder=3)
            else:
                a1.scatter(gz[ix], y[ix], s=13, marker=mk, facecolor="white", edgecolor=QCOL[q], lw=0.9, zorder=2)
    bb = np.polyfit(gz[L], y[L], 1); xs = np.linspace(gz.min(), gz.max(), 10)
    a1.plot(xs, np.polyval(bb, xs), color="k", lw=1.0)
    a1.axhline(0, color="0.7", lw=0.5, zorder=0)
    a1.set_xlabel("Principal gradient (z)\nsensorimotor → transmodal"); a1.set_ylabel("Cohen's d, cortical thickness\n(adult MDD)")
    a1.set_xticks([-2, -1, 0, 1, 2]); a1.set_xticklabels([MINUS + "2", MINUS + "1", "0", "1", "2"])
    a1.spines[["top", "right"]].set_visible(False)
    a1.legend(handles=[Line2D([], [], marker="o", ls="", mfc="0.4", mec="0.4", ms=4.5, label="Left hemisphere (line)"),
                       Line2D([], [], marker="s", ls="", mfc="white", mec="0.4", ms=4.5, label="Right hemisphere")], frameon=False,
              loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.4, borderaxespad=0.1)
    fig.text(0.04, 0.99, f"Left (34; post hoc): ρ = {f(lo['rho'])}; p(spin) {fp(lo['p_spin'])};\np(SMASH) {fp(lo['p_smash_surr_x'])}; p(Moran) {fp(lo['p_msr_surr_x'])}\n"
            f"Whole cortex (68): ρ = {f(t['rho'])}; q = {t['q_spin_30']:.3f}", va="top", ha="left", fontsize=8)
    # B
    rng = np.random.default_rng(3)
    means, los, his = [], [], []
    for q in range(5):
        v = y[QB == q]; n = len(v); m = v.mean(); se = v.std(ddof=1) / np.sqrt(n); tt = tdist.ppf(0.975, n - 1)
        means.append(m); los.append(m - tt * se); his.append(m + tt * se)
        a2.scatter(q + 1 + rng.uniform(-0.22, 0.22, n), v, s=9, color=QCOL[q], alpha=0.8, edgecolor="none", zorder=2)
        a2.plot([q + 0.65, q + 1.35], [m, m], color="k", lw=1.6, zorder=4)
        a2.plot([q + 1, q + 1], [los[-1], his[-1]], color="k", lw=0.9, zorder=4)
        for e in (los[-1], his[-1]):
            a2.plot([q + 0.9, q + 1.1], [e, e], color="k", lw=0.9, zorder=4)
    a2.axhline(0, color="0.6", lw=0.5, zorder=0); a2.set_xlim(0.4, 5.6)
    a2.set_xticks(range(1, 6)); a2.set_xticklabels(["1\nsensori-\nmotor", "2", "3", "4", "5\ntrans-\nmodal"])
    a2.set_xlabel("Gradient quintile (13 or 14 of the 68 regions each)"); a2.set_ylabel("Cohen's d, cortical thickness")
    a2.spines[["top", "right"]].set_visible(False)
    a2.text(0.0, 1.03, "Black bar, mean; whisker, 95% CI across regions\n(t interval; excludes ENIGMA sampling error)", transform=a2.transAxes,
            fontsize=8, va="bottom", ha="left")
    # C
    a3.set_ylim(len(NU) + 1.2, -0.9); a3.set_xlim(-0.85, 0.85)
    yl = []; ycur = 0.0; prev_grp = None
    for grp, nm, r, nul, p in NU:
        if grp:
            if prev_grp is not None: ycur += 0.9
            a3.text(-0.845, ycur - 0.55, grp, fontsize=8, fontweight="bold", va="bottom", ha="left"); prev_grp = grp
        kde = gaussian_kde(nul); xx = np.linspace(-0.85, 0.85, 300); dd = kde(xx); dd = 0.42 * dd / dd.max()
        a3.fill_between(xx, ycur - dd, ycur + dd, color="#D9D9D9", lw=0)
        lo_, hi_ = np.percentile(nul, [2.5, 97.5]); a3.plot([lo_, hi_], [ycur, ycur], color="0.35", lw=1.2)
        a3.plot([r, r], [ycur - 0.46, ycur + 0.46], color=OI["verm"], lw=1.8, zorder=4)
        a3.text(1.01, ycur, (f"p = {p:.4f}" if p < 0.01 else f"p = {p:.3f}"), va="center", ha="left", fontsize=8, color="k", transform=a3.get_yaxis_transform())
        yl.append((ycur, nm)); ycur += 1.0
    a3.set_yticks([v for v, _ in yl]); a3.set_yticklabels([n for _, n in yl], fontsize=8); a3.tick_params(axis="y", length=0)
    a3.axvline(0, color="0.5", lw=0.5, zorder=0)
    a3.set_xlabel("Spearman ρ between the gradient and adult MDD Cohen's d")
    a3.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(handles=[Patch(fc="#D9D9D9", label="Null distribution"), Line2D([], [], color="0.35", lw=1.2, label="95% null range"),
                       Line2D([], [], color=OI["verm"], lw=1.8, label="Observed ρ")], frameon=False, loc="lower center", ncol=3,
               bbox_to_anchor=(0.55, 0.0), borderaxespad=0.1, handlelength=1.6, columnspacing=1.5)
    tag(fig, 0.005, 0.985, "A"); tag(fig, 0.46, 0.985, "B"); tag(fig, 0.005, 0.485, "C")
    save(fig, "Figure4")
    return means, los, his


# ------------------------------------------------------------------------------------------------ Figure 5 (schematic)
def fig5():
    import textwrap
    nl = N["nulls"]; c = nl["cell_composition"]; fk = nl["FKBP5_single_gene"]
    Wm, Hm = 174, 172
    fig = plt.figure(figsize=(Wm * MM, Hm * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wm); ax.set_ylim(0, Hm); ax.axis("off")

    def inset(x, yb, w, h):
        a_ = fig.add_axes([x / Wm, yb / Hm, w / Wm, h / Hm]); a_.patch.set_alpha(0); return a_
    grad = np.linspace(-2, 2, 256)[None, :]
    ax.imshow(grad, extent=(20, 154, 155, 160), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    ax.text(20, 161.5, "Sensorimotor cortex", fontsize=8, ha="left"); ax.text(154, 161.5, "Transmodal (default-mode) cortex", fontsize=8, ha="right")
    ax.text(87, 167, "Principal functional gradient (cortical hierarchy)", fontsize=8, ha="center", fontweight="bold")
    ax.text(87, 151.2, "gradient z (same colour scale as Fig. 1A)", fontsize=8, ha="center", color="0.3")

    def box(x, yb, w, h, title, lines, fc, ec, width=48, ty=2.5, off=8.5, ha="center"):
        ax.add_patch(FancyBboxPatch((x, yb), w, h, boxstyle="round,pad=0.4,rounding_size=2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, yb + h - ty, title, ha="center", va="top", fontsize=8, fontweight="bold")
        out = []
        for ln in lines:
            out += textwrap.wrap(ln, width)
        ax.text(x + w / 2, yb + h - off, "\n".join(out), ha="center", va="top", fontsize=8, linespacing=1.3)
    box(2, 92, 80, 54, "Depression-related thinning (ENIGMA)",
        ["Tends to increase towards transmodal cortex", "Whole cortex: ρ = −0.47; q = 0.063", "Left hemisphere (post hoc): ρ = −0.51;",
         "p ≤ 0.008 under all three nulls"], "#E8F1FA", OI["blue"], width=44)
    ia = inset(14, 103, 56, 15)
    mu = [y[QB == q].mean() for q in range(5)]
    ia.bar(range(1, 6), mu, color=QCOL, width=0.7); ia.axhline(0, color="0.4", lw=0.5)
    ia.set_xticks(range(1, 6)); ia.set_xticklabels(["1", "2", "3", "4", "5"]); ia.set_xlabel("Gradient quintile", labelpad=1)
    ia.set_yticks([]); ia.set_ylim(-0.085, 0.03); ia.spines[["top", "right", "left"]].set_visible(False)
    ia.text(0.5, 1.05, "Mean d by quintile (descriptive)", transform=ia.transAxes, fontsize=8, ha="center", va="bottom")
    box(92, 92, 80, 54, "Glucocorticoid-pathway expression",
        ["Decreases towards transmodal cortex", "FKBP5 (left): ρ = −0.65, all three nulls", "Eight-gene index (left): ρ = −0.56,",
         "rotation null only"], "#FDF0E0", OI["orange"], width=44)
    ib = inset(104, 103, 56, 15)
    ib.scatter(gz[L], stz[L], s=6, color=OI["orange"], edgecolor="none"); bq = np.polyfit(gz[L], stz[L], 1)
    xx = np.linspace(gz.min(), gz.max(), 5); ib.plot(xx, np.polyval(bq, xx), color="0.5", lw=0.8, ls=(0, (3, 2)))
    ib.set_xticks([]); ib.set_yticks([]); ib.set_xlabel("Gradient →", labelpad=1); ib.set_ylabel("Index", labelpad=1)
    ib.spines[["top", "right"]].set_visible(False)
    ax.annotate("", xy=(91.4, 118), xytext=(82.6, 118), arrowprops=dict(arrowstyle="<->", color=OI["verm"], lw=1.1))
    ax.text(87, 120, "anti-\naligned\n(not\nspecific)", fontsize=8, ha="center", va="bottom", color=OI["verm"], linespacing=1.1)
    box(2, 38, 80, 46, "Gene-set nulls (specificity)",
        ["Random eight-gene sets with matched spatial autocorrelation align as strongly as the index "
         f"(p = {nl['moran']['grad_left']['p_abs']:.2f}); FKBP5: {fk['pct_moran_matched_abs_ge_left']:.0f}% of equally smooth genes"], "#F2F2F2", OI["grey"], width=44)
    ic = inset(12, 50, 62, 9)
    bins = np.linspace(0, 1, 41)
    ic.hist(np.abs(Z["moran__grad_left"]), bins=bins, histtype="stepfilled", color="#C9C9C9", edgecolor=OI["sky"], lw=1.0, density=True)
    ic.axvline(abs(N["observed"]["grad_left"]), color=OI["verm"], lw=1.4, ls="--"); ic.set_yticks([]); ic.set_xlim(0, 1)
    ic.set_xlabel("|ρ| of Moran-matched sets (dashed: observed)", labelpad=1); ic.spines[["top", "right", "left"]].set_visible(False)
    box(92, 38, 80, 46, "Cell composition and mediation",
        [f"Index ≈ parvalbumin marker PVALB (ρ = {c['rho_index_PVALB_whole']:.2f})",
         f"Given PVALB (left): index–gradient partial ρ = {f(c['index_gradient_given_PVALB_left']['partial_rho'])}; "
         f"index–thinning partial ρ = {f(c['index_mdd_given_PVALB_left']['partial_rho'])}",
         "Mediation by the index: p(spin) = 0.081"], "#F2F2F2", OI["grey"], width=44)
    box(8, 2, 158, 26, "Take-home",
        ["Depression-related thinning tends to increase along the cortical hierarchy (whole cortex q = 0.063; robust only post hoc in the left "
         "hemisphere). The stress-gene pattern is consistent with a generic hierarchical and cell-composition axis. Test disease–gene "
         "correspondences against spatial and gene-set nulls."], "#E6F5EF", OI["green"], width=92, ty=2.0, off=6.5)
    for x in (43, 132):
        ax.annotate("", xy=(87, 28.8), xytext=(x, 37.4), arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
    save(fig, "Figure5_synthesis")


# ------------------------------------------------------------------------------------------------ Supplementary figures
def figS1():
    K = json.loads((SALN / "calibracion_nulos.json").read_text(encoding="utf-8"))
    names = [("spin68", "Rotation\n(68)"), ("smash68", "Variogram\n(68)"), ("msr68", "Moran\n(68)"), ("spinL", "Rotation\n(left, 34)"),
             ("smashL", "Variogram\n(left, 34)")]
    n = K["n_sim"]
    fig, axs = plt.subplots(1, 2, figsize=(W * MM, 82 * MM), sharey=False)
    for a, (key, al) in zip(axs, (("false_positive_rate_alpha05", 0.05), ("false_positive_rate_alpha01", 0.01))):
        for i, (k, lab) in enumerate(names):
            r = K[key][k]; se = np.sqrt(r * (1 - r) / n)
            lo_, hi_ = max(r - 1.96 * se, 0), r + 1.96 * se
            a.errorbar(i, r, yerr=[[r - lo_], [hi_ - r]], fmt="o", color=OI["blue"], capsize=3, ms=5)
        a.axhline(al, color=OI["verm"], ls="--", lw=1.0); a.set_xticks(range(len(names))); a.set_xticklabels([l.replace("\n", " ") for _, l in names], fontsize=8, rotation=30, ha="right", rotation_mode="anchor")
        a.set_xlim(-0.5, len(names) - 0.5); a.set_ylim(0, 0.3 if al == 0.05 else 0.12)
        a.set_ylabel(f"False-positive rate at α = {al}"); a.spines[["top", "right"]].set_visible(False)
        a.text(0.98, 0.95, f"Dashed line: nominal α = {al}", transform=a.transAxes, ha="right", va="top", fontsize=8, color=OI["verm"])
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.5)
    fig.text(0.005, 0.985, "A", fontsize=10, fontweight="bold", va="top"); fig.text(0.52, 0.985, "B", fontsize=10, fontweight="bold", va="top")
    fig.text(0.04, 0.985, "α = 0.05", fontsize=8, va="top"); fig.text(0.555, 0.985, "α = 0.01", fontsize=8, va="top")
    save(fig, "FigureS1_calibration")


def figS2():
    S = json.loads((SAL / "step_max_corregido.json").read_text(encoding="utf-8"))
    D = A.distancias_euclideas(); perms = A.permutaciones_spin()
    SG = np.load(C.SURR_PREV / "smash_g.npy").astype(float)
    cuts = np.array(S["cuts_pct"])

    def best(gg):
        lin = C.r2(y, gg)[0]
        return np.array([C.r2(y, np.column_stack([(gg <= np.percentile(gg, c)).astype(float), gg]))[0] - lin for c in cuts])
    obs = best(g); assert np.allclose(obs, S["dR2_obs"], atol=6e-5), (obs, S["dR2_obs"])
    nr = np.array([best(g[p]) for p in perms[:5000]]); ns = np.array([best(s) for s in SG[:5000]])
    fig, axs = plt.subplots(1, 2, figsize=(W * MM, 85 * MM), sharey=True)
    for a, nul, nm, pm in ((axs[0], nr, "Rotation null", S["p_spin_max_correct"]), (axs[1], ns, "Variogram null", S["p_smash_max_correct"])):
        p95 = np.percentile(nul, 95, axis=0); mx95 = np.percentile(nul.max(1), 95)
        a.fill_between(cuts, 0, p95, color="#D9D9D9", step="mid", lw=0, label="Null 95th percentile at each cut-off")
        a.axhline(mx95, color="0.35", ls="--", lw=1.0, label="95th percentile of the null maximum")
        a.plot(cuts, obs, "o-", color=OI["blue"], ms=4, lw=1.2, label="Observed")
        a.set_xlabel("Cut-off of the step (percentile of the gradient)"); a.set_title(f"{nm}: max-statistic p = {pm:.3f}", fontsize=8, loc="left")
        a.spines[["top", "right"]].set_visible(False); a.set_xticks(cuts)
    axs[0].set_ylabel("ΔR² of the step beyond a linear term")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 0.95), w_pad=2)
    fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handlelength=1.6)
    save(fig, "FigureS2_step_max")


def figS3():
    T = pd.read_csv(SALN / "tablaS_incremento_varianza.csv", encoding="utf-8-sig").set_index("model")
    keep = [("stress_beyond_gradient (paper)", "Index beyond gradient"), ("stress_beyond_all_axes_PET_gradient (new)", "Index beyond all axes"),
            ("stress_beyond_hierarchy_PC1 (new)", "Index beyond hierarchy PC1"), ("gradient_beyond_other_axes_PET (paper)", "Gradient beyond other axes"),
            ("gradient_beyond_stress (new)", "Gradient beyond index")]
    cols = [("p_rotation_added", "Rotation", OI["sky"]), ("p_smash_added", "Variogram", OI["orange"]), ("p_moran_added", "Moran", OI["green"])]
    fig = plt.figure(figsize=(W * MM, 88 * MM))
    a1 = fig.add_axes([0.25, 0.27, 0.28, 0.58]); a2 = fig.add_axes([0.56, 0.27, 0.42, 0.58])
    yy = np.arange(len(keep))
    for i, (k, nm) in enumerate(keep):
        r = T.loc[k]
        a1.barh(i, r["dR2"], color="#BFBFBF", edgecolor="0.4", height=0.6, lw=0.6)
        a1.text(r["dR2"] + 0.004, i, f"{r['dR2']:.3f}", va="center", ha="left", fontsize=8)
        for j, (c, n_, col) in enumerate(cols):
            p = r[c]
            a2.scatter(j, i, s=55, marker="o", facecolor=col if p < 0.05 else "white", edgecolor=col, lw=1.3, zorder=3)
            a2.text(j + 0.13, i, ("<0.001" if p < 0.0005 else f"{p:.3f}"), va="center", ha="left", fontsize=8)
    a1.set_yticks(yy); a1.set_yticklabels([n for _, n in keep], fontsize=8); a1.set_ylim(len(keep) - 0.4, -0.6)
    a1.set_xlim(0, 0.24); a1.set_xlabel("Increment in R² (adult MDD d)"); a1.spines[["top", "right"]].set_visible(False)
    a2.set_ylim(len(keep) - 0.4, -0.6); a2.set_xlim(-0.4, 2.9); a2.set_xticks(range(3)); a2.set_xticklabels([c[1] for c in cols], fontsize=8); a2.xaxis.tick_top()
    a2.set_yticks([]); a2.spines[["right", "bottom", "left"]].set_visible(False); a2.tick_params(axis="x", length=0)
    a2.set_xlabel("")
    fig.text(0.77, 0.19, "p of the increment under each null\n(filled: p < 0.05; open: p ≥ 0.05)", ha="center", va="top", fontsize=8)
    med = J["mediation_registered"]
    fig.text(0.01, 0.015, f"Mediation of the gradient–thinning association by the index: indirect effect {f(med['indirect'], 3)};\n"
             f"p(spin) = {med['p_spin']:.3f}, p(SMASH, exposure) = {med['p_smash_exposure']:.3f}, p(Moran, exposure) = {med['p_msr_exposure']:.3f}.", fontsize=8, va="bottom")
    save(fig, "FigureS3_increments")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "S1", "S2", "S3"]
    fn = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "S1": figS1, "S2": figS2, "S3": figS3}
    for w in which:
        r = fn[w]()
        if r is not None:
            print(w, r)
    print("FIGURES v2 OK")
