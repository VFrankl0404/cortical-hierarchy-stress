"""Project 11, final submission (Cerebral Cortex): Figures 1-5 at final size (double column 180 mm), TIFF (LZW, 600 ppi) + PNG (300 ppi)
for the manuscript. Colour-blind-safe palettes (Okabe-Ito; diverging RdBu for signed maps). Statistics are read from the 17-Nov
re-analysis (read-only) and from ../salidas/nulos_conjuntos_genes*.  Output: ../../figuras/"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
import comun11 as C  # noqa: E402

A = C.A
FIG = Path(__file__).parents[2] / "figuras"; FIG.mkdir(exist_ok=True)
SAL = Path(__file__).parents[1] / "salidas"
PREV = C.SURR_PREV
MM = 1 / 25.4
W = 174  # final width (mm): within the 180-mm double-column limit of Cerebral Cortex
PS, PSM, PMO = "p(spin)", "p(SMASH)", "p(Moran)"
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00", "sky": "#56B4E9", "grey": "#999999",
      "pink": "#CC79A7", "black": "#000000"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.unicode_minus": True, "axes.linewidth": 0.6})
MINUS = "−"


def f(v, d=2):
    return f"{v:.{d}f}".replace("-", MINUS)


def fp(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def save(fig, name):
    """PNG 300 ppi, vector PDF, TIFF 600 ppi in RGB without alpha (LZW) and a CMYK TIFF (US Web Coated SWOP profile)."""
    from PIL import Image, ImageCms
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white", transparent=False)
    fig.savefig(FIG / f"{name}.pdf", facecolor="white")
    tmp = FIG / f"_{name}_tmp.png"
    fig.savefig(tmp, dpi=600, facecolor="white", transparent=False)
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    im.save(FIG / f"{name}.tif", compression="tiff_lzw", dpi=(600, 600))
    srgb = ImageCms.createProfile("sRGB")
    cmyk = ImageCms.getOpenProfile(r"C:\Windows\System32\spool\drivers\color\USWebCoatedSWOP.icc")
    ImageCms.profileToProfile(im, srgb, cmyk, outputMode="CMYK").save(FIG / f"{name}_CMYK.tif", compression="tiff_lzw", dpi=(600, 600))
    im.close(); tmp.unlink()


def letter(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


D = C.cargar()
g = D["H"]["GRADIENT1"]; st = D["estres"]; y = D["E"]["MDD_GROSOR"]; M = D["M"]; genes = D["genes"]
if np.corrcoef(rankdata(st), rankdata(M[:, genes.index("NR3C1")]))[0, 1] < 0:
    st = -st
PV = M[:, genes.index("PVALB")]
J = json.loads((SAL / "reanalisis_11.json").read_text(encoding="utf-8"))
T1 = pd.read_csv(SAL / "tabla1_tres_nulos_fdr.csv", encoding="utf-8-sig")
T2 = pd.read_csv(SAL / "tabla2_fdr.csv", encoding="utf-8-sig")
N = json.loads((SAL / "nulos_conjuntos_genes.json").read_text(encoding="utf-8"))
Z = np.load(SAL / "nulos_conjuntos_genes_distribuciones.npz")
L = slice(0, 34)


def zs(v):
    return (v - np.nanmean(v)) / np.nanstd(v)


# ------------------------------------------------------------------ Figure 1: cortical maps
def fig1():
    import nibabel as nib
    from nilearn import datasets, plotting
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    mapas = [("A", "Principal functional gradient (z; high = transmodal)", zs(g)),
             ("B", "Stress-gene index (z; PC1 of eight genes, Allen Human Brain Atlas)", zs(st)),
             ("C", "PVALB expression (z; parvalbumin interneuron marker)", zs(PV)),
             ("D", "Adult MDD, cortical thickness (Cohen's d; negative = thinner)", y)]
    vistas = [("L", "left", "lateral"), ("L", "left", "medial"), ("R", "right", "lateral"), ("R", "right", "medial")]
    fig = plt.figure(figsize=(W * MM, 175 * MM))
    for i, (lab, tit, v) in enumerate(mapas):
        vlim = float(np.nanmax(np.abs(v)))
        for k, (lado, h, vista) in enumerate(vistas):
            ax = fig.add_axes([0.0 + k * 0.212, 0.765 - i * 0.245, 0.212, 0.19], projection="3d")
            lab_, _, nn = nib.freesurfer.read_annot(A.ATLAS / "freesurfer_icbm152" / "fsaverage_label" / f"{'lh' if lado == 'L' else 'rh'}.aparc.annot")
            lab_ = lab_[:10242]
            dato = np.full(lab_.shape, np.nan)
            for j, nombre in enumerate(nn):
                r = f"{nombre.decode()}_{lado}"
                if r in A.REGIONES:
                    dato[lab_ == j] = v[A.REGIONES.index(r)]
            plotting.plot_surf_stat_map(fs[f"infl_{h}"], dato, hemi=h, view=vista, bg_map=fs[f"sulc_{h}"], cmap="RdBu_r", vmax=vlim,
                                        symmetric_cbar=True, colorbar=False, axes=ax, figure=fig)
            if i == len(mapas) - 1:
                fig.text(0.0 + k * 0.212 + 0.106, 0.012, f"{'Left' if lado == 'L' else 'Right'} {vista}", fontsize=8, ha="center")
        cax = fig.add_axes([0.875, 0.80 - i * 0.245, 0.014, 0.12])
        sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-vlim, vlim))
        cb = fig.colorbar(sm, cax=cax); cb.ax.tick_params(labelsize=8)
        cb.set_label("d" if lab == "D" else "z", fontsize=8)
        fig.text(0.01, 0.955 - i * 0.245, lab, fontsize=10, fontweight="bold")
        fig.text(0.05, 0.957 - i * 0.245, tit, fontsize=8.5)
    save(fig, "Figure1")


# ------------------------------------------------------------------ scatter helper (legend and statistics above the axes)
def scatter(ax, x, yy, xl, yl, txt):
    ax.scatter(x[34:], yy[34:], s=10, facecolor="white", edgecolor=OI["grey"], lw=0.6, label="Right hemisphere")
    ax.scatter(x[L], yy[L], s=11, color=OI["blue"], edgecolor="white", lw=0.3, label="Left hemisphere (primary)")
    b = np.polyfit(x[L], yy[L], 1); xs = np.linspace(np.nanmin(x), np.nanmax(x), 10)
    ax.plot(xs, np.polyval(b, xs), color=OI["verm"], lw=1.1)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.1)
    ax.text(0.0, 1.13, txt, transform=ax.transAxes, va="bottom", ha="left", fontsize=8)


XL = "Principal gradient (sensorimotor → transmodal)"


def fig2():
    from matplotlib.patches import Patch
    lo = J["left_only"]["gradient_vs_stress"]; wc = J["key_associations"]["gradient_vs_stress"]
    fig = plt.figure(figsize=(W * MM, 170 * MM))
    a1 = fig.add_axes([0.10, 0.50, 0.36, 0.33]); a2 = fig.add_axes([0.73, 0.10, 0.25, 0.83])
    scatter(a1, g, st, "Principal gradient\n(sensorimotor → transmodal)", "Stress-gene index (PC1)",
            f"Left hemisphere (34 regions): ρ = {f(lo['rho'])}\n{PS} {fp(lo['p_spin'])}; {PSM} {fp(lo['p_smash_surr_x'])};\n"
            f"{PMO} {fp(lo['p_msr_surr_x'])}\nWhole cortex (68): ρ = {f(wc['rho'])}; {PS} {fp(wc['p_spin_rot_y'])}")
    o = T1.sort_values("rho"); sig = (o["q_pooled_spin"] < 0.05).values
    rob = ((o["p_spin"] < 0.05) & (o["p_smash"] < 0.05) & (o["p_msr"] < 0.05)).values
    a2.barh(range(len(o)), o["rho"], color=np.where(sig, OI["blue"], "#C8C8C8"), height=0.75,
            edgecolor=np.where(rob, "black", "none"), linewidth=np.where(rob, 1.0, 0))
    a2.set_yticks(range(len(o))); a2.set_yticklabels([m.replace("Stress-gene index (PC1)", "Stress-gene index").replace("5HT", "5-HT") for m in o["map"]], fontsize=8)
    a2.set_ylim(-0.7, len(o) - 0.3)
    a2.axvline(0, color="k", lw=0.5); a2.set_xlabel("Spearman ρ with the gradient\n(68 regions)")
    a2.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=[Patch(fc=OI["blue"], label="q < 0.05 (rotation null; FDR, 35 maps)"),
                        Patch(fc="#C8C8C8", label="q ≥ 0.05"),
                        Patch(fc="white", ec="black", lw=1.0, label="p < 0.05 under all three nulls")],
               loc="upper left", bbox_to_anchor=(0.06, 0.33), frameon=False, title="Panel B", title_fontsize=8)
    fig.text(0.01, 0.955, "A", fontsize=10, fontweight="bold"); fig.text(0.50, 0.955, "B", fontsize=10, fontweight="bold")
    save(fig, "Figure2")


def fig_thinning():
    """Depression thinning along the hierarchy (Figure 4 in the final numbering)."""
    lo = J["left_only"]["gradient_vs_mdd"]
    t = T2[(T2.disorder == "MDD adults") & (T2.axis == "Principal functional gradient")].iloc[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W * MM, 100 * MM))
    scatter(a1, g, y, "Principal gradient\n(sensorimotor → transmodal)", "Cohen's d, cortical thickness\n(adult MDD)",
            f"Left hemisphere (34; post hoc): ρ = {f(lo['rho'])};\n{PS} {fp(lo['p_spin'])}; {PSM} {fp(lo['p_smash_surr_x'])}; {PMO} {fp(lo['p_msr_surr_x'])}\n"
            f"Whole cortex (68; protocol): ρ = {f(t['rho'])};\n{PS} {fp(t['p_spin'])}; FDR q = {t['q_spin_30']:.3f}")
    cortes = np.nanpercentile(g, [20, 40, 60, 80]); b = np.digitize(g, cortes)
    mu = [np.nanmean(y[b == i]) for i in range(5)]; se = [np.nanstd(y[b == i]) / np.sqrt((b == i).sum()) for i in range(5)]
    a2.errorbar(range(1, 6), mu, yerr=se, fmt="o-", color=OI["blue"], capsize=2.5, ms=4, lw=1)
    a2.axhline(0, color="grey", lw=0.5); a2.set_xticks(range(1, 6)); a2.set_xticklabels(["1\nsensori-\nmotor", "2", "3", "4", "5\ntrans-\nmodal"])
    a2.set_xlabel("Gradient quintile (13 or 14 regions each)"); a2.set_ylabel("Mean Cohen's d (± SE)")
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=3)
    fig.text(0.01, 0.95, "A", fontsize=10, fontweight="bold"); fig.text(0.53, 0.95, "B", fontsize=10, fontweight="bold")
    save(fig, "Figure4")
    return mu


def fig_specificity():
    """Gene-set nulls and PVALB (Figure 3 in the final numbering)."""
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
    c = N["nulls"]["cell_composition"]
    a = ax[2]
    a.scatter(zs(PV)[34:], zs(st)[34:], s=10, facecolor="white", edgecolor=OI["grey"], lw=0.6)
    a.scatter(zs(PV)[L], zs(st)[L], s=11, color=OI["blue"], edgecolor="white", lw=0.3)
    a.set_xlabel("PVALB expression (z)"); a.set_ylabel("Stress-gene index (z)")
    a.text(-0.25, 1.03, f"Index vs PVALB\nρ = {f(c['rho_index_PVALB_whole'])} (68); {f(c['rho_index_PVALB_left'])} (left)\n"
                        f"Index–gradient given PVALB (left):\npartial ρ = {f(c['index_gradient_given_PVALB_left']['partial_rho'])}, "
                        f"{PS} = {c['index_gradient_given_PVALB_left']['p_spin']:.2f}",
           transform=a.transAxes, va="bottom", ha="left", fontsize=8)
    a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.5)
    for a_, l in zip(ax, "ABC"):
        x0 = a_.get_position().x0
        fig.text(max(x0 - 0.075, 0.005), 0.955, l, fontsize=10, fontweight="bold")
    save(fig, "Figure3")


def fig5():
    """Synthesis schematic (numbers as in Results)."""
    import textwrap
    nl = N["nulls"]; c = nl["cell_composition"]; fk = nl["FKBP5_single_gene"]
    fig, ax = plt.subplots(figsize=(W * MM, 150 * MM)); ax.set_xlim(0, 174); ax.set_ylim(0, 150); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    grad = np.linspace(0, 1, 256)[None, :]
    ax.imshow(grad, extent=(20, 154, 134, 139), cmap="cividis", aspect="auto")
    ax.text(20, 140.5, "Sensorimotor cortex", fontsize=8, ha="left"); ax.text(154, 140.5, "Transmodal (default-mode) cortex", fontsize=8, ha="right")
    ax.text(87, 145.5, "Principal functional gradient (cortical hierarchy)", fontsize=9, ha="center", fontweight="bold")

    def box(x, yb, w, h, title, lines, fc, ec, width=60):
        ax.add_patch(FancyBboxPatch((x, yb), w, h, boxstyle="round,pad=0.4,rounding_size=2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, yb + h - 2.5, title, ha="center", va="top", fontsize=8, fontweight="bold")
        out = []
        for ln in lines:
            out += textwrap.wrap(ln, width) if not ln.startswith("$") else [ln]
        ax.text(x + w / 2, yb + h - 8.5, "\n".join(out), ha="center", va="top", fontsize=8, linespacing=1.3)

    box(2, 88, 80, 40, "Depression-related thinning (ENIGMA)",
        ["tends to increase towards transmodal cortex",
         "Whole cortex (protocol): ρ = −0.47,", "p(spin) = 0.008, FDR q = 0.063",
         "Left hemisphere (post hoc): ρ = −0.51,", "p ≤ 0.008 under all three nulls",
         "Primary sensorimotor cortex spared"], "#E8F1FA", OI["blue"])
    box(92, 88, 80, 40, "Glucocorticoid-pathway expression",
        ["decreases towards transmodal cortex", "(Allen Human Brain Atlas)",
         "FKBP5 (left): ρ = −0.65, all three nulls",
         "Eight-gene index (left): ρ = −0.56,", "rotation null only",
         "Opposite to hypothesis H1"], "#FDF0E0", OI["orange"])
    box(2, 41, 80, 38, "Gene-set nulls (specificity)",
        ["Random eight-gene sets with the same", "spatial autocorrelation align as strongly",
         f"(p = {nl['moran']['grad_left']['p_abs']:.2f}; with co-expression matching", f"p = {nl['moran_coexpr']['grad_left']['p_abs']:.2f})",
         f"FKBP5: {fk['pct_moran_matched_abs_ge_left']:.0f}% of similarly smooth genes", "are as aligned"], "#F2F2F2", OI["grey"])
    box(92, 41, 80, 38, "Cell composition and mediation",
        [f"Index ≈ parvalbumin marker PVALB (ρ = {c['rho_index_PVALB_whole']:.2f})",
         "Given PVALB (left hemisphere):", f"index–gradient partial ρ = {f(c['index_gradient_given_PVALB_left']['partial_rho'])}",
         f"index–thinning partial ρ = {f(c['index_mdd_given_PVALB_left']['partial_rho'])}",
         "Mediation by the index: p(spin) = 0.081"], "#F2F2F2", OI["grey"])
    box(8, 2, 158, 28, "Take-home",
        ["Depression-related thinning tends to increase along the cortical hierarchy (whole cortex q = 0.063; robust only in a "
         "post hoc left-hemisphere analysis). The stress-gene pattern is a generic hierarchical and cell-composition axis. "
         "Test disease–gene map correspondences against spatial and gene-set nulls."], "#E6F5EF", OI["green"], width=88)
    for x in (42, 132):
        ax.annotate("", xy=(x, 129), xytext=(x, 133.5), arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
        ax.annotate("", xy=(x, 80), xytext=(x, 87), arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
        ax.annotate("", xy=(87, 30.6), xytext=(x, 40.4), arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
    ax.annotate("", xy=(91.5, 108), xytext=(82.5, 108), arrowprops=dict(arrowstyle="<->", color=OI["verm"], lw=1.1))
    ax.text(87, 110, "anti-\naligned", fontsize=8, ha="center", va="bottom", color=OI["verm"])
    save(fig, "Figure5_synthesis")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5"]
    if "1" in which: fig1()
    if "2" in which: fig2()
    if "3" in which: fig_specificity()
    if "4" in which: print("quintiles", [round(m, 3) for m in fig_thinning()])
    if "5" in which: fig5()
    print("FIGURES OK")
