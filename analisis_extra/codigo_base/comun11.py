"""Shared loader for the project-11 statistical re-analysis (read-only use of the original code and data)."""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../.."))
import sys, os
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

P11 = Path(_os.path.join(DATA_DIR, "manuscritos/ARTICULOS/11 - Jerarquía cortical y vulnerabilidad al estrés/2_PROYECTO/codigo_y_datos"))
sys.path.insert(0, str(Path(__file__).parent))  # COPY: uses the copied analisis.py / analisis_11.py
import analisis as A  # noqa
from analisis_11 import EJES, INDICE, TRASTORNOS, GENES, pc1, r2, z  # noqa
OUT = Path(__file__).parents[1] / "salidas"; OUT.mkdir(exist_ok=True)
SURR_PREV = Path(_os.path.join(DATA_DIR, "revision_profunda_2026-11-17/11/estadistica/salidas"))  # read-only


def cargar():
    H = {k: A.vector(v) for k, v in A.tabla(P11 / "salidas" / "11_hierarchy_dk.csv").items()}
    if A.spearman(H["GRADIENT1"], H["MYELIN"])[0] > 0:
        H["GRADIENT1"] = -H["GRADIENT1"]
    E, PET = A.enigma(), A.pet()
    genes, M, Mdon, don = A.ahba()
    gi = [genes.index(x) for x in INDICE if x in genes]
    estres, var = pc1(M[:, gi], 0)
    pet_mat = np.column_stack([z(v) for v in PET.values()])
    pet_pc1, _ = pc1(pet_mat, 0)
    if A.spearman(pet_pc1, H["GRADIENT1"])[0] < 0:
        pet_pc1 = -pet_pc1
    return dict(H=H, E=E, PET=PET, genes=genes, M=M, estres=estres, pet_pc1=pet_pc1, gi=gi)


def rk(v):
    return rankdata(v)


def corr_null(x, Ynull):
    """Pearson r of x with each row of Ynull (rows = surrogate/permuted vectors)."""
    xc = (x - x.mean()) / x.std()
    Yc = (Ynull - Ynull.mean(1, keepdims=True)) / Ynull.std(1, keepdims=True)
    return Yc @ xc / len(x)


def spin_perms_hemi(cents, n, seed):
    rng = np.random.default_rng(seed); out = np.zeros((n, len(cents)), int)
    for i in range(n):
        q, r = np.linalg.qr(rng.normal(size=(3, 3))); q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0: q[:, 0] *= -1
        out[i] = linear_sum_assignment(cdist(cents, cents @ q.T))[1]
    return out


def msr(x, D, n, seed):
    """Moran spectral randomisation (singleton sign flips) with inverse-distance weights."""
    W = np.where(D > 0, 1.0 / np.where(D > 0, D, 1), 0.0)
    m = len(x); C = np.eye(m) - 1.0 / m
    ev, V = np.linalg.eigh(C @ W @ C)
    V = V[:, np.abs(ev) > 1e-10]
    xc = x - x.mean(); c = V.T @ xc
    rng = np.random.default_rng(seed)
    S = rng.choice([-1, 1], size=(n, len(c)))
    return x.mean() + (S * c) @ V.T


def smash(x, D, n, seed=1):
    from brainsmash.mapgen.base import Base
    return Base(x, D, seed=seed)(n=n)


TOL = 1e-12  # fase 3 (CANONICO 4c): null values equal to the observed one (e.g. identity rotations) must count despite rounding


def p2(obs, nul):
    nul = nul[np.isfinite(nul)]
    return float((1 + np.sum(np.abs(nul) >= abs(obs) - TOL)) / (1 + len(nul)))


def p1(obs, nul):
    nul = nul[np.isfinite(nul)]
    return float((1 + np.sum(nul >= obs - TOL)) / (1 + len(nul)))
