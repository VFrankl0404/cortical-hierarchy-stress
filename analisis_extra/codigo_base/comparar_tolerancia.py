"""Fase 3: compares the November outputs (no tolerance) with the re-run with tolerance 1e-12 (CANONICO 4c); prints every value
whose 3-decimal rounding changes. Output: ../salidas/comparacion_tolerancia.txt"""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../.."))
import json
from pathlib import Path
import pandas as pd

SAL = Path(__file__).parents[1] / "salidas"
PREV = Path(_os.path.join(DATA_DIR, "revision_profunda_2026-11-17/11/estadistica/salidas"))
out = []


def walk(a, b, path=""):
    if isinstance(a, dict):
        for k in a:
            if k in b: walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if round(a, 3) != round(b, 3): out.append(f"{path}: {a:.4f} -> {b:.4f}")


walk(json.loads((PREV / "reanalisis_11.json").read_text()), json.loads((SAL / "reanalisis_11.json").read_text()), "reanalisis")
walk(json.loads((SAL / "nulos_conjuntos_genes_fase1_sin_tolerancia.json").read_text()),
     json.loads((SAL / "nulos_conjuntos_genes.json").read_text()), "nulos_conjuntos_genes")
walk(json.loads((SAL / "step_max_corregido_sin_tolerancia.json").read_text()), json.loads((SAL / "step_max_corregido.json").read_text()), "step")
for f in ("tabla1_tres_nulos_fdr.csv", "tabla2_fdr.csv"):
    a = pd.read_csv(PREV / f, encoding="utf-8-sig"); b = pd.read_csv(SAL / f, encoding="utf-8-sig")
    for i in range(len(a)):
        for c in a.columns:
            if a[c].dtype.kind == "f" and round(a.loc[i, c], 3) != round(b.loc[i, c], 3):
                out.append(f"{f} {a.iloc[i, 0]} / {a.iloc[i, 1]} {c}: {a.loc[i, c]:.4f} -> {b.loc[i, c]:.4f}")
(SAL / "comparacion_tolerancia.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
