"""Builds supplementary CSVs from reanalisis_11.json (and calibracion_nulos.json if present)."""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
import csv, json
from pathlib import Path
O = Path(_os.path.join(DATA_DIR, "revision_profunda_2026-11-17/11/estadistica/salidas"))
r = json.load(open(O / "reanalisis_11.json", encoding="utf-8"))
rows = []
lab = {"gradient_vs_mdd": "Gradient vs adult MDD d", "gradient_vs_stress": "Gradient vs stress-gene index",
       "gradient_vs_FKBP5": "Gradient vs FKBP5", "stress_vs_mdd": "Stress-gene index vs adult MDD d"}
for k, v in r["key_associations"].items():
    L = r["left_only"][k]
    rows.append({"association": lab[k], "rho_68": round(v["rho"], 3), "p_spin_68": round(v["p_spin_rot_y"], 4),
                 "p_smash_68_surrogate_first_map": round(v["p_smash_surr_x"], 4),
                 "p_smash_68_surrogate_second_map": round(v["p_smash_surr_y"], 4) if "p_smash_surr_y" in v else "",
                 "p_moran_68_surrogate_first_map": round(v["p_msr_surr_x"], 4),
                 "rho_left34": round(L["rho"], 3), "p_spin_left34": round(L["p_spin"], 4), "p_smash_left34": round(L["p_smash_surr_x"], 4),
                 "p_moran_left34": round(L["p_msr_surr_x"], 4)})
with open(O / "tablaS_sensibilidad_nulos.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
rows = []
for k, v in r["incremental"].items():
    rows.append({"model": k, "R2_base": round(v["r2_base"], 3), "dR2": round(v["dR2"], 3), "p_rotation_added": round(v["p_rot_added"], 4),
                 "p_smash_added": round(v["p_smash_added"], 4), "p_moran_added": round(v["p_msr_added"], 4),
                 "p_smash_residualised_added": round(v.get("p_smash_residualised_added", float("nan")), 4),
                 "partial_spearman": round(v.get("partial_spearman", float("nan")), 3)})
for k in ("stress_beyond_gradient", "stress_beyond_all_axes_PET"):
    v = r["left_only"][k]
    rows.append({"model": f"LEFT 34: {k}", "dR2": round(v["dR2"], 3), "p_rotation_added": round(v["p_spin"], 4), "p_smash_added": round(v["p_smash"], 4)})
with open(O / "tablaS_incremento_varianza.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(open(O / "tablaS_sensibilidad_nulos.csv", encoding="utf-8-sig").read()); print(open(O / "tablaS_incremento_varianza.csv", encoding="utf-8-sig").read())
