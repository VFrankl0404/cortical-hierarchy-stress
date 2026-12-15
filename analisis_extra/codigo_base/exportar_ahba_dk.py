"""Corre en .venv_abagen. Expresión AHBA en las 68 regiones corticales + 14 subcorticales Desikan-Killiany (atlas DK de abagen),
por donante y promedio, con el flujo estándar de abagen (Markello 2021): filtrado de sondas por intensidad 0,2, selección de
sondas por estabilidad diferencial, normalización robusta sigmoide por muestra y por gen, espejado izquierda-derecha.
Salida: resultados/comun/ahba_dk.npz (genes, regiones, expr_media [reg × gen], expr_donantes [don × reg × gen], donantes)."""

from pathlib import Path

import numpy as np
import pandas as pd
import abagen

AQUI = Path(__file__).parent
ATLAS = AQUI.parents[1] / "atlas"
dk = abagen.fetch_desikan_killiany()
dirs = sorted((ATLAS / "ahba" / "microarray").glob("normalized_microarray_donor*/MicroarrayExpression.csv"))
donantes = [p.parent.name.replace("normalized_microarray_donor", "") for p in dirs]
por_donante = abagen.get_expression_data(dk["image"], dk["info"], data_dir=str(ATLAS / "ahba"), donors=donantes,
                                         ibf_threshold=0.2, probe_selection="diff_stability", lr_mirror="bidirectional",
                                         sample_norm="srs", gene_norm="srs", norm_matched=True, missing="interpolate",
                                         return_donors=True, verbose=0)
don = sorted(por_donante)
ref = por_donante[don[0]]
genes = list(ref.columns)
pila = np.stack([por_donante[d].reindex(index=ref.index, columns=genes).to_numpy(np.float32) for d in don])
media = np.nanmean(pila, 0)
info = pd.read_csv(dk["info"]).set_index("id")
regiones = [f"{info.loc[i, 'label']}_{'L' if info.loc[i, 'hemisphere'] == 'L' else 'R'}" for i in ref.index]
np.savez_compressed(AQUI / "ahba_dk.npz", genes=np.array(genes), regiones=np.array(regiones),
                    estructura=np.array([info.loc[i, "structure"] for i in ref.index]),
                    expr_media=media.astype(np.float32), expr_donantes=pila, donantes=np.array(don))
print("regiones", len(regiones), "genes", len(genes), "donantes", don)
