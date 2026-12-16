# Depression-related thinning, stress genes and the cortical hierarchy

Code and derived results for the manuscript:

> Virto-Farfán CH, Váscones-Román FF, Virto Concha CA, Tafet GE. Depression-related thinning, stress genes and the cortical hierarchy.

**Status:** Manuscript submitted to *Cerebral Cortex*; under review. The article reference and the Zenodo DOI will be added on publication.

Relation between depression-related cortical thinning, normative stress-gene expression and cortical hierarchy maps, with comparison of spatial null models, FDR families, incremental variance and expression-matched gene-set nulls.

Corresponding author: Carlos Hesed Virto Farfán, Centro de Investigación en Neurociencias (CENEURO), Universidad Andina del Cusco, Cusco, Peru (hesedvirto@gmail.com).

## Contents

| Path | Content |
|---|---|
| `analisis_extra` | Analysis and figure scripts, with their outputs (`salidas/`) and small input tables. (29 files) |
| `CITATION.cff` | How to cite this repository. |
| `figuras` | Final figures of the article (PNG and PDF; version 2, 16 Dec 2026, including Supplementary Figures S1-S3). (16 files) |
| `LICENSE` | MIT licence (code). |
| `LICENSE-DATA.md` | Licences of the derived data and figures. |
| `requirements-abagen.txt` | Separate environment for abagen (Allen data processing). |
| `requirements.txt` | Python packages and versions used. |

Folder names keep the authors' working layout (Spanish), so that the relative paths inside the scripts still work: `analisis_extra` = analyses and figures of the final submission; `salidas` = outputs; `figuras` = figures; `datos_entrada`/`datos_entrada_copia` = small input tables produced by earlier steps of the pipeline; `codigo_original`/`codigo_original_copia`/`codigo_copiado`/`codigo_base` = scripts of the original analysis; `comun` = shared helper library (Desikan–Killiany regions, spatial nulls, FDR).

### Scripts (in running order)

| Script | Purpose |
|---|---|
| `analisis_extra/codigo_base/exportar_ahba_dk.py` | Exports Allen Human Brain Atlas expression in the 68 cortical and 14 subcortical Desikan–Killiany regions (runs in the abagen environment). |
| `analisis_extra/codigo_base/analisis_11.py` | Project 11 — Cortical hierarchy and regional vulnerability to stress and depression. |
| `analisis_extra/codigo_base/analisis_principal.py` | Project 11 statistical re-analysis: null-model comparison, FDR families, incremental variance with spatial nulls of dR2, collinearity, left-hemisphere-only check, step cut-point selection, mediation under variogram null. |
| `analisis_extra/revision_estadistica_nov/codigo/calibracion_nulos.py` | Empirical false-positive rate of the spin (68-parcel, as used in the paper), BrainSMASH (68, Euclidean) and Moran spectral nulls, and of the left-hemisphere-only spin and BrainSMASH nulls, for pairs of INDEPENDENT maps simulated w… |
| `analisis_extra/revision_estadistica_nov/codigo/tablas_suplemento.py` | Builds supplementary CSVs from reanalisis_11.json (and calibracion_nulos.json if present). |
| `analisis_extra/codigo_base/nulos_conjuntos_genes.py` | Final-submission analyses: gene-set null models requested by the 14-Dec audit. |
| `analisis_extra/codigo_base/step_max_corregido.py` | Corrected max-over-cut-offs test of the quintile step model. |
| `analisis_extra/codigo_base/comparar_tolerancia.py` | Compares the November outputs (no tolerance) with the re-run with tolerance 1e-12 (CANONICO 4c); prints every value whose 3-decimal rounding changes. |
| `analisis_extra/codigo_base/figuras_final.py` | Project 11, final submission (Cerebral Cortex): Figures 1-5 at final size (double column 180 mm), TIFF (LZW, 600 ppi) + PNG (300 ppi) for the manuscript. |
| `analisis_extra/figuras_v2/figuras_v2_11.py` | Figures version 2 (Figures 1-5 and Supplementary Figures S1-S3); imports `figuras_final.py` for the data and redraws the null distributions of Fig. 4C and Fig. S2 with the same seeds and cached surrogates. |
| `analisis_extra/codigo_base/analisis.py` | Shared helper library: Desikan–Killiany regions, input maps (ENIGMA, PET, neuromaps, AHBA), spherical-rotation and variogram nulls, expression-matched gene-set nulls, FDR and cortical-surface figures. |
| `analisis_extra/codigo_base/comun11.py` | Shared loader for the project-11 statistical re-analysis (read-only use of the original code and data). |
| `analisis_extra/codigo_base/run_fase3.cmd` | Windows launcher of the phase-3 scripts (order of execution). |
| `analisis_extra/revision_estadistica_nov/codigo/analisis_principal.py` | Project 11 statistical re-analysis: null-model comparison, FDR families, incremental variance with spatial nulls of dR2, collinearity, left-hemisphere-only check, step cut-point selection, mediation under variogram null. |
| `analisis_extra/revision_estadistica_nov/codigo/comun11.py` | Shared loader for the project-11 statistical re-analysis (read-only use of the original code and data). |

Scripts that only assembled the manuscript, supplement, cover letter or reference checks are not included (the manuscript is unpublished).

## What is not included

- The manuscript, supplementary material and cover letter (unpublished).
- Third-party data that can be downloaded from their providers (see *Data sources*); they are cited and linked instead.
- Participant-level or raw imaging data of any kind.
- Temporary and working files, logs and caches.
- The ENIGMA, neuromaps, PET and Allen inputs (download from the sources below).

## Requirements

- Python 3.13 (main analyses): `pip install -r requirements.txt`.
- Python 3.11 with abagen 0.1.3 (Allen Human Brain Atlas processing; abagen 0.1.3 does not run with pandas >= 2): `pip install -r requirements-abagen.txt`.

## Configuration

The scripts originally used absolute paths of the authors' computer. They now read the location of the input data from the environment variable `DATA_DIR` (default: `data_external/` at the root of this repository, ignored by git). `REPO_DIR` is the repository root and is computed automatically.

```bash
# Linux / macOS
export DATA_DIR=/path/to/inputs
# Windows PowerShell
$env:DATA_DIR = 'D:\path\to\inputs'
```

`DATA_DIR` must reproduce the folder layout used by the authors. The scripts read these paths under `DATA_DIR`:

- `manuscritos/ARTICULOS/11 - Jerarquía cortical y vulnerabilidad al estrés/2_PROYECTO/codigo_y_datos`
- `revision_profunda_2026-11-17/11/estadistica/salidas`

`atlas/` holds the downloaded sources (for example `atlas/enigma/`, `atlas/_neuromaps/`, `atlas/freesurfer_icbm152/` with the fsaverage Desikan–Killiany annotation, `atlas/siletti2023/`). Paths under `resultados/` and `revision_*` are outputs of the earlier steps of the analysis (original pipeline and statistical review); where those scripts are part of this repository they are listed above, and copies of the small intermediate tables are provided in `analisis_extra/datos_entrada*/` when they were available.

## How to reproduce

1. Create the environment(s) listed under *Requirements*.
2. Download the data sources below and place them under `DATA_DIR` (see *Configuration*).
3. Run the scripts in the order of the table above, from the folder that contains each script (for example `cd analisis_extra && python script.py`). Random seeds are fixed inside the scripts; outputs are written next to the scripts (`salidas/`) and figures to `figuras/`.
4. Compare the outputs with the tables and JSON files distributed here.

## Data sources

Download each source from its provider and cite it:

- **ENIGMA Toolbox (case-control summary statistics, HCP connectivity matrices)** — https://github.com/MICA-MNI/ENIGMA. Larivière S, et al. The ENIGMA Toolbox: multiscale neural contextualization of multisite neuroimaging datasets. Nat Methods. 2021;18:698–700. https://doi.org/10.1038/s41592-021-01186-4. Terms: BSD-3-Clause (toolbox); cite the ENIGMA working-group papers of each map; HCP data under the HCP Open Access Data Use Terms.
- **ENIGMA MDD cortical maps (adult and adolescent)** — https://github.com/MICA-MNI/ENIGMA. Schmaal L, et al. Cortical abnormalities in adults and adolescents with major depression based on brain scans from 20 cohorts worldwide in the ENIGMA Major Depressive Disorder Working Group. Mol Psychiatry. 2017;22:900–909. https://doi.org/10.1038/mp.2016.60. Terms: distributed with the ENIGMA Toolbox; supplementary tables from the journal.
- **neuromaps (normative brain maps and transformations)** — https://github.com/netneurolab/neuromaps. Markello RD, et al. neuromaps: structural and functional interpretation of brain maps. Nat Methods. 2022;19:1472–1479. https://doi.org/10.1038/s41592-022-01625-w. Terms: per map (most CC BY-NC-SA 4.0; [11C]PBR28 TSPO map MIT; HCP-derived maps under the HCP Open Access Data Use Terms).
- **Normative PET receptor and transporter atlas** — https://github.com/netneurolab/hansen_receptors. Hansen JY, et al. Mapping neurotransmitter systems to the structural and functional organization of the human neocortex. Nat Neurosci. 2022;25:1569–1581. https://doi.org/10.1038/s41593-022-01186-3. Terms: CC BY-NC-SA 4.0.
- **Allen Human Brain Atlas (microarray)** — https://human.brain-map.org. Hawrylycz MJ, et al. An anatomically comprehensive atlas of the adult human brain transcriptome. Nature. 2012;489:391–399. https://doi.org/10.1038/nature11405. Terms: Allen Institute terms of use (non-commercial research use with citation).
- **abagen (AHBA processing)** — https://github.com/rmarkello/abagen. Markello RD, et al. Standardizing workflows in imaging transcriptomics with the abagen toolbox. eLife. 2021;10:e72129. https://doi.org/10.7554/eLife.72129. Terms: BSD-3-Clause (software).

## Licence

Code: MIT (`LICENSE`). Derived data and figures: see `LICENSE-DATA.md` (CC BY 4.0 unless a source requires otherwise).

## Citation

Please cite the article (reference to be added on publication) and this repository (`CITATION.cff`), together with the original data sources.
