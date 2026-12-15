# Licences of the derived data

The code is released under the MIT licence (`LICENSE`). The derived data and figures in this repository are released under the licences below. A derived file keeps the most restrictive terms of the sources it was computed from; where a source allows it, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) is used. No third-party input data are redistributed: download them from the providers listed in `README.md`.

| Files | Licence | Reason |
|---|---|---|
| `analisis_extra/**/salidas/` (tables and JSON) | CC BY 4.0 | aggregate statistics computed by the authors |
| `analisis_extra/salidas/nulos_conjuntos_genes_distribuciones.npz` | Allen Institute terms of use + CC BY 4.0 | null distributions computed from Allen expression |
| `figuras/` | CC BY-NC-SA 4.0 | figures display regional values of CC BY-NC-SA 4.0 hierarchy and PET maps |

## Terms of the sources

| Source | Terms |
|---|---|
| ENIGMA Toolbox (case-control summary statistics, HCP connectivity matrices) | BSD-3-Clause (toolbox); cite the ENIGMA working-group papers of each map; HCP data under the HCP Open Access Data Use Terms |
| ENIGMA MDD cortical maps (adult and adolescent) | distributed with the ENIGMA Toolbox; supplementary tables from the journal |
| neuromaps (normative brain maps and transformations) | per map (most CC BY-NC-SA 4.0; [11C]PBR28 TSPO map MIT; HCP-derived maps under the HCP Open Access Data Use Terms) |
| Normative PET receptor and transporter atlas | CC BY-NC-SA 4.0 |
| Allen Human Brain Atlas (microarray) | Allen Institute terms of use (non-commercial research use with citation) |
| abagen (AHBA processing) | BSD-3-Clause (software) |

CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/ · Allen Institute terms of use: https://alleninstitute.org/terms-of-use/

## Atlases and software with specific terms

| Source | Licence or terms | Citation |
|---|---|---|
| FreeSurfer 7.4.1 (software, fsaverage, aseg/aparc segmentations, hypothalamic and hippocampal subfield modules) | FreeSurfer Software License Agreement: https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense (free; licence file required to run). The licence covers the software; meshes and tables derived from running it are shared here under the licence of the repository data. | Fischl B. FreeSurfer. NeuroImage. 2012;62:774–781. https://doi.org/10.1016/j.neuroimage.2012.01.021 |
