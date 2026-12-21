<div align="center">

<img src="Profiler_Desktop1.2.9/app/assets/profiler_logo.png" alt="Profiler Logo" width="180"/>

# Profiler Desktop

**No upload. No limits. 100% local.**

[![DOI](https://img.shields.io/badge/DOI-10.1093%2Fbioinformatics%2Fbtaf644-green.svg)](https://doi.org/10.1093/bioinformatics/btaf644)
[![Release](https://img.shields.io/github/v/release/yanisZirem/prism-profiler?color=orange)](https://github.com/yanisZirem/prism-profiler/releases/latest)

Developed by [PRISM U1192 Laboratory](https://www.inserm.fr/en/research-inserm/prism-u1192/) — INSERM / CHU de Lille / Université de Lille

[⬇️ Download Latest Release](https://github.com/yanisZirem/prism-profiler/releases/latest) · [🏠 Profiler Homepage](https://prism-profiler.univ-lille.fr/desktop/) · [🌐 Web Version](https://prism-profiler.univ-lille.fr) · [📦 Test Datasets](https://github.com/yanisZirem/Profiler_v1_requests_datatests) · [📄 Paper](https://doi.org/10.1093/bioinformatics/btaf644)

</div>

---

# Profiler Desktop

**Profiler** is an open omics analysis platform developed at the PRISM Laboratory (Inserm U1192, Université de Lille). This repository holds the **Desktop edition**: the same application as the [web platform](https://prism-profiler.univ-lille.fr/), running entirely on your computer, with no upload, for offline work or sensitive data.

> **Current version: 1.2.9** · [Releases](../../releases) · [Documentation (PDF)](docs/documentation.pdf) · [Data import guide](docs/profiler_data_import_guide.pdf)

If you use Profiler, please cite: Zirem Y., Ledoux L., Fournier I., Salzet M. *Bioinformatics* (2026), [doi:10.1093/bioinformatics/btaf644](https://doi.org/10.1093/bioinformatics/btaf644).

---

## What it does

| Area | Content |
|---|---|
| **Data Lab** | Import of tabular files and software exports (proteomics, metabolomics, RNA-seq count matrices) or MS1 spectra (mzML / mzXML), class editing, sample QC, missing values and zeros, distribution checks |
| **Preprocessing** | Detection filter, imputation, binning, normalization, transformation, scaling, ComBat batch correction, post-processing QC |
| **Data Viz** | Barplots, lineplot, radar chart...|
| **Comparisons** | correlation plots, Venn diagrams, Upset plot |
| **AI Modeling** | Machine learning (cross-validated) and deep learning (MLP, CNN, RNN), class balancing inside each fold (SMOTE, ADASYN, random over/under-sampling, NearMiss), model saving and blind prediction PCA, UMAP, t-SNE, clustering (silhouette)|
| **Biomarkers** | Volcano plots,heatmaps, Feature importance, SHAP, LIME |
| **Enrichment** | ORA and GSEA for genes and proteins; **new in 1.2.9**: pathway enrichment for lipids (class, chain length, unsaturation) and metabolites (KEGG or your own GMT / CSV) |
| **Survival** | Kaplan-Meier, Cox model, predictions |
| **Longitudinal** | Trajectories, features, mixed models, repeated-measures ANOVA |
| **Real-Time** | RAW conversion and live prediction on a monitored folder |
| **Annotation** *(new in 1.2.9)* | Putative lipid and metabolite annotation from MS1 spectra using accurate mass and isotopic pattern; exportable matrix that can be re-imported in Data Lab |
| **Reports** | One-click HTML report |

## Installation (Windows)

Requirements: [Anaconda or Miniconda](https://docs.conda.io/en/latest/miniconda.html).
Administrator rights are not required. ⚠️ Important: During the installation of Miniconda or Anaconda, make sure to check the option "Add to my PATH environment variable" (or similar).
Otherwise, the conda command will not be recognized in your terminal.

1. Download the latest archive from the [Releases](../../releases) page and unzip it.
2. Double-click **`install_profiler.bat`**. It creates a conda environment named `profiler` (Python 3.8.20) and installs `requirements.txt`.
3. Double-click **`run_profiler.bat`**. Profiler opens in your browser. Each launch uses a free port (8501, 8502, …), so several sessions can run side by side.

Updating: download the new archive, unzip it in a new folder and run `install_profiler.bat` again if the release notes ask for it (new dependencies).

### Other systems (macOS / Linux)

The launcher scripts are Windows-only, but the application is plain Python:

```bash
conda create -n profiler python=3.8.20
conda activate profiler
pip install -r requirements.txt
python app/main.py
```

RAW conversion uses ProteoWizard `msconvert` (local install) or Docker.

## Repository layout

```
app/
  main.py            entry point (starts Streamlit on a free port)
  gui/               interface, navigation, theme, progress and background tasks
  data/              loading, conversion, structured-file parsers
  core/              preprocessing, ML / DL training, class balancing
  analysis/          visualization, survival, longitudinal, enrichment, annotation, real-time
  utils/, assets/    helpers, logo and icon fonts
docs/                documentation, data import guide, license, IDDN certificate
tools/               icon font generator
run_profiler.bat · install_profiler.bat · setup_environment.ps1 · requirements.txt
```

## Related

- **Web platform**: <https://prism-profiler.univ-lille.fr/> (no installation, same analyses).
- **MSI2Profiler**: desktop tool that prepares mass spectrometry imaging data (`.imzML`) for import into Profiler. See the [Desktop page](https://prism-profiler.univ-lille.fr/desktop).

## License and intellectual property

Profiler is proprietary software, free for academic research and teaching, registered with the APP under IDDN.FR.001.300044.000.S6.C7.2025.0009.3123010 (14/01/2025). Rights holders: Inserm, CHU de Lille and Université de Lille. See [docs/LICENSE.txt](docs/LICENSE.txt) and [docs/IDDN_Certificate.pdf](docs/IDDN_Certificate.pdf).

## Contact

Yanis Zirem · yanis.zirem@univ-lille.fr · PRISM Laboratory, Inserm U1192, Université de Lille.
