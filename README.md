# 🧪 Synthesizability Prediction of Crystalline Structures with Structure-Aware Feature Learning and Uncertainty Quantification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25627097.svg)](https://doi.org/10.5281/zenodo.25627097)

## 👤 Authors
- **Danial Ebrahimzadeh** — School of Electrical & Computer Engineering, University of Oklahoma (OU), Norman, OK, USA — *danial.ebrahimzadeh@ou.edu*  
- **Sarah Sharif** — School of Electrical & Computer Engineering, OU, Norman, OK, USA — *s.sh@ou.edu*  
- **Yaser “Mike” Banad*** (Corresponding Author) — School of Electrical & Computer Engineering, OU, Norman, OK, USA — *bana@ou.edu*

---

## 🧾 Abstract
*Predicting which hypothetical inorganic crystals can be experimentally realized remains a central challenge in accelerating materials discovery. SyntheFormer is a positive-unlabeled framework that learns synthesizability directly from crystal structure, combining Fourier-transformed crystal properties (FTCP) representation with structure-aware feature extraction, Random Forest feature selection, and a compact deep multilayer perceptron (MLP) classifier. The model is trained on materials from the Materials Project dated 2011 through 2018 and evaluated on materials dated 2019 to 2025, where the positive class constitutes only 1.02 percent of samples. Under this temporally separated evaluation, SyntheFormer achieves a test area under the receiver operating characteristic curve (AUC) of 0.735, an area under the precision-recall curve (AUPRC) of 0.0684 and 97.6 percent recall at 94.4 percent coverage with dual-threshold calibration. Direct prospective validation supports this result as two materials that were unlabeled at the time of data curation, Y<sub>6</sub>FeSi<sub>2</sub>S<sub>14</sub> and BaYb<sub>2</sub>F<sub>8</sub>, were assigned high SyntheFormer scores (0.961 and 0.753, respectively) and were subsequently reported experimentally. Crucially, the model recovers experimentally confirmed metastable compounds that lie far from the convex hull and simultaneously assigns low scores to many thermodynamically stable yet unsynthesized candidates, demonstrating that stability alone is insufficient to predict experimental attainability.*

---

## 📚 Project Overview
SyntheFormer unifies **composition**, **real-space**, and **reciprocal-space** signals via FTCP and specialized learning heads, then aggregates them for PU-aware prediction and uncertainty-aware decision rules.

---
> The FTCP data used in this work (the original file and the chronological training, validation and test splits with their labels) are available at
> **[huggingface.co/datasets/danial199472/FTCP_Synth](https://huggingface.co/datasets/danial199472/FTCP_Synth)**. See [Data Download](#-data-download-ftcp-representation) below.
---

## 🗂️ Repository Structure
```

Data_splitting/
├─ Step1_Data_Preprocessing_And_Splitting.py
└─ data/mp_structures_with_dates.xlsx
└─ ftcp_data.h5 ← place the downloaded file here
feature extraction/
├─ concatenate_final_features.py
├─ Step2_Block1_ElementNet.py
├─ step2_block2_improved.py
├─ Step2_Block3_atomic_sites_fixed.py
├─ Step2_Block4_site_occupancy.py
├─ Step2_Block5_reciprocal_space.py
└─ Step2_Block6_structure_factors.py
Prediction/
├─ Advanced_Models_Training.py
├─ Advanced_Multi_Threshold_Optimization.py
└─ Fix_Model_Architecture.py

````

---

## 🛠️ Installation
```bash
# Python >= 3.12
# CUDA >= 12.1


pip install -r requirements.txt

````

---

## 📥 Data Download (FTCP Representation)

All data are in the Hugging Face dataset **[danial199472/FTCP_Synth](https://huggingface.co/datasets/danial199472/FTCP_Synth)**:

| File | Content |
|---|---|
| `ftcp_data.h5` | Original (unsplit) FTCP representations of the Materials Project structures |
| `splits/X_train_final.npy` | Training set, 2011 to July 2018: 84,084 materials, shape (84084, 400, 63) |
| `splits/X_validation_final.npy` | Validation set, August to December 2018: 32,605 materials, shape (32605, 400, 63) |
| `splits/X_test_final.npy` | Test set, 2019 to 2025: 12,784 materials, shape (12784, 400, 63) |
| `splits/y_train_final.npy` | Training labels: 41,849 positive, 42,235 unlabeled |
| `splits/y_validation_final.npy` | Validation labels: 2,562 positive, 30,043 unlabeled |
| `splits/y_test_final.npy` | Test labels: 130 positive, 12,654 unlabeled |

Labels: `+1` = synthesized (matched to an ICSD entry), `-1` = unlabeled. The Materials Project identifiers and dates used for the split are in `Data_splitting/data/mp_structures_with_dates.xlsx`.

To run the full pipeline from the original data, place `ftcp_data.h5` in `Data_splitting/data/` and run `Data_splitting/Step1_Data_Preprocessing_And_Splitting.py`. To start from the published splits, download the `splits/` folder instead.

### Option A — Using `huggingface_hub` (Python)

```bash
pip install huggingface_hub
python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
# original FTCP file
hf_hub_download(repo_id="danial199472/FTCP_Synth", repo_type="dataset",
                filename="ftcp_data.h5", local_dir="Data_splitting/data")
# chronological splits and labels (about 25 GB)
snapshot_download(repo_id="danial199472/FTCP_Synth", repo_type="dataset",
                  allow_patterns=["splits/*"], local_dir="data")
PY
```

### Option B — Using `git lfs`

```bash
git lfs install
git clone https://huggingface.co/datasets/danial199472/FTCP_Synth
```

---

## 🔏 Patent & Access Notice

> **This project is the subject of a U.S. patent filing.**   

> - Yaser Mike Banad — *bana@ou.edu*  
> - Danial Ebrahimzadeh — *danial.ebrahimzadeh@ou.edu*

---


## 📖 Citation

If you use this code or data, please cite the associated publication and the software archive:

> D. Ebrahimzadeh, S. Sharif and Y. M. Banad, *SyntheFormer* (v1.0.0), Zenodo, https://doi.org/10.5281/zenodo.25627097

---

## 🤝 License

This project is licensed under the **INQUIRE Lab Academic Research License (Version 1.0)**, which permits noncommercial academic research use only. Commercial use requires prior written permission from the INQUIRE Lab. See `LICENSE` for details.


