# Artificial Neural Networks for Breast Cancer Classification

Machine Learning Project 1, ESPRIT School of Engineering (class 4IET-I4).

A multilayer perceptron (MLP) that classifies breast tumors as **benign** or **malignant**, built step by step with **CRISP-DM** on two datasets:

- **WDBC** (Wisconsin Diagnostic Breast Cancer): 569 patients, 30 image measurements. Main dataset.
- **WBCD** (original Wisconsin Breast Cancer Database): 699 patients (683 after removing missing values), 9 cytology scores.

Main goal: **recall of at least 97%** (catch the cancers), with specificity of at least 96%, F1 and accuracy of at least 97%, and 10-fold CV accuracy of at least 96%.

## Try it online

**[Open the project site](https://mootezkarkoub.github.io/ann-breast-cancer-classification/)**: the predictor app running in your browser, an interactive walkthrough of the six CRISP-DM phases, and the article and report.

- Predictor app: https://mootezkarkoub.github.io/ann-breast-cancer-classification/app.html
- CRISP-DM walkthrough: https://mootezkarkoub.github.io/ann-breast-cancer-classification/crisp-dm.html

## Repository layout

```
.
├── notebooks/                 the code: open Jupyter here (paths are relative to this folder)
│   ├── Project1_ANN_Full.ipynb  the whole project: all six CRISP-DM phases in one notebook
│   ├── requirements.txt
│   ├── data/                  raw WBCD file and processed/ train and test sets, folds
│   ├── figures/               every figure and the summary .json of each phase
│   ├── models/                trained models, all trial scores, chosen thresholds
│   └── deployment/            predictor bundles, prediction code, Streamlit app
└── docs/                      the GitHub Pages site (landing page, app, CRISP-DM walkthrough, IEEE article and full report PDFs)
```

## How to run

```bash
pip install -r notebooks/requirements.txt
cd notebooks
jupyter notebook Project1_ANN_Full.ipynb
```

The notebook runs from top to bottom (the modeling search takes about 25 minutes). All the files it writes (processed data, figures, models, predictor) are already included, so it can also be read without running it.

Streamlit app: `streamlit run deployment/app.py` (from `notebooks/`), then open http://localhost:8501.
Command line: `python deployment/ann_predict.py wbcd --example`.

The saved models were made with **scikit-learn 1.10.0**. With another version, re-run the notebook from Phase 4 onward to rebuild them.

## Method in short

1. Split 80/20 (stratified, seed 42); drop features with |r| > 0.95 on the training set (WDBC 30 to 23); log transform of skewed features; standard scaling fitted on training data only.
2. Search over hidden layers (1 to 5), neurons (8 to 128) and learning rate (1e-4 to 0.1): Grid Search (125 designs), Taguchi L25 (26 runs) and Random Search (26 runs), each design scored by 5-fold CV over three seeds.
3. Top 5 designs re-tested on 10 new seeds to avoid the winner's curse.
4. Decision threshold chosen by cross-validation, then the test set is used once.

## Key results (held-out test set)

| | WDBC | WBCD |
|---|---|---|
| Chosen network | 2 hidden layers of 64, learning rate 0.1 | 2 hidden layers of 8, learning rate 0.001 |
| Decision threshold | 0.50 | 0.40 |
| 10-fold CV accuracy | 96.8% | 97.4% |
| Test recall | 92.9% (3 missed of 42) | 97.9% (1 missed of 48) |
| Test specificity | 100% | 95.5% |
| Recall target (97%) | not reached: deployed as a second opinion with its limit shown | reached |

- With the same budget (26 trials instead of 125), Taguchi and Random Search were within the noise of Grid Search; Taguchi gave one fixed answer with no luck involved.
- The reference article's 99.1% recall could not be reproduced under a strict protocol (its own network got 90.5% test recall on WDBC with our protocol).

## Documents

- IEEE conference article: [read online](https://mootezkarkoub.github.io/ann-breast-cancer-classification/viewer.html?file=reports/ANN_Breast_Cancer_IEEE.pdf) or [PDF file](docs/reports/ANN_Breast_Cancer_IEEE.pdf)
- Full project report: [read online](https://mootezkarkoub.github.io/ann-breast-cancer-classification/viewer.html?file=reports/ANN_Full_Project_Report.pdf) or [PDF file](docs/reports/ANN_Full_Project_Report.pdf)
- Reference article: Rahman et al., "Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer", PeerJ Computer Science 7:e344, 2021. https://doi.org/10.7717/peerj-cs.344

## Team

Mootez Karkoub, Saif Eddine Dhouibi, Islem Ben Abid, Wejden Oueslati, Maryem Ben Hadj Abdallah, Mariem Ben Hamza.
Supervisor: Ms. Ghada Setti.

## Data and license

Datasets: WDBC and WBCD from the UCI Machine Learning Repository (CC BY 4.0). WDBC is loaded with `sklearn.datasets.load_breast_cancer`.
Code: MIT License (see [LICENSE](LICENSE)).

**Decision support only, for study purposes. This tool does not make a diagnosis: the doctor decides.**
