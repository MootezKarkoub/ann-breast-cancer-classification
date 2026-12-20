# Deployment (phase 6): breast tumor classifier, decision support only
Built by Phase 6 of Project1_ANN_Full.ipynb. Run the commands below from the notebooks/ folder.
- **The browser app (nothing to install):** open it online at the GitHub Pages site, or open docs/app.html from the repository root. Same answers as ann_predict.py (checked on every train and test patient).
- ann_predict.py: prediction code (input checks, preparation, network, threshold, explanation)
- wdbc_predictor.joblib, wbcd_predictor.joblib: one file per model (needs scikit-learn 1.10.0; with another version re-run the notebook from Phase 4 onward)
- app.py + requirements.txt: the app. Run from the project folder:
    pip install -r deployment/requirements.txt
    streamlit run deployment/app.py
- Command line: python deployment/ann_predict.py wbcd --example   (or a CSV of raw measurements instead of --example)
- wdbc_model.json, wbcd_model.json: portable copies of the networks (no Python needed)
