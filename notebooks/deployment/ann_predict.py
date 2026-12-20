"""Breast tumor classifier (Project 1: ANN, CRISP-DM). DECISION SUPPORT ONLY, NOT A DIAGNOSIS.

Usage from Python:
    from ann_predict import load_predictor, predict, explain
    b = load_predictor("wbcd")
    predict(b, {"clump_thickness": [5], ...})          # raw measurements, one row per patient
Usage from the command line:
    python ann_predict.py wbcd patients.csv           # CSV with one row per patient (raw measurements)
    python ann_predict.py wbcd --example              # the two example patients stored in the predictor
"""
import os, sys
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
BORDERLINE = 0.15          # |probability - threshold| below this -> flagged as borderline


def load_predictor(ds, folder=HERE):
    """Load the predictor of a dataset ('wdbc' or 'wbcd')."""
    return joblib.load(os.path.join(folder, f"{ds}_predictor.joblib"))


def check_input(b, X):
    """Put the input in the right shape and list the problems of each patient.
    Returns (X, problems, warnings): problems block the prediction, warnings do not."""
    X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    absent = [f for f in b["raw_features"] if f not in X.columns]
    if absent:
        raise ValueError(f"These measurements are missing from the input: {absent}")
    X = X[b["raw_features"]].apply(pd.to_numeric, errors="coerce")
    problems, warns = [], []
    for _, row in X.iterrows():
        p, w = [], []
        bad = [f for f in b["raw_features"] if pd.isna(row[f])]
        if bad: p.append("missing or not a number: " + ", ".join(bad))
        neg = [f for f in b["raw_features"] if pd.notna(row[f]) and row[f] < 0]
        if neg: p.append("negative value: " + ", ".join(neg))
        out = [f for f in b["raw_features"] if pd.notna(row[f]) and row[f] >= 0
               and not (b["train_min"][f] <= row[f] <= b["train_max"][f])]
        if out: w.append("outside the range seen in training: " + ", ".join(out))
        problems.append(p); warns.append(w)
    return X, problems, warns


def prepare(b, X):
    """Exactly the preparation of phase 3: drop duplicate features, log transform, keep the model's columns."""
    X = X.drop(columns=b["dropped"]).copy()
    for f, c in b["log_shift"].items():
        X[f] = np.log(X[f] + c)
    return X[b["features"]]


def predict(b, X):
    """Probability of malignancy, answer and remarks for each patient (raw measurements in)."""
    X, problems, warns = check_input(b, X)
    ok = np.array([len(p) == 0 for p in problems])
    proba = np.full(len(X), np.nan)
    if ok.any():
        proba[ok] = b["model"].predict_proba(prepare(b, X[ok]))[:, 1]
    rows = []
    for i in range(len(X)):
        if not ok[i]:
            rows.append({"probability": np.nan, "answer": "no answer", "remarks": "; ".join(problems[i] + warns[i])})
            continue
        p, t = proba[i], b["threshold"]
        remarks = list(warns[i])
        if abs(p - t) < BORDERLINE: remarks.insert(0, "borderline: close to the threshold, check carefully")
        rows.append({"probability": round(float(p), 4), "answer": "malignant" if p >= t else "benign", "remarks": "; ".join(remarks)})
    return pd.DataFrame(rows, index=X.index)


def malignancy_score(b, X):
    """The network's output before the sigmoid (log-odds). Same ranking as the probability,
    but it keeps moving when the probability is stuck at 0 or 1."""
    sc, ann = b["model"].named_steps["scaler"], b["model"].named_steps["ann"]
    a = sc.transform(prepare(b, X))
    for W, c in zip(ann.coefs_[:-1], ann.intercepts_[:-1]):
        a = np.maximum(a @ W + c, 0)                      # ReLU hidden layers
    return (a @ ann.coefs_[-1] + ann.intercepts_[-1]).ravel()


def explain(b, x):
    """For ONE patient: replace each measurement by its typical value (training median) and see how
    the malignancy score changes. Positive = this measurement pushes towards malignant."""
    X, problems, _ = check_input(b, x)
    if problems[0]:
        raise ValueError("; ".join(problems[0]))
    X = X.iloc[[0]]
    base = malignancy_score(b, X)[0]
    rows = []
    for f in b["features"]:
        Xm = X.copy(); Xm[f] = b["train_median"][f]
        rows.append({"measurement": f, "value": float(X[f].iloc[0]), "typical value": b["train_median"][f],
                     "push towards malignant": base - malignancy_score(b, Xm)[0]})
    e = pd.DataFrame(rows)
    e = e.reindex(e["push towards malignant"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    typical = pd.DataFrame([b["train_median"]])[b["raw_features"]]
    e.attrs = {"score": float(base), "typical score": float(malignancy_score(b, typical)[0]),
               "threshold score": float(np.log(b["threshold"] / (1 - b["threshold"])))}   # malignant if score >= this
    return e


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    b = load_predictor(sys.argv[1])
    if sys.argv[2] == "--example":
        X = pd.DataFrame(b["examples"]).T
    else:
        X = pd.read_csv(sys.argv[2])
    print(f"{b['dataset']} predictor v{b['version']} | {b['design_name']} | threshold {b['threshold']:.2f}")
    if not b["meets_recall_target"]:
        print("WARNING: this model does not reach the 97% recall target (see the evaluation). Use as a second opinion only.")
    pd.set_option("display.width", 160)
    print(predict(b, X).to_string())
    print("Decision support only: the final decision belongs to the doctor.")
