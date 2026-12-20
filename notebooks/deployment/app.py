"""Streamlit app: breast tumor classification, decision support (Project 1, ANN).
Run from the project folder:  streamlit run deployment/app.py"""
import os, sys
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ann_predict import load_predictor, predict, explain

st.set_page_config(page_title="Breast tumor ANN, decision support", layout="wide")
st.title("Breast tumor classification: decision support")
st.caption("Project 1, artificial neural networks. This tool gives a second opinion from fine needle aspiration (FNA) "
           "measurements. It does not replace the doctor's diagnosis.")

choice = st.sidebar.radio("Type of measurements", ["WBCD: 9 cytology scores (1 to 10)", "WDBC: 30 image measurements"])
ds = "wbcd" if choice.startswith("WBCD") else "wdbc"
b = st.cache_resource(load_predictor)(ds)
start = st.sidebar.selectbox("Start from", list(b["examples"]))
st.sidebar.markdown(f"**Model:** {b['design_name']}  \n**Threshold:** {b['threshold']:.2f}  \n**Version:** {b['version']} ({b['created']})")
st.sidebar.markdown(f"**Test recall:** {b['evaluation']['test_recall']*100:.1f}%  \n**Test specificity:** {b['evaluation']['test_specificity']*100:.1f}%")
if not b["meets_recall_target"]:
    st.sidebar.warning("This model does not reach the 97% recall target. Use it only as a second opinion.")
with st.sidebar.expander("Known limits"):
    for l in b["limits"]:
        st.write("- " + l)

st.subheader("1. Measurements")
vals, cols = {}, st.columns(3)
for i, f in enumerate(b["raw_features"]):
    v0 = float(b["examples"][start][f])
    with cols[i % 3]:
        if ds == "wbcd":
            vals[f] = st.slider(f.replace("_", " "), 1, 10, int(round(v0)), key=f"{ds}{start}{f}")
        else:
            vals[f] = st.number_input(f, value=v0, format="%.5f" if v0 < 1 else "%.2f", key=f"{ds}{start}{f}")
X = pd.DataFrame([vals])
res = predict(b, X).iloc[0]

st.subheader("2. Result")
if pd.isna(res["probability"]):
    st.error("No answer: " + res["remarks"])
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of malignancy", f"{res['probability']*100:.1f}%")
    c2.metric("Threshold", f"{b['threshold']*100:.0f}%")
    c3.metric("Answer", res["answer"].upper())
    st.progress(min(max(float(res["probability"]), 0.0), 1.0))
    if res["answer"] == "malignant":
        st.error("The model suggests MALIGNANT. Further examination is recommended.")
    else:
        st.success("The model suggests BENIGN.")
    if res["remarks"]:
        st.warning(res["remarks"])
    st.subheader("3. Why? The measurements with the biggest effect")
    e = explain(b, X)
    t = e.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(t["measurement"].str.replace("_", " "), t["push towards malignant"],
            color=["#B71C1C" if v > 0 else "#7A7A7A" for v in t["push towards malignant"]])
    ax.axvline(0, color="black", lw=1); ax.set_xlabel("change in the network's score")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig, use_container_width=False)
    a = e.attrs
    st.caption(f"Red = this measurement looks more malignant than a typical patient and raises the score; grey = lowers it. "
               f"Score of a typical patient {a['typical score']:.1f}, of this patient {a['score']:.1f}; "
               f"'malignant' from {a['threshold score']:.1f}.")
st.info("Decision support only: the final decision always belongs to the doctor.")
