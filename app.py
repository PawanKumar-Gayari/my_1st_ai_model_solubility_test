import joblib
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors
from pathlib import Path

# Page setup
st.set_page_config(page_title="Water Solubility Predictor", page_icon="🧪")
st.title("Water Solubility Predictor")
st.write("Kisi bhi molecule ka SMILES string daalein aur uski water solubility check karein.")

# Model load karna (cache se app fast chalega)
@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "solubility_model.pkl"
    return joblib.load(model_path)

model = load_model()

# 5 chemical features nikalne ka function
def get_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return pd.DataFrame([{
        "MolWt": Descriptors.MolWt(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HDonors": Descriptors.NumHDonors(mol),
        "HAcceptors": Descriptors.NumHAcceptors(mol),
        "MolLogP": Descriptors.MolLogP(mol)
    }])

# Quick examples
st.caption("Try examples: Glucose (`OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O`), Caffeine (`CN1C=NC2=C1C(=O)N(C(=O)N2C)C`), Aspirin (`CC(=O)OC1=CC=CC=C1C(=O)O`)")

# User input box
smiles = st.text_input("SMILES String daalein:", value="CN1C=NC2=C1C(=O)N(C(=O)N2C)C")

if st.button("Predict Solubility"):
    if not smiles.strip():
        st.warning("Pehle koi SMILES string daalein.")
    else:
        features = get_features(smiles.strip())
        if features is None:
            st.error("Galat SMILES string hai! Kripya dobara check karein.")
        else:
            pred = model.predict(features)[0]
            prob = model.predict_proba(features)[0][1] * 100

            if pred == 1:
                st.success(f"**Soluble (1)** — Soluble hone ka chance: **{prob:.1f}%**")
            else:
                st.info(f"**Insoluble (0)** — Soluble hone ka chance: **{prob:.1f}%**")

            st.progress(int(prob))
            st.subheader("Extracted Chemical Features")
            st.dataframe(features, hide_index=True)
