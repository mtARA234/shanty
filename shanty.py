
import streamlit as st
import numpy as np
import pandas as pd
import joblib
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

# ===============================
# SETTINGS
# ===============================
FP_SIZE = 2048
morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)

def smiles_to_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return np.array(morgan.GetFingerprint(mol))
    return None

def combine_fp(s1, s2):
    fp1 = smiles_to_fp(s1)
    fp2 = smiles_to_fp(s2)
    if fp1 is None or fp2 is None:
        return None
    return np.concatenate([fp1, fp2])

# ===============================
# LOAD MODELS
# ===============================
targets = ["SERT","DAT","D2","D3","D4","5HT1A","5HT6","5HT7"]

clf_models = {t: joblib.load(f"{t}_clf.pkl") for t in targets}
reg_models = {t: joblib.load(f"{t}_reg.pkl") for t in targets}

tox_model = joblib.load("tox_model.pkl")
compat_model = joblib.load("compat_model.pkl")

# ===============================
# UI
# ===============================
st.title("🧪 AI Drug Discovery Platform")

smiles = st.text_input("Enter SMILES")

selected_targets = st.multiselect("Targets", targets, default=["SERT","DAT"])

run_tox = st.checkbox("Predict Toxicity")
run_comp = st.checkbox("Check Compatibility")

excipient = ""
if run_comp:
    excipient = st.text_input("Excipient SMILES")

# ===============================
# PREDICT
# ===============================
if st.button("Run"):

    fp = smiles_to_fp(smiles)

    if fp is None:
        st.error("Invalid SMILES")
    else:
        st.subheader("IC50 Results")

        for t in selected_targets:
            clf = clf_models[t]
            reg = reg_models[t]

            prob = clf.predict_proba(fp.reshape(1,-1))[0][1]

            if prob > 0.5:
                pic50 = reg.predict(fp.reshape(1,-1))[0]
                ic50 = 10**(-pic50)*1e9

                st.write(f"{t}: Active | pIC50={pic50:.2f} | IC50={ic50:.2f} nM")
            else:
                st.write(f"{t}: Inactive | Confidence={prob:.2f}")

        if run_tox:
            pred = tox_model.predict(fp.reshape(1,-1))[0]
            st.subheader("Toxicity")
            st.success("Toxic" if pred else "Non-toxic")

        if run_comp:
            comp_fp = combine_fp(smiles, excipient)

            if comp_fp is None:
                st.error("Invalid excipient")
            else:
                pred = compat_model.predict(comp_fp.reshape(1,-1))[0]
                st.subheader("Compatibility")
                st.success("Compatible" if pred else "Incompatible")
                