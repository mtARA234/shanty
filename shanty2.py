
import streamlit as st
import numpy as np
import joblib
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

# ===============================
# SETTINGS (MUST MATCH TRAINING)
# ===============================
FP_SIZE = 2048
morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)

def smiles_to_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return np.array(morgan.GetFingerprint(mol))

def combine_fp(s1, s2):
    fp1 = smiles_to_fp(s1)
    fp2 = smiles_to_fp(s2)
    if fp1 is None or fp2 is None:
        return None
    return np.concatenate([fp1, fp2])  # 4096

# ===============================
# LOAD MODELS (ONLY .pkl)
# ===============================
targets = ["SERT","DAT","D2","D3","D4","5HT1A","5HT6","5HT7"]

clf_models = {}
reg_models = {}

for t in targets:
    clf_models[t] = joblib.load(f"{t}_clf.pkl")
    reg_models[t] = joblib.load(f"{t}_reg.pkl")

tox_model = joblib.load("tox_model.pkl")
compat_model = joblib.load("compat_model.pkl")

# ===============================
# UI
# ===============================
st.title("🧪 AI Drug Discovery Platform")

smiles = st.text_input("Enter Drug SMILES")

selected_targets = st.multiselect(
    "Select Targets",
    targets,
    default=["SERT","DAT"]
)

run_tox = st.checkbox("Predict Toxicity")
run_comp = st.checkbox("Check Compatibility")

excipient = ""
if run_comp:
    excipient = st.text_input("Enter Excipient SMILES")

# ===============================
# RUN
# ===============================
if st.button("Predict"):

    fp = smiles_to_fp(smiles)

    if fp is None:
        st.error("Invalid SMILES")
        st.stop()

    st.subheader("📊 IC50 Results")

    for t in selected_targets:
        clf = clf_models[t]
        reg = reg_models[t]

        try:
            prob = clf.predict_proba(fp.reshape(1,-1))[0][1]
        except:
            st.error(f"{t} model mismatch → retrain required")
            continue

        if prob > 0.5:
            pic50 = reg.predict(fp.reshape(1,-1))[0]
            ic50 = 10**(-pic50) * 1e9

            st.success(f"{t}: Active | pIC50={pic50:.2f} | IC50={ic50:.2f} nM")
        else:
            st.warning(f"{t}: Inactive | Confidence={prob:.2f}")

    # ===============================
    # TOXICITY
    # ===============================
    if run_tox:
        try:
            pred = tox_model.predict(fp.reshape(1,-1))[0]
            st.subheader("🧬 Toxicity")
            st.success("Toxic" if pred==1 else "Non-toxic")
        except:
            st.error("Toxicity model mismatch → retrain")

    # ===============================
    # COMPATIBILITY
    # ===============================
    if run_comp:
        comp_fp = combine_fp(smiles, excipient)

        if comp_fp is None:
            st.error("Invalid excipient SMILES")
        else:
            try:
                pred = compat_model.predict(comp_fp.reshape(1,-1))[0]
                st.subheader("⚗️ Compatibility")
                st.success("Compatible" if pred==1 else "Incompatible")
            except:
                st.error("Compatibility model mismatch → retrain")
                