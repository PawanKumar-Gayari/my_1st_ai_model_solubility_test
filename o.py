import joblib
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Saved model ko load karna (pawan.csv ki zaroorat nahi!)
model = joblib.load("solubility_model.pkl")

# 2. Exact wahi 5 features nikalne ka function jo training mein use hua tha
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

# 3. User se SMILES input lena aur predict karna
while True:
    smiles = input("\nMolecule ka SMILES daalein (exit likhkar band karein): ").strip()
    if smiles.lower() == "exit":
        break

    features = get_features(smiles)
    if features is None:
        print("Galat SMILES string hai! Dobara try karein.")
        continue

    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1] * 100
    result = "Soluble (1)" if pred == 1 else "Insoluble (0)"
    print(f"Result: {result} | Soluble Chance: {prob:.1f}%")
