import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Real 1,128 molecules ka dataset load karein
df = pd.read_csv("esol_raw.csv")

# 2. Exact aapke pawan.csv wale 4 columns banayein
rows = []
for _, row in df.iterrows():
    name = row["Compound ID"]
    smiles = row["smiles"]
    log_s = row["measured log solubility in mols per litre"]
    
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        continue
        
    mw = Descriptors.MolWt(mol)
    
    # logS (mol/L) ko g/100mL mein convert karne ka formula:
    # (10 ** logS) mol/L * MW (g/mol) = g/L  -->  / 10 = g/100mL
    sol_g_100ml = round(((10 ** log_s) * mw) / 10, 4)
    
    # Aapka 5 g/100mL rule: >= 5.0 ho to 1, warna 0
    label = 1 if sol_g_100ml >= 5.0 else 0
    
    rows.append({
        "Name": name,
        "SMILES": smiles,
        "Solubility_g_100mL": sol_g_100ml,
        "Label": label
    })

# 3. Nayi CSV file save karein
out_df = pd.DataFrame(rows)
out_df.to_csv("pawan_1000.csv", index=False)

print("Done! Total molecules:", len(out_df))
print("\nLabel Balance:\n", out_df["Label"].value_counts())
print("\nPehli 5 rows:\n", out_df.head())
