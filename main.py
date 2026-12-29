import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import export_text
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
df = pd.read_csv("pawan.csv")
print(df.shape)
print(df.isnull().sum())
print(df["Label"].value_counts())
#---------------Block 2--------------#
def get_features(smiles):
   mol = Chem.MolFromSmiles(smiles)
   return pd.Series({
      "MolWt":Descriptors.MolWt(mol),
      "TPSA": Descriptors.TPSA(mol),
      "HDonors":Descriptors.NumHDonors(mol),
      "HAcceptors":Descriptors.NumHAcceptors(mol),
      "MolLogP": Descriptors.MolLogP(mol)
   })
x = df["SMILES"].apply(get_features)
y = df["Label"]
print("\nFeatures(x) ki Pehli 5 rows:\n",x.head())
print("\nFeature(x) ki last five lines:\n",x.tail())

#-----------------Block 3 ------------------#
x_train, x_test, y_train, y_test = train_test_split(
   x,y,test_size=0.2,random_state=42,stratify=y
)

print("\nTraining Size:",x_train.shape)
print("testing size:" , x_test.shape)
print("\nTest set mein 1 or 0 ki ginti:\n",y_test.value_counts())

#----------------------Block 4-----------------#
#model banana (max 3 level rules )#
model = RandomForestClassifier(n_estimators=100,max_depth=6,class_weight="balanced",random_state=42)
#model = DecisionTreeClassifier(max_depth=3,class_weight="balanced", random_state=42)
# model ko 24 molecule pr train karna  #
model.fit(x_train, y_train)
print("\nModel training is Complete")
#----------------block 5-------------------------------#
#Model testing #
y_pred =  model.predict(x_test)     # test set par prediction lena#
#accuracy and  confusion check karna #
print("\nTest Accuracy:", accuracy_score(y_test, y_pred) * 100, "%")
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))

#-------------------------------#
#rules = export_text(model, feature_names=list(x.columns))
#print("\nDecision tress rule:\n",rules)



#test karna hai ab#
# Live test: Glucose, Aspirin, aur Caffeine
test_molecules = {
    "Glucose":  "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "Aspirin":  "CC(=O)OC1=CC=CC=C1C(=O)O",
    "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
}

print("\n--- Live Solubility Test ---")
for name, smiles in test_molecules.items():
    features = get_features(smiles).to_frame().T
    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1] * 100  # Soluble hone ka % chance
    result = "Soluble (1)" if pred == 1 else "Insoluble (0)"
    print(f"{name:10s} | LogP: {features['MolLogP'].values[0]:6.2f} | {result:14s} | Soluble Chance: {prob:.1f}%")
joblib.dump(model,"solubility_model.pkl")
print("\nModel saved a 'solubility.pkl'")
