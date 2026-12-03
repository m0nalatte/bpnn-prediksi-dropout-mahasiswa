from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

folder = Path("data")
folder.mkdir(exist_ok=True)

ds = fetch_ucirepo(id=697)

df = ds.data.features.copy()
df["Target"] = ds.data.targets["Target"]
df.columns = df.columns.str.strip()

df.to_csv(folder / "data_mentah.csv", index=False)
ds.variables.to_csv(folder / "deskripsi_variabel.csv", index=False)

print("Ukuran data :", df.shape)
print("Missing     :", df.isnull().sum().sum())
print("Duplikat    :", df.duplicated().sum())
print(df["Target"].value_counts())