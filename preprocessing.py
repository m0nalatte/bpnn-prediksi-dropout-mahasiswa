from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
out = Path("hasil"); out.mkdir(exist_ok=True)

# ---------- 1. Baca data ----------
df = pd.read_csv("data/data_mentah.csv")
df.columns = df.columns.str.strip()
print("Data awal:", df.shape)

# ---------- 2. Daftar fitur (ubah di sini kalau daftar fitur berubah) ----------
FITUR_MASUK = [
    "Admission grade",
    "Previous qualification (grade)",
    "Age at enrollment",
    "Gender",
    "Scholarship holder",
    "Tuition fees up to date",
    "Debtor",
    "Displaced",
]
FITUR_SEM1 = [
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (evaluations)",
]
FITUR_SEM2 = [
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (evaluations)",
]
SKENARIO = {
    "A_saat_masuk": FITUR_MASUK,
    "B_masuk_sem1": FITUR_MASUK + FITUR_SEM1,
    "C_masuk_sem1_sem2": FITUR_MASUK + FITUR_SEM1 + FITUR_SEM2,
}
FITUR = SKENARIO["C_masuk_sem1_sem2"]

# ---------- 3. Cleaning ----------
print("Missing :", df[FITUR + ["Target"]].isnull().sum().sum())
print("Duplikat:", df.duplicated().sum())
df = df.drop_duplicates().dropna(subset=FITUR + ["Target"])

# ---------- 4. Encoding target ----------
label_map = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
y = df["Target"].map(label_map)
X = df[FITUR].copy()

# ---------- 5. Pembagian data (80:20, stratified) ----------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)
print("Latih:", X_tr.shape, "| Uji:", X_te.shape)

# ---------- 6. Normalisasi (fit di data latih SAJA) ----------
biner = [c for c in FITUR if X[c].nunique() == 2]
skala = [c for c in FITUR if c not in biner]

scaler = StandardScaler().fit(X_tr[skala])

def terapkan(Xb):
    Xs = Xb.copy()
    Xs[skala] = scaler.transform(Xb[skala])
    return Xs

X_tr_s, X_te_s = terapkan(X_tr), terapkan(X_te)

# statistik sebelum dan sesudah -> bahan tabel di 4.2
ringkas = pd.DataFrame({
    "rata2_sebelum": X_tr[skala].mean(),
    "std_sebelum": X_tr[skala].std(),
    "rata2_sesudah": X_tr_s[skala].mean(),
    "std_sesudah": X_tr_s[skala].std(),
}).round(3)
ringkas.to_csv(out / "statistik_normalisasi.csv")

# ---------- 7. Simpan semua keluaran ----------
X_tr.assign(Target=y_tr).to_csv(out / "train_asli.csv", index=False)
X_te.assign(Target=y_te).to_csv(out / "test_asli.csv", index=False)
X_tr_s.assign(Target=y_tr).to_csv(out / "train_scaled.csv", index=False)
X_te_s.assign(Target=y_te).to_csv(out / "test_scaled.csv", index=False)
joblib.dump(scaler, out / "scaler.pkl")

config = {
    "seed": SEED,
    "label_map": label_map,
    "fitur_biner": biner,
    "fitur_diskalakan": skala,
    "skenario": SKENARIO,
}
(out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

print("\nSebaran kelas latih:", y_tr.value_counts(normalize=True).round(3).to_dict())
print("Sebaran kelas uji  :", y_te.value_counts(normalize=True).round(3).to_dict())
print("Fitur biner (tidak diskalakan):", biner)
print("\nSelesai. Semua file ada di folder 'hasil'.")