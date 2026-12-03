from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("hasil"); out.mkdir(exist_ok=True)

df = pd.read_csv("data/data_mentah.csv")
df.columns = df.columns.str.strip()

print("Ukuran  :", df.shape)
print("Missing :", df.isnull().sum().sum())
print("Duplikat:", df.duplicated().sum())
print("\nSebaran target:")
print(df["Target"].value_counts())
print((df["Target"].value_counts(normalize=True) * 100).round(1))

# statistik deskriptif -> bahan Tabel di 4.1
df.describe().T.round(3).to_csv(out / "statistik_deskriptif.csv")

# nilai dominan tiap kolom -> bahan alasan membuang fitur
dominan = pd.DataFrame({
    "jumlah_nilai_unik": df.nunique(),
    "porsi_nilai_dominan_%": [round(df[c].value_counts(normalize=True).iloc[0] * 100, 1) for c in df.columns],
}).sort_values("porsi_nilai_dominan_%", ascending=False)
dominan.to_csv(out / "nilai_dominan.csv")
print("\nKolom dengan nilai dominan tertinggi:")
print(dominan.head(8))

# grafik sebaran target -> bahan Gambar di 4.1
hitung = df["Target"].value_counts()
plt.figure(figsize=(5, 4))
plt.bar(hitung.index, hitung.values, color=["#4c72b0", "#dd8452", "#55a868"])
for i, v in enumerate(hitung.values):
    plt.text(i, v + 20, str(v), ha="center")
plt.title("Sebaran Kelas Target")
plt.ylabel("Jumlah mahasiswa")
plt.tight_layout()
plt.savefig(out / "sebaran_target.png", dpi=150)
print("\nSelesai. Hasil tersimpan di folder 'hasil'.")