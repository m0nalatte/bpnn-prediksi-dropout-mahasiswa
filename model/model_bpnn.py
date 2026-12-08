import json, time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

cfg = json.load(open("hasil/config.json", encoding="utf-8"))
FITUR = cfg["skenario"]["C_masuk_sem1_sem2"]      # skenario utama

tr = pd.read_csv("hasil/train_scaled.csv")
X, y = tr[FITUR].values, tr["Target"].values

# validasi diambil dari DATA LATIH (data uji tidak disentuh)
X_fit, X_val, y_fit, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=cfg["seed"])

# parameter yang sama di semua eksperimen (tulis di laporan 3.8)
UMUM = dict(early_stopping=True, alpha=0.01)

# tiga konfigurasi yang dibandingkan (tulis di laporan 3.9)
EKSPERIMEN = {
    "Model 1": dict(hidden_layer_sizes=(8,),         learning_rate_init=0.01,  max_iter=300, batch_size=32),
    "Model 2": dict(hidden_layer_sizes=(16, 8),      learning_rate_init=0.01,  max_iter=300, batch_size=32),
    "Model 3": dict(hidden_layer_sizes=(32, 16, 8),  learning_rate_init=0.001, max_iter=300, batch_size=32),
}

hasil, model_terlatih = [], {}
for nama, p in EKSPERIMEN.items():
    t0 = time.time()
    m = MLPClassifier(activation="relu", solver="adam", random_state=cfg["seed"], **UMUM, **p)
    m.fit(X_fit, y_fit)
    pred = m.predict(X_val)
    hasil.append({
        "Eksperimen": nama,
        "Hidden layer": "-".join(map(str, p["hidden_layer_sizes"])),
        "Learning rate": p["learning_rate_init"],
        "Epoch maks": p["max_iter"],
        "Epoch aktual": m.n_iter_,
        "Batch size": p["batch_size"],
        "Akurasi validasi": round(accuracy_score(y_val, pred), 4),
        "F1 macro validasi": round(f1_score(y_val, pred, average="macro"), 4),
        "Waktu (detik)": round(time.time() - t0, 1),
    })
    model_terlatih[nama] = m

tabel = pd.DataFrame(hasil)
print(tabel.to_string(index=False))
tabel.to_csv("hasil/tabel_eksperimen.csv", index=False)

# kurva loss dan akurasi validasi internal early stopping -> bahan 4.3
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for nama, m in model_terlatih.items():
    ax[0].plot(m.loss_curve_, label=nama)
    ax[1].plot(m.validation_scores_, label=nama)
ax[0].set(title="Kurva loss (data latih)", xlabel="Epoch", ylabel="Loss")
ax[1].set(title="Akurasi validasi internal", xlabel="Epoch", ylabel="Akurasi")
ax[0].legend(); ax[1].legend()
plt.tight_layout()
plt.savefig("hasil/kurva_training.png", dpi=150)

terbaik = tabel.sort_values("F1 macro validasi", ascending=False).iloc[0]["Eksperimen"]
print("\nModel terbaik (berdasarkan validasi):", terbaik)

# latih ulang konfigurasi terbaik pada SELURUH data latih, lalu simpan
final = MLPClassifier(activation="relu", solver="adam",
                      random_state=cfg["seed"], **UMUM, **EKSPERIMEN[terbaik])
final.fit(X, y)
joblib.dump(final, "hasil/model_bpnn_terbaik.pkl")

param = {k: (list(v) if isinstance(v, tuple) else v)
         for k, v in {**UMUM, **EKSPERIMEN[terbaik]}.items()}
json.dump({"nama": terbaik, "parameter": param},
          open("hasil/konfigurasi_terbaik.json", "w", encoding="utf-8"), indent=2)
print("Model dan konfigurasi tersimpan di folder 'hasil'.")