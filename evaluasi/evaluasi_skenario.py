import json
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score

cfg = json.load(open("hasil/config.json", encoding="utf-8"))
best = json.load(open("hasil/konfigurasi_terbaik.json", encoding="utf-8"))
param = {k: (tuple(v) if isinstance(v, list) else v) for k, v in best["parameter"].items()}

tr = pd.read_csv("hasil/train_scaled.csv")
te = pd.read_csv("hasil/test_scaled.csv")

baris = []
for nama, fitur in cfg["skenario"].items():
    m = MLPClassifier(activation="relu", solver="adam", random_state=cfg["seed"], **param)
    m.fit(tr[fitur], tr["Target"])
    pred = m.predict(te[fitur])
    baris.append({
        "Skenario": nama,
        "Jumlah fitur": len(fitur),
        "Akurasi uji": round(accuracy_score(te["Target"], pred), 4),
        "F1 macro uji": round(f1_score(te["Target"], pred, average="macro"), 4),
    })

tabel = pd.DataFrame(baris)
print("Konfigurasi dipakai:", best["nama"])
print(tabel.to_string(index=False))
tabel.to_csv("hasil/perbandingan_skenario.csv", index=False)