import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)

cfg = json.load(open("hasil/config.json", encoding="utf-8"))
FITUR = cfg["skenario"]["C_masuk_sem1_sem2"]
KELAS = ["Dropout", "Enrolled", "Graduate"]

tr = pd.read_csv("hasil/train_scaled.csv")
te = pd.read_csv("hasil/test_scaled.csv")
X_tr, y_tr = tr[FITUR], tr["Target"]
X_te, y_te = te[FITUR], te["Target"]

bpnn = joblib.load("hasil/model_bpnn_terbaik.pkl")
model = {
    "BPNN (terbaik)": bpnn,
    "Regresi Logistik": LogisticRegression(max_iter=1000).fit(X_tr, y_tr),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=cfg["seed"]).fit(X_tr, y_tr),
}

baris = []
for nama, m in model.items():
    pred = m.predict(X_te)
    p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
    baris.append({"Model": nama, "Akurasi": round(accuracy_score(y_te, pred), 4),
                  "Precision (macro)": round(p, 4), "Recall (macro)": round(r, 4),
                  "F1 (macro)": round(f, 4)})
tabel = pd.DataFrame(baris)
print(tabel.to_string(index=False))
tabel.to_csv("hasil/perbandingan_model.csv", index=False)

# laporan per kelas + confusion matrix untuk BPNN
pred = bpnn.predict(X_te)
print("\n", classification_report(y_te, pred, target_names=KELAS, zero_division=0))
ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=KELAS).plot(cmap="Blues")
plt.title("Confusion Matrix BPNN (data uji)")
plt.tight_layout()
plt.savefig("hasil/confusion_matrix_bpnn.png", dpi=150)
laporan = classification_report(y_te, pred, target_names=KELAS,
                                zero_division=0, output_dict=True)
pd.DataFrame(laporan).T.round(4).to_csv("hasil/laporan_per_kelas.csv")