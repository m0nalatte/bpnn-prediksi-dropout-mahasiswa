"""
Aplikasi Streamlit: Prediksi Dropout dan Keberhasilan Akademik Mahasiswa (BPNN)
Project 3 Data Sains, Teknik Informatika, UMRAH.

Jalankan:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.neural_network import MLPClassifier

BASE = Path(__file__).parent
HASIL = BASE / "hasil"

KELAS = ["Dropout", "Enrolled", "Graduate"]
KELAS_ID = {"Dropout": "Putus kuliah (Dropout)",
            "Enrolled": "Masih aktif (Enrolled)",
            "Graduate": "Lulus (Graduate)"}
WARNA = {"Dropout": "#d1495b", "Enrolled": "#edae49", "Graduate": "#2e86ab"}

LABEL_ID = {
    "Admission grade": "Nilai penerimaan (0-200)",
    "Previous qualification (grade)": "Nilai kualifikasi sebelumnya (0-200)",
    "Age at enrollment": "Usia saat mendaftar",
    "Gender": "Jenis kelamin",
    "Scholarship holder": "Penerima beasiswa",
    "Tuition fees up to date": "SPP lunas tepat waktu",
    "Debtor": "Memiliki tunggakan",
    "Curricular units 1st sem (approved)": "Mata kuliah lulus - Sem 1",
    "Curricular units 1st sem (grade)": "Rata-rata nilai - Sem 1 (0-20)",
    "Curricular units 1st sem (evaluations)": "Jumlah evaluasi - Sem 1",
    "Curricular units 2nd sem (approved)": "Mata kuliah lulus - Sem 2",
    "Curricular units 2nd sem (grade)": "Rata-rata nilai - Sem 2 (0-20)",
    "Curricular units 2nd sem (evaluations)": "Jumlah evaluasi - Sem 2",
}

st.set_page_config(page_title="Prediksi Dropout Mahasiswa (BPNN)",
                   page_icon="🎓", layout="wide")


# ----------------------------------------------------------------------------
# Pemuatan data & model (di-cache)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def muat_artefak():
    cfg = json.loads((HASIL / "config.json").read_text(encoding="utf-8"))
    fitur = cfg["skenario"]["C_masuk_sem1_sem2"]
    scaler = joblib.load(HASIL / "scaler.pkl")
    try:
        model = joblib.load(HASIL / "model_bpnn_terbaik.pkl")
        model.predict_proba(np.zeros((1, len(fitur))))  # uji kompatibilitas versi
    except Exception:
        # Jika versi scikit-learn berbeda dan pickle tak bisa dibaca,
        # latih ulang dengan konfigurasi terbaik yang sama.
        kb = json.loads((HASIL / "konfigurasi_terbaik.json").read_text(encoding="utf-8"))
        p = kb["parameter"]
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        tr = pd.read_csv(HASIL / "train_scaled.csv")
        model = MLPClassifier(activation="relu", solver="adam",
                              random_state=cfg["seed"], **p)
        model.fit(tr[fitur].values, tr["Target"].values)
    return cfg, fitur, scaler, model


@st.cache_data
def muat_tabel():
    d = {}
    for f in ["train_asli", "test_asli", "test_scaled", "perbandingan_model",
              "perbandingan_skenario", "tabel_eksperimen", "laporan_per_kelas",
              "statistik_deskriptif", "statistik_normalisasi"]:
        p = HASIL / f"{f}.csv"
        d[f] = pd.read_csv(p, index_col=0) if f in (
            "laporan_per_kelas", "statistik_deskriptif", "statistik_normalisasi"
        ) else pd.read_csv(p)
    d["mentah"] = pd.read_csv(BASE / "data" / "data_mentah.csv")
    return d


cfg, FITUR, scaler, model = muat_artefak()
T = muat_tabel()
BINER = cfg["fitur_biner"]
SKALA = cfg["fitur_diskalakan"]


def skalakan(df_asli: pd.DataFrame) -> pd.DataFrame:
    """Terapkan normalisasi yang sama dengan data latih."""
    X = df_asli[FITUR].astype(float).copy()
    X[SKALA] = scaler.transform(X[SKALA])
    return X


def prediksi(df_asli: pd.DataFrame):
    proba = model.predict_proba(skalakan(df_asli).values)
    idx = proba.argmax(axis=1)
    return np.array(KELAS)[idx], proba


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("🎓 Prediksi Dropout")
st.sidebar.caption("Backpropagation Neural Network (BPNN)")
halaman = st.sidebar.radio(
    "Menu",
    ["🏠 Beranda", "🧍 Prediksi Individu", "📂 Prediksi Batch (CSV)",
     "📊 Eksplorasi Data", "📈 Evaluasi Model"],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Dataset: *Predict Students' Dropout and Academic Success* (UCI, "
    "DOI 10.24432/C5MC89, CC BY 4.0).\n\n"
    "Project 3 Data Sains - Teknik Informatika, UMRAH."
)


# ----------------------------------------------------------------------------
# 1. Beranda
# ----------------------------------------------------------------------------
if halaman == "🏠 Beranda":
    st.title("Prediksi Dropout dan Keberhasilan Akademik Mahasiswa")
    st.write(
        "Aplikasi ini memprediksi apakah seorang mahasiswa akan **Dropout**, "
        "**tetap terdaftar (Enrolled)**, atau **Lulus (Graduate)** menggunakan "
        "model *Backpropagation Neural Network* dengan 13 fitur: data saat masuk, "
        "performa semester 1 dan semester 2."
    )

    te = T["test_asli"]
    pred_te = model.predict(skalakan(te).values)
    y_te = te["Target"].values
    acc = accuracy_score(y_te, pred_te)
    f1m = f1_score(y_te, pred_te, average="macro")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah data", f"{len(T['mentah']):,}")
    c2.metric("Jumlah fitur model", len(FITUR))
    c3.metric("Akurasi (data uji)", f"{acc:.2%}")
    c4.metric("F1 macro (data uji)", f"{f1m:.3f}")

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Sebaran kelas target")
        cnt = T["mentah"]["Target"].value_counts().reindex(KELAS).reset_index()
        cnt.columns = ["Kelas", "Jumlah"]
        fig = px.pie(cnt, names="Kelas", values="Jumlah", hole=0.45,
                     color="Kelas", color_discrete_map=WARNA)
        fig.update_layout(margin=dict(t=10, b=10), height=340)
        st.plotly_chart(fig, width="stretch")
    with kanan:
        st.subheader("Arsitektur model")
        kb = json.loads((HASIL / "konfigurasi_terbaik.json").read_text(encoding="utf-8"))
        p = kb["parameter"]
        arsitektur = [len(FITUR)] + list(p["hidden_layer_sizes"]) + [3]
        st.markdown(
            f"- **Model terbaik:** {kb['nama']}\n"
            f"- **Layer:** {' → '.join(map(str, arsitektur))} (input → hidden → output)\n"
            f"- **Aktivasi:** ReLU, **optimizer:** Adam\n"
            f"- **Learning rate:** {p['learning_rate_init']}, "
            f"**batch size:** {p['batch_size']}, **alpha (L2):** {p['alpha']}\n"
            f"- **Early stopping:** {'ya' if p['early_stopping'] else 'tidak'}"
        )
        st.info("Gunakan menu di kiri untuk mencoba prediksi satu mahasiswa, "
                "prediksi massal dari CSV, melihat eksplorasi data, dan evaluasi model.")

    st.warning(
        "Hasil prediksi adalah **alat bantu** untuk deteksi dini, bukan keputusan "
        "final. Kelas *Enrolled* paling sulit dibedakan (F1 ≈ 0,43), sehingga "
        "prediksi untuk kelas ini perlu dibaca dengan hati-hati."
    )


# ----------------------------------------------------------------------------
# 2. Prediksi individu
# ----------------------------------------------------------------------------
elif halaman == "🧍 Prediksi Individu":
    st.title("Prediksi Individu")
    st.caption("Isi data mahasiswa, lalu klik **Prediksi**.")

    tr = T["train_asli"]
    with st.form("form"):
        st.subheader("Data saat masuk")
        a, b, c = st.columns(3)
        adm = a.slider(LABEL_ID["Admission grade"], 0.0, 200.0, 127.0, 0.1)
        prev = b.slider(LABEL_ID["Previous qualification (grade)"], 0.0, 200.0, 133.0, 0.1)
        usia = c.number_input(LABEL_ID["Age at enrollment"], 17, 70, 20)
        d, e, f, g = st.columns(4)
        gender = d.selectbox(LABEL_ID["Gender"], ["Perempuan", "Laki-laki"])
        beasiswa = e.selectbox(LABEL_ID["Scholarship holder"], ["Tidak", "Ya"])
        spp = f.selectbox(LABEL_ID["Tuition fees up to date"], ["Ya", "Tidak"])
        debtor = g.selectbox(LABEL_ID["Debtor"], ["Tidak", "Ya"])

        st.subheader("Performa semester 1")
        h, i, j = st.columns(3)
        s1_ok = h.number_input(LABEL_ID["Curricular units 1st sem (approved)"], 0, 30, 5)
        s1_gr = i.slider(LABEL_ID["Curricular units 1st sem (grade)"], 0.0, 20.0, 12.0, 0.1)
        s1_ev = j.number_input(LABEL_ID["Curricular units 1st sem (evaluations)"], 0, 50, 8)

        st.subheader("Performa semester 2")
        k, l, m_ = st.columns(3)
        s2_ok = k.number_input(LABEL_ID["Curricular units 2nd sem (approved)"], 0, 30, 5)
        s2_gr = l.slider(LABEL_ID["Curricular units 2nd sem (grade)"], 0.0, 20.0, 12.0, 0.1)
        s2_ev = m_.number_input(LABEL_ID["Curricular units 2nd sem (evaluations)"], 0, 50, 8)

        kirim = st.form_submit_button("🔮 Prediksi", type="primary")

    if kirim:
        baris = pd.DataFrame([{
            "Admission grade": adm, "Previous qualification (grade)": prev,
            "Age at enrollment": usia,
            "Gender": int(gender == "Laki-laki"),
            "Scholarship holder": int(beasiswa == "Ya"),
            "Tuition fees up to date": int(spp == "Ya"),
            "Debtor": int(debtor == "Ya"),
            "Curricular units 1st sem (approved)": s1_ok,
            "Curricular units 1st sem (grade)": s1_gr,
            "Curricular units 1st sem (evaluations)": s1_ev,
            "Curricular units 2nd sem (approved)": s2_ok,
            "Curricular units 2nd sem (grade)": s2_gr,
            "Curricular units 2nd sem (evaluations)": s2_ev,
        }])
        label, proba = prediksi(baris)
        label, proba = label[0], proba[0]
        p_drop = proba[0]

        st.markdown("---")
        r1, r2, r3 = st.columns([1.1, 1.3, 1.3])
        with r1:
            st.subheader("Hasil")
            st.markdown(
                f"<div style='padding:18px;border-radius:12px;background:{WARNA[label]}22;"
                f"border:2px solid {WARNA[label]};text-align:center'>"
                f"<div style='font-size:14px;color:#555'>Prediksi</div>"
                f"<div style='font-size:28px;font-weight:700;color:{WARNA[label]}'>{label}</div>"
                f"<div style='font-size:14px'>{KELAS_ID[label]}</div>"
                f"<div style='font-size:14px;margin-top:6px'>Keyakinan: {proba.max():.1%}</div>"
                f"</div>", unsafe_allow_html=True)
            risiko = "Tinggi" if p_drop >= 0.6 else "Sedang" if p_drop >= 0.3 else "Rendah"
            st.metric("Risiko dropout", f"{p_drop:.1%}", risiko, delta_color="off")

        with r2:
            st.subheader("Probabilitas tiap kelas")
            fig = go.Figure(go.Bar(
                x=proba, y=KELAS, orientation="h",
                marker_color=[WARNA[k] for k in KELAS],
                text=[f"{v:.1%}" for v in proba], textposition="outside"))
            fig.update_xaxes(range=[0, 1.15], tickformat=".0%")
            fig.update_layout(height=280, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

        with r3:
            st.subheader("Indikator risiko dropout")
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p_drop * 100,
                number={"suffix": "%"},
                gauge={"axis": {"range": [0, 100]},
                       "bar": {"color": WARNA["Dropout"]},
                       "steps": [{"range": [0, 30], "color": "#e8f4ea"},
                                 {"range": [30, 60], "color": "#fdf2d6"},
                                 {"range": [60, 100], "color": "#f8dcdf"}]}))
            fig.update_layout(height=280, margin=dict(t=30, b=10, l=20, r=20))
            st.plotly_chart(fig, width="stretch")

        # Perbandingan dengan rata-rata tiap kelas (data latih)
        st.subheader("Posisi mahasiswa dibanding rata-rata tiap kelas")
        num = ["Admission grade", "Previous qualification (grade)",
               "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
               "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)"]
        rata = tr.groupby("Target")[num].mean()
        rata.index = KELAS
        sd = tr[num].std()
        mu = tr[num].mean()
        z = pd.DataFrame({"Mahasiswa ini": (baris[num].iloc[0] - mu) / sd})
        for k in KELAS:
            z[f"Rata-rata {k}"] = (rata.loc[k] - mu) / sd
        z.index = [LABEL_ID[i] for i in z.index]
        zl = z.reset_index().melt(id_vars="index", var_name="Kelompok", value_name="Skor z")
        warna_g = {"Mahasiswa ini": "#222222",
                   **{f"Rata-rata {k}": WARNA[k] for k in KELAS}}
        fig = px.bar(zl, x="index", y="Skor z", color="Kelompok", barmode="group",
                     color_discrete_map=warna_g)
        fig.update_layout(xaxis_title="", height=380, margin=dict(t=10),
                          yaxis_title="Simpangan baku dari rata-rata seluruh mahasiswa")
        st.plotly_chart(fig, width="stretch")

        with st.expander("Data yang dimasukkan"):
            st.dataframe(baris.rename(columns=LABEL_ID).T.rename(columns={0: "Nilai"}))


# ----------------------------------------------------------------------------
# 3. Prediksi batch
# ----------------------------------------------------------------------------
elif halaman == "📂 Prediksi Batch (CSV)":
    st.title("Prediksi Batch dari CSV")
    st.write("Unggah file CSV berisi 13 kolom fitur (nama kolom sama persis dengan "
             "dataset asli). Kolom lain, termasuk `Target`, akan diabaikan.")

    contoh = T["test_asli"][FITUR].head(10)
    st.download_button("⬇️ Unduh template CSV (10 contoh baris)",
                       contoh.to_csv(index=False).encode("utf-8"),
                       "template_prediksi.csv", "text/csv")

    sumber = st.radio("Sumber data", ["Unggah CSV", "Pakai data uji (contoh)"], horizontal=True)
    df_in = None
    if sumber == "Unggah CSV":
        up = st.file_uploader("File CSV", type="csv")
        if up is not None:
            try:
                df_in = pd.read_csv(up)
                df_in.columns = df_in.columns.str.strip()
            except Exception as e:
                st.error(f"Gagal membaca CSV: {e}")
    else:
        df_in = T["test_asli"].copy()

    if df_in is not None:
        hilang = [c for c in FITUR if c not in df_in.columns]
        if hilang:
            st.error("Kolom berikut tidak ditemukan: " + ", ".join(hilang))
        elif df_in[FITUR].isnull().any().any():
            st.error("Ada nilai kosong pada kolom fitur. Lengkapi dulu datanya.")
        else:
            label, proba = prediksi(df_in)
            out = df_in.copy()
            out["Prediksi"] = label
            for i, k in enumerate(KELAS):
                out[f"P({k})"] = proba[:, i].round(4)
            out["Risiko dropout"] = pd.cut(
                proba[:, 0], [-0.01, 0.3, 0.6, 1.01], labels=["Rendah", "Sedang", "Tinggi"])

            st.success(f"{len(out):,} baris berhasil diprediksi.")
            c1, c2 = st.columns(2)
            with c1:
                cnt = out["Prediksi"].value_counts().reindex(KELAS).fillna(0).reset_index()
                cnt.columns = ["Kelas", "Jumlah"]
                fig = px.bar(cnt, x="Kelas", y="Jumlah", color="Kelas",
                             color_discrete_map=WARNA, text="Jumlah")
                fig.update_layout(showlegend=False, height=320, title="Hasil prediksi")
                st.plotly_chart(fig, width="stretch")
            with c2:
                rk = out["Risiko dropout"].value_counts().reindex(
                    ["Rendah", "Sedang", "Tinggi"]).fillna(0).reset_index()
                rk.columns = ["Risiko", "Jumlah"]
                fig = px.pie(rk, names="Risiko", values="Jumlah", hole=0.45, color="Risiko",
                             color_discrete_map={"Rendah": "#2e86ab", "Sedang": "#edae49",
                                                 "Tinggi": "#d1495b"})
                fig.update_layout(height=320, title="Tingkat risiko dropout")
                st.plotly_chart(fig, width="stretch")

            if "Target" in df_in.columns and set(df_in["Target"].unique()) <= {0, 1, 2}:
                benar = (pd.Series(label).map({k: i for i, k in enumerate(KELAS)}).values
                         == df_in["Target"].values).mean()
                st.info(f"Kolom `Target` terdeteksi (0=Dropout, 1=Enrolled, 2=Graduate). "
                        f"Akurasi pada file ini: **{benar:.2%}**")

            tampil = ["Prediksi", "Risiko dropout"] + [f"P({k})" for k in KELAS]
            st.dataframe(out[tampil + FITUR], width="stretch", height=380)
            st.download_button("⬇️ Unduh hasil prediksi (CSV)",
                               out.to_csv(index=False).encode("utf-8"),
                               "hasil_prediksi.csv", "text/csv", type="primary")


# ----------------------------------------------------------------------------
# 4. Eksplorasi data
# ----------------------------------------------------------------------------
elif halaman == "📊 Eksplorasi Data":
    st.title("Eksplorasi Data")
    raw = T["mentah"].copy()
    raw.columns = raw.columns.str.strip()

    t1, t2, t3, t4 = st.tabs(["Distribusi fitur", "Perbandingan antar kelas",
                              "Korelasi", "Statistik"])
    with t1:
        fitur = st.selectbox("Pilih fitur", FITUR, format_func=lambda c: LABEL_ID.get(c, c))
        if fitur in BINER:
            tab = raw.groupby([fitur, "Target"]).size().reset_index(name="Jumlah")
            fig = px.bar(tab, x=fitur, y="Jumlah", color="Target", barmode="group",
                         color_discrete_map=WARNA, category_orders={"Target": KELAS})
            fig.update_xaxes(tickvals=[0, 1])
        else:
            fig = px.histogram(raw, x=fitur, color="Target", nbins=40, barmode="overlay",
                               opacity=0.65, color_discrete_map=WARNA,
                               category_orders={"Target": KELAS})
        fig.update_layout(height=420, xaxis_title=LABEL_ID.get(fitur, fitur))
        st.plotly_chart(fig, width="stretch")

    with t2:
        num = [c for c in FITUR if c not in BINER]
        fitur2 = st.selectbox("Fitur numerik", num, format_func=lambda c: LABEL_ID.get(c, c),
                              key="box")
        fig = px.box(raw, x="Target", y=fitur2, color="Target", color_discrete_map=WARNA,
                     category_orders={"Target": KELAS})
        fig.update_layout(height=420, showlegend=False, yaxis_title=LABEL_ID.get(fitur2, fitur2))
        st.plotly_chart(fig, width="stretch")

        st.subheader("Persentase dropout berdasarkan fitur biner")
        baris = []
        for f in BINER:
            for v in [0, 1]:
                s = raw[raw[f] == v]
                baris.append({"Fitur": LABEL_ID[f], "Nilai": "Ya/Laki-laki" if v else "Tidak/Perempuan",
                              "% Dropout": (s["Target"] == "Dropout").mean() * 100})
        fig = px.bar(pd.DataFrame(baris), x="Fitur", y="% Dropout", color="Nilai",
                     barmode="group", color_discrete_sequence=["#9aa5b1", "#d1495b"])
        fig.update_layout(height=380, xaxis_title="")
        st.plotly_chart(fig, width="stretch")

    with t3:
        d = raw[FITUR].copy()
        d["Target (0/1/2)"] = raw["Target"].map(cfg["label_map"])
        corr = d.corr().round(2)
        corr.index = [LABEL_ID.get(c, c) for c in corr.index]
        corr.columns = corr.index
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(height=700)
        st.plotly_chart(fig, width="stretch")
        st.caption("Fitur performa semester (mata kuliah lulus & nilai) paling berkorelasi dengan target.")

    with t4:
        st.subheader("Statistik deskriptif (fitur model)")
        sd = T["statistik_deskriptif"]
        st.dataframe(sd.loc[[c for c in FITUR if c in sd.index]], width="stretch")
        st.subheader("Statistik sebelum & sesudah normalisasi")
        st.dataframe(T["statistik_normalisasi"], width="stretch")
        with st.expander("Data mentah (50 baris pertama)"):
            st.dataframe(raw.head(50))


# ----------------------------------------------------------------------------
# 5. Evaluasi model
# ----------------------------------------------------------------------------
elif halaman == "📈 Evaluasi Model":
    st.title("Evaluasi Model")
    te_a, te_s = T["test_asli"], T["test_scaled"]
    y_te = te_s["Target"].values
    pred = model.predict(te_s[FITUR].values)

    p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
    c = st.columns(4)
    c[0].metric("Akurasi", f"{accuracy_score(y_te, pred):.2%}")
    c[1].metric("Precision (macro)", f"{p:.3f}")
    c[2].metric("Recall (macro)", f"{r:.3f}")
    c[3].metric("F1 (macro)", f"{f:.3f}")

    t1, t2, t3, t4, t5 = st.tabs(["Confusion matrix", "Per kelas", "Perbandingan",
                                  "Eksperimen & training", "Fitur terpenting"])
    with t1:
        cm = confusion_matrix(y_te, pred)
        norm = st.toggle("Tampilkan persentase per baris (recall)", value=False)
        z = cm / cm.sum(axis=1, keepdims=True) if norm else cm
        fig = px.imshow(z, x=KELAS, y=KELAS, text_auto=".1%" if norm else True,
                        color_continuous_scale="Blues", aspect="auto",
                        labels=dict(x="Prediksi", y="Aktual", color=""))
        fig.update_layout(height=470)
        st.plotly_chart(fig, width="stretch")

    with t2:
        lap = T["laporan_per_kelas"]
        kelas_df = lap.loc[KELAS, ["precision", "recall", "f1-score"]].reset_index()
        kelas_df = kelas_df.rename(columns={"index": "Kelas"}).melt(
            id_vars="Kelas", var_name="Metrik", value_name="Nilai")
        fig = px.bar(kelas_df, x="Kelas", y="Nilai", color="Metrik", barmode="group",
                     text_auto=".2f", color_discrete_sequence=["#2e86ab", "#edae49", "#d1495b"])
        fig.update_layout(height=400, yaxis_range=[0, 1])
        st.plotly_chart(fig, width="stretch")
        st.dataframe(lap, width="stretch")
        st.caption("Kelas *Enrolled* sulit diprediksi karena statusnya transisional "
                   "dan jumlah datanya paling sedikit.")

    with t3:
        a, b = st.columns(2)
        with a:
            st.subheader("BPNN vs model pembanding")
            pm = T["perbandingan_model"].melt(id_vars="Model", var_name="Metrik", value_name="Nilai")
            fig = px.bar(pm, x="Metrik", y="Nilai", color="Model", barmode="group",
                         text_auto=".3f")
            fig.update_layout(height=420, yaxis_range=[0, 1], xaxis_title="")
            st.plotly_chart(fig, width="stretch")
        with b:
            st.subheader("Skenario fitur")
            ps = T["perbandingan_skenario"]
            fig = go.Figure()
            fig.add_bar(x=ps["Skenario"], y=ps["Akurasi uji"], name="Akurasi",
                        text=ps["Akurasi uji"].round(3), marker_color="#2e86ab")
            fig.add_bar(x=ps["Skenario"], y=ps["F1 macro uji"], name="F1 macro",
                        text=ps["F1 macro uji"].round(3), marker_color="#d1495b")
            fig.update_layout(height=420, barmode="group", yaxis_range=[0, 1])
            st.plotly_chart(fig, width="stretch")
        st.dataframe(T["perbandingan_model"], hide_index=True, width="stretch")
        st.caption("Skenario A = data saat masuk (7 fitur), B = + semester 1 (10), "
                   "C = + semester 2 (13). Semakin banyak data semester, semakin akurat.")

    with t4:
        st.subheader("Tabel eksperimen (data validasi)")
        st.dataframe(T["tabel_eksperimen"], hide_index=True, width="stretch")
        kurva = HASIL / "kurva_training.png"
        if kurva.exists():
            st.image(str(kurva), caption="Kurva loss dan akurasi validasi internal")

    with t5:
        @st.cache_data(show_spinner="Menghitung permutation importance...")
        def hitung_pi():
            hasil = permutation_importance(
                model, te_s[FITUR].values, y_te, scoring="f1_macro",
                n_repeats=10, random_state=cfg["seed"])
            return pd.DataFrame({"Fitur": [LABEL_ID[c] for c in FITUR],
                                 "Penurunan F1": hasil.importances_mean,
                                 "Std": hasil.importances_std}
                                ).sort_values("Penurunan F1")
        pi = hitung_pi()
        fig = px.bar(pi, x="Penurunan F1", y="Fitur", orientation="h", error_x="Std",
                     color_discrete_sequence=["#2e86ab"])
        fig.update_layout(height=520)
        st.plotly_chart(fig, width="stretch")
        st.caption("Permutation importance pada data uji: seberapa besar F1 macro turun "
                   "ketika nilai satu fitur diacak.")
