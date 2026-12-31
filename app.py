import json
import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
import sklearn
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ==============================================================
# KONFIGURASI HALAMAN & GAYA ADAPTIF (DARK / LIGHT MODE)
# ==============================================================
st.set_page_config(
    page_title="Prediksi Risiko Diabetes Melitus: Random Forest vs XGBoost",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

.hero-banner {
    background: linear-gradient(135deg, #0F2027 0%, #203A43 50%, #2C5364 100%);
    padding: 1.8rem 2.1rem;
    border-radius: 16px;
    color: #FFFFFF;
    margin-bottom: 1.4rem;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.18);
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    padding: 0.28rem 0.8rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.4px;
    margin-bottom: 0.65rem;
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    margin: 0 0 0.35rem 0;
    line-height: 1.25;
}
.hero-subtitle {
    font-size: 0.94rem;
    color: #D9E6EC;
    margin: 0;
}

.metric-card {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.2);
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    border-top: 4px solid #2C5364;
    margin-bottom: 0.8rem;
}
.metric-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--text-color);
    opacity: 0.72;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-size: 1.45rem;
    font-weight: 800;
    color: var(--text-color);
    margin: 0;
}
.metric-sub {
    font-size: 0.75rem;
    color: var(--text-color);
    opacity: 0.65;
    margin-top: 0.2rem;
}

.pred-box {
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background-color: var(--secondary-background-color);
    margin-bottom: 1rem;
}
</style>
""",
    unsafe_allow_html=True,
)

# ==============================================================
# HELPER KOMPATIBILITAS VERSI STREAMLIT
# ==============================================================
def tampil_df(data_obj, **kwargs):
    try:
        st.dataframe(data_obj, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(data_obj, use_container_width=True, **kwargs)


def tampil_plot(fig_obj):
    try:
        st.plotly_chart(fig_obj, width="stretch")
    except TypeError:
        st.plotly_chart(fig_obj, use_container_width=True)


# ==============================================================
# KONSTANTA & LABEL BAHASA INDONESIA
# ==============================================================
NAMA = {
    "gender": "Jenis kelamin",
    "age": "Usia (tahun)",
    "hypertension": "Tekanan darah tinggi",
    "heart_disease": "Penyakit jantung",
    "smoking_history": "Riwayat merokok",
    "bmi": "Indeks massa tubuh (BMI)",
    "HbA1c_level": "Rata-rata gula darah 2-3 bulan (HbA1c)",
    "blood_glucose_level": "Gula darah saat diperiksa",
    "diabetes": "Diabetes",
}

ISI = {
    "Female": "Perempuan",
    "Male": "Laki-laki",
    "No Info": "Tidak ada data",
    "never": "Tidak pernah",
    "former": "Dulu perokok",
    "current": "Masih merokok",
    "not current": "Sedang tidak merokok",
    "ever": "Pernah merokok",
}

METRIK = {
    "Akurasi": "Akurasi (Tebakan benar keseluruhan)",
    "Precision": "Precision (Ketepatan tebakan diabetes)",
    "Recall": "Recall (Penderita yang terdeteksi)",
    "F1-Score": "F1-Score (Gabungan Precision & Recall)",
    "ROC-AUC": "ROC-AUC (Kemampuan membedakan kelas)",
    "PR-AUC": "PR-AUC (Average Precision pada data timpang)",
}

WARNA_MODEL = {"Random Forest": "#2E7D32", "XGBoost": "#1F4E78"}
WARNA_RISIKO = {"Berisiko Tinggi": "#C62828", "Berisiko Rendah": "#2E7D32"}

FITUR_LENGKAP = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]
FITUR_NON_LAB_DEFAULT = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
]


def saran_tindak_lanjut(pos_rf: bool, pos_xgb: bool, pakai_lab: bool) -> str:
    if pos_rf and pos_xgb:
        if not pakai_lab:
            return (
                "Kedua model skrining non-lab menandai skor di atas ambang. Disarankan melakukan pemeriksaan "
                "laboratorium (gula darah puasa & HbA1c) untuk memastikan kondisi."
            )
        return (
            "Kedua model menandai skor di atas ambang klasifikasi. Disarankan berkonsultasi ke fasilitas "
            "kesehatan untuk konfirmasi medis lebih lanjut."
        )
    if pos_rf or pos_xgb:
        return (
            "Salah satu model menandai skor di atas ambang klasifikasi. Disarankan memantau pola makan, "
            "rutin beraktivitas fisik, dan melakukan pemeriksaan gula darah berkala."
        )
    return (
        "Kedua model menandai skor di bawah ambang klasifikasi. Pertahankan gaya hidup sehat "
        "dan pemeriksaan kesehatan rutin."
    )


# ==============================================================
# FALLBACK LINTAS-VERSI (ANTI ERROR CINIT / PICKLE MISMATCH)
# ==============================================================
def _muat_csv_bersih():
    df_raw = pd.read_csv("diabetes_prediction_dataset.csv")
    df_clean = df_raw.drop_duplicates()
    df_clean = df_clean[df_clean["gender"] != "Other"].reset_index(drop=True)
    X = df_clean[FITUR_LENGKAP].copy()
    y = df_clean["diabetes"].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    df_uji_clean = df_clean.loc[X_test.index].copy()
    return df_clean, df_uji_clean, X_train, X_test, y_train, y_test


def _latih_ulang_pipeline():
    _, _, X_train, _, y_train, _ = _muat_csv_bersih()
    num_full = ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"]
    num_nl = ["age", "hypertension", "heart_disease", "bmi"]
    cat_cols = ["gender", "smoking_history"]
    scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())

    def buat_prep(n_cols):
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), n_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ],
            remainder="drop",
        )

    rf_full = Pipeline([
        ("prep", buat_prep(num_full)),
        ("model", RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=20, min_samples_split=30,
            max_features=0.5, class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ]).fit(X_train, y_train)

    xgb_full = Pipeline([
        ("prep", buat_prep(num_full)),
        ("model", XGBClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.08, min_child_weight=5,
            subsample=0.85, colsample_bytree=0.85, scale_pos_weight=scale_pos,
            tree_method="hist", eval_metric="logloss", random_state=42, n_jobs=-1,
        )),
    ]).fit(X_train, y_train)

    X_train_nl = X_train[FITUR_NON_LAB_DEFAULT]
    rf_nl = Pipeline([
        ("prep", buat_prep(num_nl)),
        ("model", RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5, min_samples_split=20,
            max_features="log2", class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ]).fit(X_train_nl, y_train)

    xgb_nl = Pipeline([
        ("prep", buat_prep(num_nl)),
        ("model", XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.03, min_child_weight=8,
            subsample=0.95, colsample_bytree=0.75, scale_pos_weight=scale_pos,
            tree_method="hist", eval_metric="logloss", random_state=42, n_jobs=-1,
        )),
    ]).fit(X_train_nl, y_train)

    return (
        {"Random Forest": rf_full, "XGBoost": xgb_full},
        {"Random Forest": rf_nl, "XGBoost": xgb_nl},
    )


def _rekonstruksi_eval_dari_json():
    df_clean, df_uji_clean, _, _, _, _ = _muat_csv_bersih()
    with open("eval_summary.json", "r", encoding="utf-8") as f_j:
        meta = json.load(f_j)

    hasil_rec = {}
    for k, v in meta["hasil"].items():
        hasil_rec[k] = {
            "metrik": v["metrik"],
            "cm": np.array(v["cm"], dtype=int),
            "roc": {
                "fpr": np.array(v["roc"]["fpr"], dtype=float),
                "tpr": np.array(v["roc"]["tpr"], dtype=float),
            },
            "faktor": v["faktor"],
        }

    return {
        "df": df_clean,
        "df_uji": df_uji_clean,
        "hasil": hasil_rec,
        "mcnemar": meta["mcnemar"],
        "threshold_df": pd.DataFrame(meta["threshold_df"]),
        "best_thresh": meta["best_thresh"],
        "sens_thresh": meta["sens_thresh"],
        "best_thresh_nl": meta["best_thresh_nl"],
        "sens_thresh_nl": meta["sens_thresh_nl"],
        "skema_ambang_df": pd.DataFrame(meta["skema_ambang_df"]),
        "ablation_df": pd.DataFrame(meta["ablation_df"]),
        "fitur_non_lab": meta["fitur_non_lab"],
    }


# ==============================================================
# PEMUATAN MODEL & DATA EVALUASI (.PKL DENGAN FALLBACK OTOMATIS)
# ==============================================================
@st.cache_resource(show_spinner="Memuat model Random Forest & XGBoost...")
def muat_model():
    # Hanya muat model.pkl jika versi scikit-learn sama persis (1.9.1) agar bebas
    # InconsistentVersionWarning dan error Cython Tree.cinit() pada Python 3.14 / sklearn 1.10+
    if sklearn.__version__ == "1.9.1" and Path("model.pkl").exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with open("model.pkl", "rb") as f:
                    data_m = pickle.load(f)
            m_full = data_m["lengkap"] if isinstance(data_m, dict) and "lengkap" in data_m else data_m
            m_nl = data_m.get("non_lab") if isinstance(data_m, dict) else None
            cek_row = pd.DataFrame([{
                "gender": "Female", "age": 45.0, "hypertension": 0, "heart_disease": 0,
                "smoking_history": "never", "bmi": 25.0, "HbA1c_level": 5.8, "blood_glucose_level": 140,
            }])
            _ = m_full["Random Forest"].predict_proba(cek_row)
            _ = m_full["XGBoost"].predict_proba(cek_row)
            return m_full, m_nl
        except Exception:
            pass
    return _latih_ulang_pipeline()


@st.cache_data(show_spinner="Memuat data & hasil evaluasi...")
def muat_data():
    # Utamakan eval_summary.json + CSV agar 100% bebas konflik versi pickle pandas/numpy di Python 3.14
    if Path("eval_summary.json").exists() and Path("diabetes_prediction_dataset.csv").exists():
        try:
            return _rekonstruksi_eval_dari_json()
        except Exception:
            pass
    with open("eval_data.pkl", "rb") as f:
        return pickle.load(f)


try:
    models_lengkap, models_non_lab = muat_model()
    ev = muat_data()
except Exception as err:
    st.error(f"Gagal memuat file model/evaluasi: {err}")
    st.stop()

df = ev["df"]
df_uji = ev["df_uji"]
hasil = ev["hasil"]
mcnemar = ev["mcnemar"]
threshold_df = ev["threshold_df"]
best_thresh = ev["best_thresh"]
sens_thresh = ev.get("sens_thresh", {"Random Forest": 0.60, "XGBoost": 0.65})
best_thresh_nl = ev.get("best_thresh_nl", {"Random Forest": 0.70, "XGBoost": 0.70})
sens_thresh_nl = ev.get("sens_thresh_nl", {"Random Forest": 0.45, "XGBoost": 0.45})
skema_ambang_df = ev.get("skema_ambang_df")
ablation_df = ev["ablation_df"]
fitur_non_lab = ev.get(
    "fitur_non_lab",
    [c for c in df.columns if c not in ["HbA1c_level", "blood_glucose_level", "diabetes"]],
)

rf_params = models_lengkap["Random Forest"].named_steps["model"].get_params()
xgb_params = models_lengkap["XGBoost"].named_steps["model"].get_params()

n_latih = len(df) - len(df_uji)
n_uji = len(df_uji)
jml_diabetes = int(df["diabetes"].sum())
jml_sehat = len(df) - jml_diabetes

# ==============================================================
# HERO BANNER & SIDEBAR
# ==============================================================
st.markdown(
    f"""
<div class="hero-banner">
    <div class="hero-badge">ANALITIK DATA • PREDIKSI RISIKO DIABETES MELITUS</div>
    <h1 class="hero-title">Perbandingan Random Forest dan XGBoost untuk Prediksi Risiko Diabetes</h1>
    <p class="hero-subtitle">
        Dashboard interaktif berbasis notebook <b>analisis_diabetes.ipynb</b> •
        {len(df):,} data pasien valid ({jml_diabetes:,} positif diabetes, {df['diabetes'].mean():.2%})
    </p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("ℹ️ Informasi Sistem")
    st.markdown("**Dataset:** Kaggle (`diabetes_prediction_dataset.csv`)")
    st.markdown(f"**Data Bersih:** `{len(df):,}` baris (`8` fitur + `1` target)")
    st.markdown(f"**Split Data (80:20):** `{n_latih:,}` latih / `{n_uji:,}` uji")
    st.markdown("**Preprocessing:** `StandardScaler` + `OneHotEncoder`")
    st.divider()
    st.markdown("**Hyperparameter Terbaik (Tuning PR-AUC 5-Fold):**")
    st.markdown(
        f"- **Random Forest:** `n_estimators={rf_params.get('n_estimators')}`, "
        f"`max_depth={rf_params.get('max_depth')}`, "
        f"`min_samples_leaf={rf_params.get('min_samples_leaf')}`\n"
        f"- **XGBoost:** `n_estimators={xgb_params.get('n_estimators')}`, "
        f"`max_depth={xgb_params.get('max_depth')}`, "
        f"`learning_rate={xgb_params.get('learning_rate')}`, "
        f"`min_child_weight={xgb_params.get('min_child_weight')}`"
    )
    st.divider()
    st.markdown("**Ambang Klasifikasi (CV Data Latih):**")
    st.markdown(
        f"- **F1-Optimal:** RF `{best_thresh['Random Forest']:.2f}` | XGB `{best_thresh['XGBoost']:.2f}`\n"
        f"- **Sensitif (Recall ≥ 85%):** RF `{sens_thresh['Random Forest']:.2f}` | XGB `{sens_thresh['XGBoost']:.2f}`"
    )
    st.caption(
        "Ambang ditentukan dari *out-of-fold CV* data latih (bebas kebocoran data uji). "
        "Skor model belum terkalibrasi karena menggunakan `class_weight` / `scale_pos_weight`."
    )

# ==============================================================
# KPI RINGKAS
# ==============================================================
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">Total Data Valid</div>
            <p class="metric-value">{len(df):,}</p>
            <div class="metric-sub">Latih: {n_latih:,} | Uji: {n_uji:,}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="metric-card" style="border-top-color:#C62828;">
            <div class="metric-label">Proporsi Diabetes</div>
            <p class="metric-value">{df['diabetes'].mean():.2%}</p>
            <div class="metric-sub">Diabetes: {jml_diabetes:,} | Tidak: {jml_sehat:,}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    m_xgb = hasil["XGBoost"]["metrik"]
    st.markdown(
        f"""<div class="metric-card" style="border-top-color:#1F4E78;">
            <div class="metric-label">XGBoost (Data Uji, F1-Opt CV)</div>
            <p class="metric-value">F1 {m_xgb['F1-Score']:.4f}</p>
            <div class="metric-sub">PR-AUC: {m_xgb['PR-AUC']:.4f} | ROC-AUC: {m_xgb['ROC-AUC']:.4f}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    m_rf = hasil["Random Forest"]["metrik"]
    st.markdown(
        f"""<div class="metric-card" style="border-top-color:#2E7D32;">
            <div class="metric-label">Random Forest (Data Uji, F1-Opt CV)</div>
            <p class="metric-value">F1 {m_rf['F1-Score']:.4f}</p>
            <div class="metric-sub">PR-AUC: {m_rf['PR-AUC']:.4f} | ROC-AUC: {m_rf['ROC-AUC']:.4f}</div>
        </div>""",
        unsafe_allow_html=True,
    )

# ==============================================================
# TABS UTAMA
# ==============================================================
t_pred, t_data, t_eval, t_faktor, t_info = st.tabs(
    [
        "🩺 Cek Risiko Diabetes",
        "📊 Eksplorasi Data & Korelasi",
        "🎯 Evaluasi, McNemar & Ambang Batas",
        "🔍 Faktor Dominan & Uji Tanpa Lab",
        "📘 Tahapan Penelitian",
    ]
)

# --------------------------------------------------------------
# TAB 1: SIMULASI PREDIKSI RISIKO DIABETES
# --------------------------------------------------------------
with t_pred:
    st.subheader("Simulasi Skor Risiko Diabetes (Random Forest vs XGBoost)")
    st.caption(
        "Pilih cakupan fitur (dengan/tanpa hasil lab), tujuan ambang klasifikasi (*Seimbang F1* vs *Skrining Sensitif*), "
        "dan metode input (**Input Manual** atau **Data Uji 20%**)."
    )

    cfg1, cfg2, cfg3 = st.columns(3)
    with cfg1:
        opsi_fitur = ["🔬 Lengkap (8 Fitur + Lab)"]
        if models_non_lab is not None:
            opsi_fitur.append("🏠 Skrining Awal Tanpa Lab (6 Fitur)")
        jenis_fitur = st.radio("1. Cakupan Fitur:", opsi_fitur)
    with cfg2:
        mode_ambang = st.radio(
            "2. Tujuan Ambang Klasifikasi:",
            [
                "⚖️ Seimbang (F1-Optimal CV)",
                "🛡️ Skrining Sensitif (Recall Tinggi CV)",
            ],
        )
    with cfg3:
        mode = st.radio(
            "3. Sumber Data Pasien:",
            ["✍️ Input Manual Pasien", "📋 Uji Sampel dari Data Uji (20%)"],
        )

    pakai_lab = jenis_fitur.startswith("🔬")
    aktif_models = models_lengkap if pakai_lab else models_non_lab
    if pakai_lab:
        peta_ambang = best_thresh if mode_ambang.startswith("⚖️") else sens_thresh
    else:
        peta_ambang = best_thresh_nl if mode_ambang.startswith("⚖️") else sens_thresh_nl

    aktual_status = None
    st.divider()

    if mode == "📋 Uji Sampel dari Data Uji (20%)":
        pilih_kelas = st.selectbox(
            "Filter kelompok sampel (Data Uji):",
            ["Semua Data Uji", "Pasien Diabetes (1)", "Pasien Tidak Diabetes (0)"],
        )
        sub_df = (
            df_uji
            if pilih_kelas == "Semua Data Uji"
            else df_uji[df_uji["diabetes"] == (1 if "1" in pilih_kelas else 0)]
        )
        indeks_opsi = sub_df.index[:200].tolist()
        nomor_urut = {idx: no + 1 for no, idx in enumerate(indeks_opsi)}
        idx_pilih = st.selectbox(
            "Pilih sampel pasien dari Data Uji:",
            indeks_opsi,
            format_func=lambda i: (
                f"Sampel #{nomor_urut[i]} (Data #{i}) — "
                f"{ISI.get(df_uji.loc[i, 'gender'], df_uji.loc[i, 'gender'])}, "
                f"Usia {int(df_uji.loc[i, 'age'])} tahun | "
                + (
                    f"HbA1c: {df_uji.loc[i, 'HbA1c_level']:.1f}% | Gula Darah: {int(df_uji.loc[i, 'blood_glucose_level'])} mg/dL"
                    if pakai_lab
                    else f"BMI: {df_uji.loc[i, 'bmi']:.1f} | Hipertensi: {'Ya' if int(df_uji.loc[i, 'hypertension']) else 'Tidak'}"
                )
            ),
        )
        row = df_uji.loc[idx_pilih]
        data_input = {k: row[k] for k in df_uji.columns if k != "diabetes"}
        aktual_status = "Diabetes (1)" if int(row["diabetes"]) == 1 else "Tidak Diabetes (0)"

        info_profil = {
            "Jenis Kelamin": ISI.get(row["gender"], row["gender"]),
            "Usia": f"{int(row['age'])} tahun",
            "Hipertensi": "Ya" if int(row["hypertension"]) == 1 else "Tidak",
            "Penyakit Jantung": "Ya" if int(row["heart_disease"]) == 1 else "Tidak",
            "Riwayat Merokok": ISI.get(row["smoking_history"], row["smoking_history"]),
            "BMI": f"{row['bmi']:.2f} kg/m²",
        }
        if pakai_lab:
            info_profil["HbA1c"] = f"{row['HbA1c_level']:.1f}%"
            info_profil["Gula Darah"] = f"{int(row['blood_glucose_level'])} mg/dL"
        st.caption("**Detail Profil Pasien Terpilih:**")
        tampil_df(pd.DataFrame([info_profil]), hide_index=True)
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            gender = st.selectbox("Jenis kelamin", ["Female", "Male"], format_func=ISI.get)
            age = st.number_input("Usia (tahun)", min_value=1, max_value=80, value=45)
            hypertension = int(st.checkbox("Memiliki tekanan darah tinggi (hipertensi)"))
            heart_disease = int(st.checkbox("Memiliki riwayat penyakit jantung"))
        with col_b:
            smoking_history = st.selectbox(
                "Riwayat merokok",
                ["never", "former", "current", "not current", "ever", "No Info"],
                format_func=ISI.get,
            )
            c_tb, c_bb = st.columns(2)
            with c_tb:
                tinggi_cm = st.number_input(
                    "Tinggi badan (cm)",
                    min_value=80.0,
                    max_value=230.0,
                    value=165.0,
                    step=1.0,
                )
            with c_bb:
                berat_kg = st.number_input(
                    "Berat badan (kg)",
                    min_value=15.0,
                    max_value=250.0,
                    value=70.0,
                    step=0.5,
                )
            bmi = round(berat_kg / ((tinggi_cm / 100.0) ** 2), 2)
            kat_bmi = (
                "Kurus (< 18.5)"
                if bmi < 18.5
                else "Normal (18.5 – 24.9)"
                if bmi < 25.0
                else "Kelebihan berat badan (25.0 – 29.9)"
                if bmi < 30.0
                else "Obesitas (≥ 30.0)"
            )
            st.caption(f"📏 **BMI otomatis:** **{bmi:.2f} kg/m²** — *{kat_bmi}*")
            if pakai_lab:
                hba1c = st.number_input(
                    "Rata-rata gula darah 2-3 bulan / HbA1c (%)",
                    min_value=3.5,
                    max_value=9.0,
                    value=5.8,
                    step=0.1,
                )
                glucose = st.number_input(
                    "Gula darah saat diperiksa (mg/dL)",
                    min_value=80,
                    max_value=300,
                    value=140,
                    step=1,
                )
            else:
                st.info("Mode Skrining Awal Tanpa Lab aktif: model hanya menggunakan 6 fitur fisik & riwayat di atas.")
                hba1c, glucose = 5.5, 120
        data_input = {
            "gender": gender,
            "age": float(age),
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "smoking_history": smoking_history,
            "bmi": float(bmi),
            "HbA1c_level": float(hba1c),
            "blood_glucose_level": int(glucose),
        }

    df_in = pd.DataFrame([data_input])
    if not pakai_lab:
        df_in = df_in[fitur_non_lab]

    skor_rf = float(aktif_models["Random Forest"].predict_proba(df_in)[0, 1])
    skor_xgb = float(aktif_models["XGBoost"].predict_proba(df_in)[0, 1])

    th_rf = peta_ambang["Random Forest"]
    th_xgb = peta_ambang["XGBoost"]
    pos_rf = skor_rf >= th_rf
    pos_xgb = skor_xgb >= th_xgb

    lbl_rf = "Berisiko Tinggi" if pos_rf else "Berisiko Rendah"
    lbl_xgb = "Berisiko Tinggi" if pos_xgb else "Berisiko Rendah"

    st.divider()
    if aktual_status is not None:
        st.info(f"📌 **Status Aktual pada Data Uji:** **{aktual_status}**")

    r1, r2 = st.columns(2)
    with r1:
        st.markdown(
            f"""<div class="pred-box" style="border-left: 6px solid {WARNA_RISIKO[lbl_rf]};">
                <div class="metric-label">Random Forest ({'8 Fitur' if pakai_lab else '6 Fitur Non-Lab'})</div>
                <p class="metric-value" style="color:{WARNA_RISIKO[lbl_rf]};">{lbl_rf}</p>
                <div class="metric-sub">Skor keluaran model: <b>{skor_rf:.4f}</b> (ambang aktif {th_rf:.2f})</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            f"""<div class="pred-box" style="border-left: 6px solid {WARNA_RISIKO[lbl_xgb]};">
                <div class="metric-label">XGBoost ({'8 Fitur' if pakai_lab else '6 Fitur Non-Lab'})</div>
                <p class="metric-value" style="color:{WARNA_RISIKO[lbl_xgb]};">{lbl_xgb}</p>
                <div class="metric-sub">Skor keluaran model: <b>{skor_xgb:.4f}</b> (ambang aktif {th_xgb:.2f})</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.success(f"💡 **Tindak Lanjut:** {saran_tindak_lanjut(pos_rf, pos_xgb, pakai_lab)}")
    st.caption(
        "Catatan: Model dilatih dengan pembobotan kelas (`class_weight='balanced'` dan `scale_pos_weight`), "
        "sehingga angka di atas adalah **skor risiko relatif (belum terkalibrasi)**, bukan probabilitas klinis dan bukan diagnosis dokter."
    )

    df_skor = pd.DataFrame(
        {
            "Model": ["Random Forest", "XGBoost"],
            "Skor Risiko": [skor_rf, skor_xgb],
            "Ambang Aktif": [th_rf, th_xgb],
        }
    )
    fig_skor = px.bar(
        df_skor,
        x="Model",
        y="Skor Risiko",
        color="Model",
        color_discrete_map=WARNA_MODEL,
        text_auto=".4f",
        title="Perbandingan Skor Keluaran Model (Skala 0 – 1, Belum Terkalibrasi)",
    )
    fig_skor.add_hline(y=th_rf, line_dash="dash", line_color="#2E7D32", annotation_text=f"Ambang RF ({th_rf:.2f})")
    if th_xgb != th_rf:
        fig_skor.add_hline(y=th_xgb, line_dash="dot", line_color="#1F4E78", annotation_text=f"Ambang XGB ({th_xgb:.2f})")
    fig_skor.update_layout(yaxis_range=[0, 1.08], height=340)
    tampil_plot(fig_skor)

# --------------------------------------------------------------
# TAB 2: EKSPLORASI DATA & KORELASI
# --------------------------------------------------------------
with t_data:
    st.subheader("Distribusi Variabel & Matriks Korelasi Dataset")

    col_d1, col_d2 = st.columns([1.1, 1.2])
    with col_d1:
        kol = st.selectbox(
            "Pilih variabel untuk melihat sebaran terhadap status diabetes:",
            [k for k in df.columns if k != "diabetes"],
            format_func=NAMA.get,
        )
        fig_dist = px.histogram(
            df.replace(ISI).assign(status=df["diabetes"].map({0: "Tidak Diabetes", 1: "Diabetes"})),
            x=kol,
            color="status",
            barmode="group",
            histnorm="percent",
            color_discrete_map={"Tidak Diabetes": "#2E7D32", "Diabetes": "#C62828"},
            labels={**NAMA, "status": "Status"},
            title=f"Sebaran {NAMA.get(kol, kol)} (%)",
        ).update_yaxes(title="Persentase (%)")
        fig_dist.update_layout(height=420)
        tampil_plot(fig_dist)

    with col_d2:
        num_cols = ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level", "diabetes"]
        corr = df[num_cols].corr().round(2).rename(index=NAMA, columns=NAMA)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Matriks Korelasi Fitur Numerik & Target Diabetes",
        )
        fig_corr.update_layout(height=460)
        tampil_plot(fig_corr)

    st.markdown("**Contoh 20 Data Pertama Setelah Cleansing:**")
    tampil_df(df.head(20).replace(ISI).rename(columns=NAMA))

# --------------------------------------------------------------
# TAB 3: PERBANDINGAN, UJI MCNEMAR & ANALISIS AMBANG BATAS
# --------------------------------------------------------------
with t_eval:
    st.subheader("1. Perbandingan Performa Model pada Data Uji (20%)")
    st.caption(
        "Evaluasi dilakukan satu kali pada Data Uji menggunakan ambang F1-Optimal yang diperoleh murni dari *out-of-fold CV* Data Latih."
    )

    df_metrik = pd.DataFrame({n: h["metrik"] for n, h in hasil.items()})
    tampil_df(df_metrik.rename(index=METRIK).style.format("{:.4f}"))

    pval = mcnemar["p_value"]
    ket_stat = (
        "Terdapat perbedaan signifikan secara statistik (`p < 0.05`)."
        if pval < 0.05
        else "Perbedaan kedua model **tidak signifikan secara statistik (`p >= 0.05`)**, sehingga performa klasifikasi keduanya setara."
    )
    st.info(
        f"📌 **Uji Statistik McNemar (RF vs XGBoost pada {n_uji:,} data uji):** "
        f"RF benar & XGBoost salah = `{mcnemar['b_rf_benar_xgb_salah']}` | "
        f"RF salah & XGBoost benar = `{mcnemar['c_rf_salah_xgb_benar']}` | "
        f"**p-value = `{pval:.4f}`**. {ket_stat}"
    )

    if skema_ambang_df is not None:
        st.markdown("**Perbandingan 3 Mode Ambang pada Data Uji (Trade-off Precision vs Recall):**")
        tampil_df(skema_ambang_df.set_index(["Model", "Mode Ambang"]).round(4).style.format("{:.4f}"))

    df_m_plot = (
        df_metrik.reset_index()
        .rename(columns={"index": "Metrik"})
        .melt(id_vars="Metrik", var_name="Model", value_name="Skor")
    )
    fig_m = px.bar(
        df_m_plot,
        x="Metrik",
        y="Skor",
        color="Model",
        barmode="group",
        color_discrete_map=WARNA_MODEL,
        text_auto=".3f",
        title="Perbandingan Metrik Evaluasi Model pada Data Uji",
    )
    fig_m.update_layout(yaxis_range=[0, 1.08], height=370)
    tampil_plot(fig_m)

    c_cm1, c_cm2 = st.columns(2)
    for kol_t, (nama_m, h), skala in zip([c_cm1, c_cm2], hasil.items(), ["Greens", "Blues"]):
        with kol_t:
            fig_cm = px.imshow(
                h["cm"],
                text_auto=True,
                color_continuous_scale=skala,
                title=f"Confusion Matrix — {nama_m} (Ambang F1-Opt CV {best_thresh[nama_m]:.2f})",
                labels=dict(x="Tebakan Model", y="Kenyataan"),
                x=["Tidak Diabetes", "Diabetes"],
                y=["Tidak Diabetes", "Diabetes"],
            )
            tampil_plot(fig_cm)

    fig_roc = go.Figure()
    for nama_m, h in hasil.items():
        auc_val = h["metrik"]["ROC-AUC"]
        fig_roc.add_trace(
            go.Scatter(
                x=h["roc"]["fpr"],
                y=h["roc"]["tpr"],
                mode="lines",
                name=f"{nama_m} (ROC-AUC = {auc_val:.4f})",
                line=dict(color=WARNA_MODEL.get(nama_m), width=2.5),
            )
        )
    fig_roc.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Garis Acak (0.5)", line=dict(dash="dash", color="gray"))
    )
    fig_roc.update_layout(
        title="Kurva ROC (Receiver Operating Characteristic)",
        xaxis_title="False Positive Rate (Orang sehat salah ditebak)",
        yaxis_title="True Positive Rate (Penderita terdeteksi)",
        height=380,
    )
    tampil_plot(fig_roc)

    st.divider()
    st.subheader("2. Kurva Threshold Tuning (Out-of-Fold CV Data Latih, 0.10 – 0.95)")
    st.caption(
        "Garis putus-putus hijau menunjukkan ambang **F1-Optimal**, sedangkan garis titik-titik oranye "
        "menunjukkan ambang **Skrining Sensitif (Recall ≥ 85%)** yang dicari pada data latih."
    )
    col_th1, col_th2 = st.columns(2)
    for kol_t, nama_m in zip([col_th1, col_th2], ["Random Forest", "XGBoost"]):
        with kol_t:
            sub_th = threshold_df[threshold_df["Model"] == nama_m]
            fig_th = px.line(
                sub_th.melt(id_vars="Ambang", value_vars=["Precision", "Recall", "F1-Score"], var_name="Metrik", value_name="Nilai"),
                x="Ambang",
                y="Nilai",
                color="Metrik",
                markers=True,
                title=f"Threshold CV Latih — {nama_m}",
            )
            fig_th.add_vline(x=best_thresh[nama_m], line_dash="dash", line_color="green", annotation_text=f"F1 ({best_thresh[nama_m]:.2f})")
            fig_th.add_vline(x=sens_thresh[nama_m], line_dash="dot", line_color="orange", annotation_text=f"Sens ({sens_thresh[nama_m]:.2f})")
            fig_th.update_layout(yaxis_range=[0, 1.05], height=350)
            tampil_plot(fig_th)

# --------------------------------------------------------------
# TAB 4: ANALISIS FAKTOR DOMINAN & EKSPERIMEN TANPA FITUR LAB
# --------------------------------------------------------------
with t_faktor:
    st.subheader("1. Faktor Paling Berpengaruh (Permutation Importance)")
    df_f = pd.DataFrame({n: h["faktor"] for n, h in hasil.items()}).rename(index=NAMA)
    df_f_sort = df_f.sort_values("XGBoost", ascending=True)

    fig_f = px.bar(
        df_f_sort,
        orientation="h",
        barmode="group",
        color_discrete_map=WARNA_MODEL,
        labels={"value": "Penurunan skor PR-AUC jika fitur diacak", "index": "Faktor / Fitur", "variable": "Model"},
        title="Pengaruh Tiap Fitur terhadap Performa Model",
    )
    fig_f.update_layout(height=420)
    tampil_plot(fig_f)

    st.divider()
    st.subheader("2. Eksperimen Tanpa Fitur Diagnostik (`HbA1c_level` & `blood_glucose_level`)")
    st.caption(
        "Membandingkan model lengkap (8 fitur) dengan model non-lab (6 fitur fisik & riwayat) pada Data Uji."
    )
    tampil_df(ablation_df.set_index(["Model", "Skenario"]).round(4).style.format("{:.4f}"))
    fig_ab = px.bar(
        ablation_df.melt(
            id_vars=["Model", "Skenario"],
            value_vars=["Akurasi", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
            var_name="Metrik",
            value_name="Nilai",
        ),
        x="Metrik",
        y="Nilai",
        color="Skenario",
        barmode="group",
        facet_col="Model",
        text_auto=".2f",
        title="Perbandingan Performa Lengkap (8 Fitur) vs Tanpa Lab (6 Fitur)",
    )
    fig_ab.update_layout(yaxis_range=[0, 1.08], height=390)
    tampil_plot(fig_ab)

# --------------------------------------------------------------
# TAB 5: TAHAPAN PENELITIAN
# --------------------------------------------------------------
with t_info:
    st.subheader("Ringkasan Alur & Metodologi Penelitian")
    ket_mcnemar_ringkas = (
        f"terdapat perbedaan signifikan secara statistik antara Random Forest dan XGBoost (`p = {mcnemar['p_value']:.4f}`)"
        if mcnemar["p_value"] < 0.05
        else f"tidak ada perbedaan signifikan secara statistik antara Random Forest dan XGBoost (`p = {mcnemar['p_value']:.4f}`)"
    )
    st.markdown(
        f"""
1. **Pengumpulan Data:** Dataset Kaggle (`diabetes_prediction_dataset.csv`) sebanyak `100.000` baris dengan `8` fitur dan `1` target (`diabetes`).
2. **Analisis Permasalahan:** Ditemukan `3.854` data duplikat, `35.816` kategori `No Info` pada riwayat merokok, serta ketidakseimbangan kelas (`91.500` Tidak Diabetes vs `8.500` Diabetes).
3. **Pemrosesan Data:**
   - *Cleansing*: Menghapus duplikat dan `gender == "Other"` sehingga tersisa `{len(df):,}` baris bersih.
   - *Split Data*: `80%` latih (`{n_latih:,}`) dan `20%` uji (`{n_uji:,}`) dengan `stratify=y`.
   - *Normalisasi & Transformasi*: `StandardScaler` untuk fitur numerik dan `OneHotEncoder` untuk fitur kategorikal.
4. **Tuning Bebas-Ambang (PR-AUC):** Menggunakan `RandomizedSearchCV` (15 kombinasi, 5-fold `StratifiedKFold`, `scoring="average_precision"`) sehingga parameter terpilih tidak terdistorsi ambang kaku `0.50` dan ukuran model tetap ramping (`< 30 MB`, siap deploy GitHub/Streamlit).
5. **Penentuan Ambang & Evaluasi Ketat (Tanpa Kebocoran Data Uji):**
   - Ambang klasifikasi (**F1-Optimal** dan **Skrining Sensitif Recall ≥ 85%**) dicari dari *out-of-fold CV* **Data Latih**, lalu diuji satu kali pada **Data Uji**.
   - **Uji McNemar** membuktikan {ket_mcnemar_ringkas}.
   - **Model Tanpa Fitur Lab (6 Fitur)** disertakan untuk menguji daya skrining awal sebelum pemeriksaan darah.
        """
    )
