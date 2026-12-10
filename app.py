"""Termal-Guard: Prototipe Early Warning System Risiko Stres Panas (t+1)."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import tensorflow as tf
    TF_AVAILABLE = True
    TF_IMPORT_ERROR = ""
except ImportError as exc:
    tf = None
    TF_AVAILABLE = False
    TF_IMPORT_ERROR = str(exc)

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

CITIES = [
    "Balikpapan",
    "Jakarta",
    "Jayapura",
    "Madiun",
    "Makasar",
    "Medan",
    "Surabaya",
]

CLASS_META = {
    0: {
        "name": "Low",
        "range": "< 33.0°C",
        "color": "#1E7E53",
        "bg": "#E9F5EF",
        "work": "Operasional lapangan normal sesuai SOP standar proyek.",
        "rest": "Istirahat terjadwal 15 menit setiap 2 jam aktivitas.",
        "hydration": "Minum minimal 250 ml air setiap 30 menit.",
    },
    1: {
        "name": "Moderate",
        "range": "33.0 - 35.9°C",
        "color": "#D98218",
        "bg": "#FDF4E6",
        "work": "Pantau pekerja baru/rentan; atur rotasi tugas fisik berat.",
        "rest": "Istirahat di area teduh 15 menit setiap 60 menit kerja.",
        "hydration": "Minum 250 ml air dingin setiap 20 menit.",
    },
    2: {
        "name": "High",
        "range": "36.0 - 38.9°C",
        "color": "#D94E1F",
        "bg": "#FCECE6",
        "work": "Geser pekerjaan berat ke pukul 06.00-10.00 atau setelah 15.30.",
        "rest": "Wajib jeda teduh berventilasi 20 menit per 40 menit kerja.",
        "hydration": "Minum 250 ml air + elektrolit tiap 15-20 menit; buddy system aktif.",
    },
    3: {
        "name": "Extreme",
        "range": ">= 39.0°C",
        "color": "#B81D24",
        "bg": "#FBEAEA",
        "work": "Hentikan aktivitas fisik berat terbuka di jam puncak panas (11.00-15.00).",
        "rest": "Siklus kerja-istirahat ketat 15 menit kerja / 30 menit pendinginan.",
        "hydration": "Hidrasi wajib 300 ml per 15 menit dan skrining gejala heat stroke.",
    },
}

MODEL_OPTIONS = {
    "Tuned XGBoost (Model Utama - Rekomendasi)": {
        "key": "xgb",
        "path": MODELS_DIR / "xgboost_tuned.joblib",
        "type": "tabular",
        "metrics": [
            ("Macro F1 (Test 2026)", "0.6067"),
            ("Recall Extreme", "77.36%"),
            ("Inferensi", "0.0084s"),
        ],
    },
    "Optimized LSTM (Deep Learning)": {
        "key": "lstm",
        "path": MODELS_DIR / "lstm_final_optimized.keras",
        "type": "sequence",
        "metrics": [
            ("Accuracy (Test 2026)", "67.15%"),
            ("Avg Recall High+Ext", "73.83%"),
            ("Inferensi", "0.2915s"),
        ],
    },
    "Tuned Decision Tree (Baseline)": {
        "key": "dt",
        "path": MODELS_DIR / "decision_tree_tuned.joblib",
        "type": "tabular",
        "metrics": [
            ("Macro F1 (Test 2026)", "0.4983"),
            ("Recall Extreme", "76.01%"),
            ("Inferensi", "0.0014s"),
        ],
    },
}

LEAKAGE_COLS = {
    "target_temp_max_besok",
    "target_apparent_temp_besok",
    "oni_anomaly",
    "oni_sst_total",
    "enso_phase",
}


def resolve_raw_dataset_path() -> Path:
    """Cari dataset_cuaca_elnino_merged.csv di data/raw/ atau Dataset/."""
    candidates = [
        BASE_DIR / "data" / "raw" / "dataset_cuaca_elnino_merged.csv",
        BASE_DIR / "Dataset" / "dataset_cuaca_elnino_merged.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


@st.cache_resource(show_spinner="Memuat scaler dan model...")
def load_scaler():
    return joblib.load(PROCESSED_DIR / "scaler.joblib")


@st.cache_resource(show_spinner="Memuat model terpilih...")
def load_model(model_choice: str):
    cfg = MODEL_OPTIONS[model_choice]
    path = cfg["path"]
    if not path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {path}")
    if cfg["type"] == "sequence":
        if not TF_AVAILABLE:
            raise ImportError(TF_IMPORT_ERROR)
        return tf.keras.models.load_model(path)
    return joblib.load(path)


@st.cache_data(show_spinner="Memuat dan menyelaraskan data uji 2026...")
def load_aligned_test_data():
    """Selaraskan tanggal/kota dari CSV mentah dengan X_test.csv & y_test.csv tanpa data leakage."""
    raw_path = resolve_raw_dataset_path()
    df_raw = pd.read_csv(raw_path)
    df_raw["time"] = pd.to_datetime(df_raw["time"])
    df_raw = df_raw.sort_values(["kota", "time"]).reset_index(drop=True)
    df_clean = df_raw.dropna().reset_index(drop=True)
    df_test_meta = df_clean[df_clean["time"] >= "2026-01-01"].reset_index(drop=True)

    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").values.ravel()

    if len(df_test_meta) != len(X_test) or len(X_test) != len(y_test):
        raise ValueError("Jumlah baris meta 2026 tidak sinkron dengan X_test / y_test.")

    city_cols = [f"kota_{c}" for c in CITIES]
    xt_cities = X_test[city_cols].idxmax(axis=1).str.replace("kota_", "", regex=False)
    if not (xt_cities.values == df_test_meta["kota"].values).all():
        raise ValueError("Urutan kota pada X_test.csv tidak selaras dengan data historis 2026.")

    # Simpan hanya kolom metadata & observasi historis aman (tanpa target/ONI bulan berjalan)
    safe_meta_cols = [c for c in df_test_meta.columns if c not in LEAKAGE_COLS]
    df_meta = df_test_meta[safe_meta_cols].copy()
    df_meta["y_actual"] = y_test
    return X_test, y_test, df_meta


def predict_heat_risk(
    model_choice: str,
    input_tabular_1d: np.ndarray,
    input_seq_7d: np.ndarray,
    feature_names: list[str] | None = None,
):
    """Wrapper plug-and-play yang mengembalikan (pred_class, proba_array_4_kelas, inference_ms)."""
    cfg = MODEL_OPTIONS[model_choice]
    model = load_model(model_choice)

    t0 = time.perf_counter()
    if cfg["type"] == "sequence":
        seq_arr = np.asarray(input_seq_7d, dtype=np.float32).reshape(1, 7, 32)
        proba = model.predict(seq_arr, verbose=0)[0]
    else:
        tab_arr = np.asarray(input_tabular_1d, dtype=np.float32).reshape(1, 32)
        tab_in = pd.DataFrame(tab_arr, columns=feature_names) if feature_names else tab_arr
        proba = model.predict_proba(tab_in)[0]
    inference_ms = (time.perf_counter() - t0) * 1000.0

    pred_class = int(np.argmax(proba))
    return pred_class, np.asarray(proba, dtype=float), float(inference_ms)


def apply_custom_css():
    """Gaya Environmental & Occupational Safety: terang bersih, flat, kontras WCAG AA."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F6F8F7;
            color: #16241E;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #DCE3DF;
        }
        .tg-header {
            padding-bottom: 0.75rem;
            border-bottom: 1px solid #DCE3DF;
            margin-bottom: 1.25rem;
        }
        .tg-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #16241E;
            margin: 0;
            line-height: 1.2;
        }
        .tg-subtitle {
            font-size: 0.95rem;
            color: #4E6158;
            margin-top: 0.3rem;
        }
        .tg-card {
            background-color: #FFFFFF;
            border: 1px solid #DCE3DF;
            border-radius: 10px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .tg-kicker {
            font-size: 0.78rem;
            font-weight: 600;
            color: #4E6158;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .tg-risk-banner {
            border-radius: 10px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
            border: 1px solid #DCE3DF;
        }
        .tg-risk-label {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0.15rem 0;
        }
        .tg-metric-row {
            display: flex;
            gap: 1.25rem;
            flex-wrap: wrap;
            margin-top: 0.6rem;
        }
        .tg-metric-item {
            font-size: 0.9rem;
            color: #16241E;
        }
        .tg-k3-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 0.6rem;
            margin-top: 0.5rem;
        }
        .tg-k3-item {
            background-color: #F6F8F7;
            border: 1px solid #DCE3DF;
            border-radius: 8px;
            padding: 0.7rem 0.9rem;
            font-size: 0.92rem;
            color: #16241E;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_risk_summary_card(
    pred_class: int,
    proba: np.ndarray,
    inference_ms: float,
    model_choice: str,
    actual_class: int | None = None,
):
    meta = CLASS_META[pred_class]
    conf_pct = proba[pred_class] * 100.0
    actual_html = ""
    if actual_class is not None:
        act_meta = CLASS_META[actual_class]
        match_text = "Sesuai Aktual" if actual_class == pred_class else f"Aktual: {act_meta['name']} ({act_meta['range']})"
        actual_html = f"<div class='tg-metric-item'><strong>Validasi t+1:</strong> {match_text}</div>"

    st.markdown(
        f"""
        <div class="tg-risk-banner" style="background-color: {meta['bg']}; border-left: 6px solid {meta['color']};">
            <div class="tg-kicker">Prediksi Risiko Stres Panas Esok Hari (t+1)</div>
            <div class="tg-risk-label" style="color: {meta['color']};">
                {meta['name']} ({meta['range']})
            </div>
            <div class="tg-metric-row">
                <div class="tg-metric-item"><strong>Keyakinan Model:</strong> {conf_pct:.1f}%</div>
                <div class="tg-metric-item"><strong>Waktu Inferensi:</strong> {inference_ms:.2f} ms</div>
                <div class="tg-metric-item"><strong>Model:</strong> {model_choice.split(' (')[0]}</div>
                {actual_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_k3_panel(pred_class: int):
    meta = CLASS_META[pred_class]
    st.markdown(
        f"""
        <div class="tg-card">
            <div class="tg-kicker">Protokol Operasional K3 Lapangan (Level {meta['name']})</div>
            <div class="tg-k3-grid">
                <div class="tg-k3-item"><strong>Pengaturan Jam Kerja:</strong> {meta['work']}</div>
                <div class="tg-k3-item"><strong>Interval Istirahat Teduh:</strong> {meta['rest']}</div>
                <div class="tg-k3-item"><strong>Kebutuhan Hidrasi:</strong> {meta['hydration']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_probability_bars(proba: np.ndarray):
    labels = [f"{CLASS_META[i]['name']} ({CLASS_META[i]['range']})" for i in range(4)]
    colors = [CLASS_META[i]["color"] for i in range(4)]
    pcts = [float(p) * 100.0 for p in proba]

    fig = go.Figure(
        go.Bar(
            x=pcts,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.1f}%" for v in pcts],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(text="Distribusi Probabilitas 4 Kelas Risiko (t+1)", font=dict(size=14, color="#16241E")),
        xaxis=dict(title="Probabilitas (%)", range=[0, 112], showgrid=True, gridcolor="#E8ECEA", color="#4E6158"),
        yaxis=dict(autorange="reversed", color="#16241E"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=25, t=42, b=32),
        height=250,
    )
    return fig


def plot_7d_apparent_temp(dates, temps, city_name: str):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=temps,
            mode="lines+markers+text",
            text=[f"{t:.1f}" for t in temps],
            textposition="top center",
            line=dict(color="#16241E", width=2.5),
            marker=dict(size=7, color="#1E7E53"),
            name="Apparent Temp Max",
        )
    )
    for thresh, lbl, col in [
        (33.0, "Moderate (33°C)", "#D98218"),
        (36.0, "High (36°C)", "#D94E1F"),
        (39.0, "Extreme (39°C)", "#B81D24"),
    ]:
        fig.add_hline(y=thresh, line_dash="dash", line_color=col, line_width=1.2,
                      annotation_text=lbl, annotation_position="bottom right",
                      annotation_font=dict(size=10, color=col))

    y_min = min(float(min(temps)) - 2.0, 30.0)
    y_max = max(float(max(temps)) + 2.5, 41.0)
    fig.update_layout(
        title=dict(text=f"Tren Apparent Temperature 7 Hari Terakhir - {city_name}", font=dict(size=14, color="#16241E")),
        xaxis=dict(title="Tanggal", showgrid=False, color="#4E6158"),
        yaxis=dict(title="Suhu Terasa (°C)", range=[y_min, y_max], showgrid=True, gridcolor="#E8ECEA", color="#4E6158"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=15, t=42, b=32),
        height=290,
        showlegend=False,
    )
    return fig


def plot_tree_feature_importance(model, feature_names: list[str], model_label: str):
    importances = model.feature_importances_
    df_imp = (
        pd.DataFrame({"fitur": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(8)
    )
    colors = ["#D98218" if "oni" in f else "#1E7E53" for f in df_imp["fitur"]]
    fig = go.Figure(
        go.Bar(
            x=df_imp["importance"],
            y=df_imp["fitur"],
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.3f}" for v in df_imp["importance"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(text=f"Top 8 Feature Importance ({model_label})", font=dict(size=14, color="#16241E")),
        xaxis=dict(title="Skor Kepentingan", range=[0, float(df_imp["importance"].max()) * 1.22], showgrid=True, gridcolor="#E8ECEA", color="#4E6158"),
        yaxis=dict(autorange="reversed", color="#16241E"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=25, t=42, b=32),
        height=290,
    )
    return fig


def build_whatif_inputs(
    selected_city: str,
    df_meta: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler,
    sim_vals: dict,
):
    """Susun fitur tabular (1, 32) dan tensor 7 hari (1, 7, 32) untuk simulasi What-If."""
    city_mask = df_meta["kota"] == selected_city
    city_meta = df_meta.loc[city_mask].reset_index(drop=True)
    city_X_scaled = X_test.loc[city_mask].to_numpy(dtype=np.float32)

    last_row = city_meta.iloc[-1]
    base_date = pd.to_datetime(last_row["time"])
    doy = float(base_date.dayofyear)
    angle = 2.0 * np.pi * doy / 365.25

    num_cols = list(scaler.feature_names_in_)
    raw_row = {col: float(last_row[col]) if col in last_row.index else 0.0 for col in num_cols}

    # Timpa input simulasi cuaca & tren
    raw_row["temp_max"] = float(sim_vals["temp_max"])
    raw_row["apparent_temp_max"] = float(sim_vals["apparent_temp_max"])
    raw_row["precip_sum"] = float(sim_vals["precip_sum"])
    raw_row["wind_speed_max"] = float(sim_vals["wind_speed_max"])
    raw_row["radiation_sum"] = float(sim_vals["radiation_sum"])

    raw_row["apparent_temp_lag1d"] = float(sim_vals["app_lag1d"])
    raw_row["apparent_temp_lag2d"] = float(sim_vals["app_lag2d"])
    raw_row["apparent_temp_lag3d"] = float(sim_vals["app_lag3d"])

    # Jaga konsistensi selisih suhu udara vs suhu terasa pada lag harian
    heat_gap = raw_row["apparent_temp_max"] - raw_row["temp_max"]
    raw_row["temp_max_lag1d"] = raw_row["apparent_temp_lag1d"] - heat_gap
    raw_row["temp_max_lag2d"] = raw_row["apparent_temp_lag2d"] - heat_gap
    raw_row["temp_max_lag3d"] = raw_row["apparent_temp_lag3d"] - heat_gap

    # Skenario El Nino (ONI lag 2m utama + lag 1m/3m konsisten)
    raw_row["oni_anom_lag2m"] = float(sim_vals["oni_lag2m"])
    raw_row["oni_anom_lag1m"] = float(sim_vals["oni_lag2m"])
    raw_row["oni_anom_lag3m"] = float(sim_vals["oni_lag2m"])

    raw_row["month"] = float(base_date.month)
    raw_row["sin_doy"] = float(np.sin(angle))
    raw_row["cos_doy"] = float(np.cos(angle))
    raw_row["temp_range_or_heat_gap"] = float(heat_gap)
    raw_row["apparent_temp_diff_1d"] = float(raw_row["apparent_temp_max"] - raw_row["apparent_temp_lag1d"])

    num_df = pd.DataFrame([[raw_row[c] for c in num_cols]], columns=num_cols)
    scaled_num = scaler.transform(num_df)[0]

    city_one_hot = np.array([1.0 if c == selected_city else 0.0 for c in CITIES], dtype=np.float32)
    tab_32 = np.concatenate([scaled_num.astype(np.float32), city_one_hot]).reshape(1, 32)

    # Baris 1..6 dari 6 hari terakhir historis kota, baris ke-7 adalah simulasi pengguna
    prev_6d_scaled = city_X_scaled[-7:-1]
    seq_7d = np.vstack([prev_6d_scaled, tab_32]).reshape(1, 7, 32)

    trend_dates = list(pd.to_datetime(city_meta["time"].iloc[-7:-1]).dt.strftime("%Y-%m-%d")) + ["Simulasi (t)"]
    trend_temps = list(city_meta["apparent_temp_max"].iloc[-7:-1].astype(float)) + [raw_row["apparent_temp_max"]]
    return tab_32, seq_7d, raw_row, trend_dates, trend_temps


def main():
    st.set_page_config(
        page_title="Termal-Guard | Early Warning System Stres Panas",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_css()

    st.markdown(
        """
        <div class="tg-header">
            <h1 class="tg-title">Termal-Guard: Peringatan Dini Stres Panas Pekerja Lapangan</h1>
            <div class="tg-subtitle">
                Sistem prediksi tingkat risiko stres panas satu hari ke depan (t+1) berbasis data cuaca harian dan indeks El Nino (ONI)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        X_test, y_test, df_meta = load_aligned_test_data()
        scaler = load_scaler()
    except Exception as exc:
        st.error(f"Gagal memuat data atau scaler proyek: {exc}")
        st.stop()

    # Sidebar: Pemilih Model & Mode Simulasi
    with st.sidebar:
        st.subheader("Konfigurasi Model")
        model_choice = st.selectbox(
            "Pilih Model Prediksi",
            options=list(MODEL_OPTIONS.keys()),
            index=0,
        )

        cfg = MODEL_OPTIONS[model_choice]
        if cfg["type"] == "sequence" and not TF_AVAILABLE:
            st.info(
                "TensorFlow tidak tersedia pada environment ini. "
                "Silakan pilih Tuned XGBoost atau Tuned Decision Tree untuk melanjutkan."
            )

        st.caption("Performa Model pada Test Set 2026:")
        for lbl, val in cfg["metrics"]:
            st.markdown(f"- **{lbl}:** `{val}`")

        st.divider()
        st.subheader("Mode Simulasi")
        mode = st.radio(
            "Pilih Mode Operasional",
            options=[
                "Mode 1: Validasi Historis Test Set 2026",
                "Mode 2: Simulasi Skenario Cuaca & El Nino",
            ],
            index=0,
        )

    is_lstm_blocked = cfg["type"] == "sequence" and not TF_AVAILABLE
    if is_lstm_blocked:
        st.warning("Model Optimized LSTM membutuhkan TensorFlow yang belum terinstal di lingkungan Python saat ini.")
        st.stop()

    try:
        active_model = load_model(model_choice)
    except Exception as exc:
        st.error(f"Model gagal dimuat: {exc}")
        st.stop()

    feature_names = list(X_test.columns)
    actual_class = None

    if mode.startswith("Mode 1"):
        c_city, c_date = st.columns(2)
        with c_city:
            selected_city = st.selectbox("Pilih Kota Pengamatan", options=CITIES, index=1)

        city_mask = df_meta["kota"] == selected_city
        city_meta = df_meta.loc[city_mask].reset_index(drop=True)
        city_X = X_test.loc[city_mask].to_numpy(dtype=np.float32)

        # Mulai hari ke-7 (2026-01-07 s.d. 2026-11-09) agar jendela 7 hari LSTM selalu tersedia
        valid_dates = city_meta["time"].iloc[6:].dt.date.tolist()
        if not valid_dates:
            st.info("Belum tersedia data sekuens 7 hari untuk kota ini.")
            st.stop()

        with c_date:
            selected_date = st.selectbox(
                "Pilih Tanggal Uji (t)",
                options=valid_dates,
                index=len(valid_dates) - 1,
                format_func=lambda d: d.strftime("%Y-%m-%d"),
            )

        local_idx = city_meta.index[city_meta["time"].dt.date == selected_date][0]
        row_meta = city_meta.iloc[local_idx]
        actual_class = int(row_meta["y_actual"])

        tab_1d = city_X[local_idx].reshape(1, 32)
        seq_7d = city_X[local_idx - 6 : local_idx + 1].reshape(1, 7, 32)

        trend_dates = city_meta["time"].iloc[local_idx - 6 : local_idx + 1].dt.strftime("%Y-%m-%d").tolist()
        trend_temps = city_meta["apparent_temp_max"].iloc[local_idx - 6 : local_idx + 1].astype(float).tolist()
        context_summary = {
            "Apparent Temp (t)": f"{row_meta['apparent_temp_max']:.1f}°C",
            "Temp Max (t)": f"{row_meta['temp_max']:.1f}°C",
            "Curah Hujan (t)": f"{row_meta['precip_sum']:.1f} mm",
            "Angin Max (t)": f"{row_meta['wind_speed_max']:.1f} km/j",
            "Radiasi Surya (t)": f"{row_meta['radiation_sum']:.1f} MJ/m²",
            "ONI Lag 2 Bulan": f"{row_meta['oni_anom_lag2m']:+.2f}",
        }
    else:
        selected_city = st.selectbox("Kota Referensi Wilayah", options=CITIES, index=1)
        city_meta = df_meta.loc[df_meta["kota"] == selected_city].reset_index(drop=True)
        last_row = city_meta.iloc[-1]

        with st.expander("Atur Parameter Cuaca Hari Ini, Tren 1-3 Hari, dan Skenario El Nino", expanded=True):
            s1, s2, s3 = st.columns(3)
            with s1:
                app_max = st.slider("Apparent Temp Max (°C)", 25.0, 46.0, float(round(last_row["apparent_temp_max"], 1)), 0.2)
                temp_max = st.slider("Temperature Max (°C)", 23.0, 42.0, float(round(last_row["temp_max"], 1)), 0.2)
            with s2:
                precip = st.slider("Curah Hujan (mm)", 0.0, 120.0, float(round(last_row["precip_sum"], 1)), 0.5)
                wind = st.slider("Kecepatan Angin Max (km/j)", 2.0, 50.0, float(round(last_row["wind_speed_max"], 1)), 0.5)
                rad = st.slider("Radiasi Surya (MJ/m²)", 2.0, 32.0, float(round(last_row["radiation_sum"], 1)), 0.5)
            with s3:
                app_lag1d = st.slider("Apparent Temp t-1 (°C)", 25.0, 45.0, float(round(last_row["apparent_temp_lag1d"], 1)), 0.2)
                app_lag2d = st.slider("Apparent Temp t-2 (°C)", 25.0, 45.0, float(round(last_row["apparent_temp_lag2d"], 1)), 0.2)
                app_lag3d = st.slider("Apparent Temp t-3 (°C)", 25.0, 45.0, float(round(last_row["apparent_temp_lag3d"], 1)), 0.2)

            oni_lag2m = st.slider(
                "Skenario Anomali El Nino (ONI Lag 2 Bulan: -1.0 La Nina s.d. +2.46 El Nino Kuat)",
                min_value=-1.0,
                max_value=2.46,
                value=float(np.clip(round(float(last_row["oni_anom_lag2m"]), 2), -1.0, 2.46)),
                step=0.05,
            )

        sim_vals = {
            "apparent_temp_max": app_max,
            "temp_max": temp_max,
            "precip_sum": precip,
            "wind_speed_max": wind,
            "radiation_sum": rad,
            "app_lag1d": app_lag1d,
            "app_lag2d": app_lag2d,
            "app_lag3d": app_lag3d,
            "oni_lag2m": oni_lag2m,
        }
        tab_1d, seq_7d, raw_sim, trend_dates, trend_temps = build_whatif_inputs(
            selected_city, df_meta, X_test, scaler, sim_vals
        )
        context_summary = {
            "Apparent Temp (t)": f"{raw_sim['apparent_temp_max']:.1f}°C",
            "Temp Max (t)": f"{raw_sim['temp_max']:.1f}°C",
            "Curah Hujan (t)": f"{raw_sim['precip_sum']:.1f} mm",
            "Angin Max (t)": f"{raw_sim['wind_speed_max']:.1f} km/j",
            "Radiasi Surya (t)": f"{raw_sim['radiation_sum']:.1f} MJ/m²",
            "ONI Lag 2 Bulan": f"{raw_sim['oni_anom_lag2m']:+.2f}",
        }

    with st.spinner("Menjalankan inferensi model..."):
        pred_class, proba, inference_ms = predict_heat_risk(
            model_choice, tab_1d, seq_7d, feature_names=feature_names
        )

    # Tata letak 2 kolom proporsional sesuai panduan
    col_main, col_side = st.columns([1.25, 1.0], gap="large")

    with col_main:
        render_risk_summary_card(pred_class, proba, inference_ms, model_choice, actual_class=actual_class)
        render_k3_panel(pred_class)
        st.plotly_chart(
            plot_7d_apparent_temp(trend_dates, trend_temps, selected_city),
            width="stretch",
            config={"displayModeBar": False},
        )

    with col_side:
        st.plotly_chart(
            plot_probability_bars(proba),
            width="stretch",
            config={"displayModeBar": False},
        )

        st.markdown("<div class='tg-card'><div class='tg-kicker'>Ringkasan Kondisi Cuaca & Indeks ENSO</div>", unsafe_allow_html=True)
        ctx_df = pd.DataFrame(list(context_summary.items()), columns=["Parameter", "Nilai"])
        st.dataframe(ctx_df, hide_index=True, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        if cfg["type"] == "tabular" and hasattr(active_model, "feature_importances_"):
            st.plotly_chart(
                plot_tree_feature_importance(active_model, feature_names, model_choice.split(" (")[0]),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            st.info(
                "Optimized LSTM memproses representasi sekuens temporal 7 hari penuh (7 x 32 fitur) "
                "melalui gerbang memori rekursif sehingga tidak menggunakan skor pemisahan berbasis pohon."
            )


if __name__ == "__main__":
    main()
