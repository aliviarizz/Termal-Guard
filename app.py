"""Termal-Guard: Prototipe Early Warning System Risiko Stres Panas (t+1)."""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.realtime_pipeline import (
    FEATURE_NAMES,
    build_realtime_features,
    get_target_date_bounds,
    get_oni_with_cache,
    get_weather_with_cache,
)

try:
    import tensorflow as tf
    TF_AVAILABLE = True
    TF_IMPORT_ERROR = ""
except ImportError as exc:
    tf = None
    TF_AVAILABLE = False
    TF_IMPORT_ERROR = str(exc)

BASE_DIR = Path(__file__).resolve().parent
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
    "Tuned XGBoost (Default - Low Compute)": {
        "key": "xgb",
        "path": MODELS_DIR / "xgboost_tuned.joblib",
        "type": "tabular",
        "metrics": [
            ("Macro F1 (Test 2026)", "0.6067"),
            ("Recall Extreme", "77.36%"),
            ("Inferensi", "0.0084s"),
        ],
    },
    "Optimized LSTM (Best Overall Accuracy)": {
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
    target_date: str | None = None,
    observation_date: str | None = None,
    data_source_label: str | None = None,
):
    meta = CLASS_META[pred_class]
    conf_pct = proba[pred_class] * 100.0
    source_badge = ""
    if data_source_label:
        badge_color = "#1E7E53" if data_source_label == "Observasi Aktual (t+1)" else "#245A9B"
        source_badge = (
            f'<span style="display:inline-block;padding:0.25rem 0.6rem;border-radius:999px;'
            f'background:{badge_color};color:#fff;font-size:0.78rem;font-weight:600;">'
            f"{data_source_label}</span>"
        )
    if target_date and observation_date:
        validation = (
            f"<div class=\"tg-metric-item\"><strong>Target Prediksi:</strong> {target_date} "
            f"(data terakhir {observation_date})</div>"
        )
    else:
        validation = ""

    st.markdown(
        f"""
        <div class="tg-risk-banner" style="background-color: {meta['bg']}; border-left: 6px solid {meta['color']};">
            <div class="tg-kicker">Prediksi Risiko Stres Panas (t+1)</div>
            {source_badge}
            <div class="tg-risk-label" style="color: {meta['color']};">
                {meta['name']} ({meta['range']})
            </div>
            <div class="tg-metric-row">
                <div class="tg-metric-item"><strong>Keyakinan Model:</strong> {conf_pct:.1f}%</div>
                <div class="tg-metric-item"><strong>Waktu Inferensi:</strong> {inference_ms:.2f} ms</div>
                <div class="tg-metric-item"><strong>Model:</strong> {model_choice.split(' (')[0]}</div>
                {validation}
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
        fig.add_hline(
            y=thresh,
            line_dash="dash",
            line_color=col,
            line_width=1.2,
            annotation_text=lbl,
            annotation_position="bottom right",
            annotation_font=dict(size=10, color=col),
        )

    y_min = min(float(min(temps)) - 2.0, 30.0)
    y_max = max(float(max(temps)) + 2.5, 41.0)
    fig.update_layout(
        title=dict(text=f"Tren Apparent Temperature 7 Hari sebelum Target - {city_name}", font=dict(size=14, color="#16241E")),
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
        xaxis=dict(
            title="Skor Kepentingan",
            range=[0, float(df_imp["importance"].max()) * 1.22],
            showgrid=True,
            gridcolor="#E8ECEA",
            color="#4E6158",
        ),
        yaxis=dict(autorange="reversed", color="#16241E"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=25, t=42, b=32),
        height=290,
    )
    return fig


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

    with st.sidebar:
        force_refresh = st.button("Perbarui Data API Sekarang")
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

    if cfg["type"] == "sequence" and not TF_AVAILABLE:
        st.warning("Model Optimized LSTM membutuhkan TensorFlow yang belum terinstal di lingkungan Python saat ini.")
        st.stop()

    selected_city = st.selectbox("Pilih Kota Pengamatan", options=CITIES, index=1)
    earliest_target, latest_target = get_target_date_bounds()
    if st.session_state.get("_target_calendar_day") != earliest_target:
        st.session_state["_target_calendar_day"] = earliest_target
        st.session_state["target_prediction_date"] = earliest_target
    selected_target = st.date_input(
        "Pilih Tanggal Target Prediksi",
        min_value=earliest_target,
        max_value=latest_target,
        format="YYYY-MM-DD",
        key="target_prediction_date",
    )
    try:
        weather = get_weather_with_cache(
            selected_city,
            force_refresh=force_refresh,
            target_date=selected_target,
        )
        oni = get_oni_with_cache(force_refresh=force_refresh)
        tab_1d, seq_7d = build_realtime_features(
            selected_city,
            weather,
            oni,
            target_date=selected_target,
        )
    except Exception as exc:
        st.error(f"Gagal menyiapkan prediksi real-time: {exc}")
        st.stop()

    if weather.attrs.get("warning"):
        st.warning(weather.attrs["warning"])
    if oni.get("warning"):
        st.warning(oni["warning"])

    observation_date = weather.attrs["observation_date"]
    target_date = selected_target.isoformat()
    input_end_date = selected_target - timedelta(days=1)
    input_start_date = selected_target - timedelta(days=7)
    input_weather = weather.loc[
        pd.to_datetime(weather["time"]).dt.date.between(input_start_date, input_end_date)
    ].sort_values("time")
    if len(input_weather) != 7:
        st.error("Tidak tersedia jendela tujuh hari cuaca sebelum tanggal target.")
        st.stop()
    latest_weather = input_weather.iloc[-1]
    trend_dates = pd.to_datetime(input_weather["time"]).dt.strftime("%Y-%m-%d").tolist()
    trend_temps = input_weather["apparent_temp_max"].astype(float).tolist()
    data_source_label = (
        "Observasi Aktual (t+1)"
        if input_end_date <= pd.Timestamp(observation_date).date()
        else "Prakiraan Cuaca Open-Meteo (NWP)"
    )
    context_summary = {
        "Apparent Temp (H-1)": f"{latest_weather['apparent_temp_max']:.1f}°C",
        "Temp Max (H-1)": f"{latest_weather['temp_max']:.1f}°C",
        "Curah Hujan (H-1)": f"{latest_weather['precip_sum']:.1f} mm",
        "Angin Max (H-1)": f"{latest_weather['wind_speed_max']:.1f} km/j",
        "Radiasi Surya (H-1)": f"{latest_weather['radiation_sum']:.1f} MJ/m²",
        "ONI Lag 2 Bulan": f"{oni['oni_anom_lag2m']:+.2f}",
    }
    active_season = oni["seasons"][0]
    st.info(
        f"Cuaca: **{weather.attrs['source']}** · ONI: **{oni['source']}** · "
        f"Jendela input: **{input_start_date} – {input_end_date}** · "
        f"Data terakhir aktual: **{observation_date}** · "
        f"ONI aktif: **{active_season['season']} {active_season['year']} "
        f"({active_season['value']:+.2f})** · "
        f"Lag1m–3m: {oni['oni_anom_lag1m']:+.2f}, "
        f"{oni['oni_anom_lag2m']:+.2f}, {oni['oni_anom_lag3m']:+.2f}"
    )
    feature_names = FEATURE_NAMES

    try:
        active_model = load_model(model_choice)
    except Exception as exc:
        st.error(f"Model gagal dimuat: {exc}")
        st.stop()

    with st.spinner("Menjalankan inferensi model..."):
        pred_class, proba, inference_ms = predict_heat_risk(
            model_choice, tab_1d, seq_7d, feature_names=feature_names
        )

    col_main, col_side = st.columns([1.25, 1.0], gap="large")

    with col_main:
        render_risk_summary_card(
            pred_class,
            proba,
            inference_ms,
            model_choice,
            target_date=target_date,
            observation_date=observation_date,
            data_source_label=data_source_label,
        )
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