from __future__ import annotations

import os
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src import realtime_pipeline as pipeline


def _weather_payload():
    today = pipeline._today()
    dates = pd.date_range(start=today - timedelta(days=12), end=today + timedelta(days=1))
    return {
        "daily": {
            "time": dates.strftime("%Y-%m-%d").tolist(),
            "shortwave_radiation_sum": [18.0 + index / 10 for index in range(len(dates))],
            "temperature_2m_max": [30.0 + index / 10 for index in range(len(dates))],
            "apparent_temperature_max": [35.0 + index / 10 for index in range(len(dates))],
            "wind_speed_10m_max": [12.0] * len(dates),
            "precipitation_sum": [2.0] * len(dates),
        }
    }


class _Response:
    def __init__(self, *, payload=None, text=""):
        self.payload = payload
        self.text = text

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_weather_cache_cold_then_warm(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CACHE_DIR", tmp_path)
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _Response(payload=_weather_payload())

    monkeypatch.setattr(pipeline.requests, "get", fake_get)
    started = time.perf_counter()
    target_date = pipeline.get_target_date_bounds()[1]
    cold = pipeline.get_weather_with_cache("Jakarta", target_date=target_date)
    cold_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    warm = pipeline.get_weather_with_cache("Jakarta", target_date=target_date)
    warm_ms = (time.perf_counter() - started) * 1000

    assert len(calls) == 1
    assert calls[0][1]["params"]["past_days"] == 12
    assert calls[0][1]["params"]["forecast_days"] == 2
    assert cold.attrs["source"] == "Live API"
    assert warm.attrs["source"] == "Cache Lokal"
    cache_path = tmp_path / "weather_jakarta.csv"
    assert cache_path.exists()
    stale_mtime = time.time() - 24 * 60 * 60
    os.utime(cache_path, (stale_mtime, stale_mtime))
    refreshed = pipeline.get_weather_with_cache("Jakarta", target_date=target_date)
    assert len(calls) == 2
    assert refreshed.attrs["source"] == "Live API"
    print(f"WEATHER_CACHE cold_api_ms={cold_ms:.2f} warm_cache_ms={warm_ms:.2f}")


def test_oni_cache_cold_then_warm(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CACHE_DIR", tmp_path)
    text = "\n".join(
        [
            "JAS 2026 27.01 0.41",
            "ASO 2026 27.22 0.58",
            "SON 2026 27.44 0.73",
        ]
    )
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _Response(text=text)

    monkeypatch.setattr(pipeline.requests, "get", fake_get)
    live = pipeline.get_oni_with_cache()
    cached = pipeline.get_oni_with_cache()

    assert live["oni_anom_lag1m"] == pytest.approx(0.73)
    assert cached["source"] == "Cache Lokal"
    assert len(calls) == 1
    assert (tmp_path / "oni_latest.json").exists()

    def offline(*args, **kwargs):
        raise pipeline.requests.ConnectionError("simulated offline")

    monkeypatch.setattr(pipeline.requests, "get", offline)
    with pytest.warns(RuntimeWarning, match="cache lokal terakhir"):
        fallback = pipeline.get_oni_with_cache(force_refresh=True)
    assert fallback["source"] == "Cache Lokal"
    assert "NOAA tidak tersedia" in fallback["warning"]


def test_weather_falls_back_to_cache_on_api_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        pipeline.requests,
        "get",
        lambda *args, **kwargs: _Response(payload=_weather_payload()),
    )
    pipeline.get_weather_with_cache("Jakarta")

    def offline(*args, **kwargs):
        raise pipeline.requests.ConnectionError("simulated offline")

    monkeypatch.setattr(pipeline.requests, "get", offline)
    with pytest.warns(RuntimeWarning, match="cache lokal terakhir"):
        result = pipeline.get_weather_with_cache("Jakarta", force_refresh=True)
    assert result.attrs["source"] == "Cache Lokal"
    assert "API cuaca tidak tersedia" in result.attrs["warning"]


def _ten_day_weather():
    end = pipeline._today() - timedelta(days=1)
    dates = pd.date_range(end=end, periods=10)
    return pd.DataFrame(
        {
            "time": dates,
            "radiation_sum": np.linspace(17, 21, 10),
            "temp_max": np.linspace(30, 32, 10),
            "apparent_temp_max": np.linspace(35, 38, 10),
            "wind_speed_max": np.linspace(10, 14, 10),
            "precip_sum": np.linspace(0, 5, 10),
        }
    )


def test_realtime_feature_shapes_order_and_finite_values():
    from app import predict_heat_risk

    assert len(pipeline.FEATURE_NAMES) == 32
    oni = {
        "oni_anom_lag1m": 0.7,
        "oni_anom_lag2m": 0.5,
        "oni_anom_lag3m": 0.3,
    }
    scaler = pipeline.joblib.load(pipeline.SCALER_PATH)
    inputs = {}
    for city in ("Jakarta", "Surabaya"):
        tab, seq = pipeline.build_realtime_features(city, _ten_day_weather(), oni, scaler=scaler)
        assert tab.shape == (1, 32)
        assert seq.shape == (1, 7, 32)
        assert tab.dtype == np.float32
        assert seq.dtype == np.float32
        assert np.isfinite(tab).all() and np.isfinite(seq).all()
        assert tab[0, 25 + pipeline.CITIES.index(city)] == 1
        inputs[city] = (tab, seq)

    sample_results = []
    for city, (tab, seq) in inputs.items():
        for model_choice in (
            "Tuned XGBoost (Model Utama - Rekomendasi)",
            "Optimized LSTM (Deep Learning)",
            "Tuned Decision Tree (Baseline)",
        ):
            _, proba, inference_ms = predict_heat_risk(
                model_choice, tab, seq, feature_names=pipeline.FEATURE_NAMES
            )
            predicted_class = int(np.argmax(proba))
            assert 0 <= predicted_class <= 3
            assert proba.shape == (4,)
            assert np.isfinite(proba).all()
            assert proba.sum() == pytest.approx(1.0, abs=1e-4)
            assert inference_ms >= 0
            sample_results.append((city, model_choice.split(" (")[0], predicted_class, float(proba.max()), inference_ms))
    for result in sample_results:
        print(
            "REALTIME_SAMPLE "
            f"city={result[0]} model={result[1]} class={result[2]} "
            f"top_probability={result[3]:.4f} inference_ms={result[4]:.2f}"
        )


def test_realtime_features_use_selected_target_window_and_reject_out_of_range():
    target = pipeline.get_target_date_bounds()[1]
    dates = pd.date_range(end=target - timedelta(days=1), periods=10)
    weather = pd.DataFrame(
        {
            "time": dates,
            "radiation_sum": np.linspace(17, 21, 10),
            "temp_max": np.linspace(30, 32, 10),
            "apparent_temp_max": np.linspace(35, 38, 10),
            "wind_speed_max": np.linspace(10, 14, 10),
            "precip_sum": np.linspace(0, 5, 10),
        }
    )
    oni = {
        "oni_anom_lag1m": 0.7,
        "oni_anom_lag2m": 0.5,
        "oni_anom_lag3m": 0.3,
    }

    tab, sequence = pipeline.build_realtime_features(
        "Jakarta",
        weather,
        oni,
        scaler=pipeline.joblib.load(pipeline.SCALER_PATH),
        target_date=target,
    )
    assert tab.shape == (1, 32)
    assert sequence.shape == (1, 7, 32)
    with pytest.raises(ValueError, match="Tanggal target harus antara"):
        pipeline.build_realtime_features(
            "Jakarta",
            weather,
            oni,
            scaler=pipeline.joblib.load(pipeline.SCALER_PATH),
            target_date=target + timedelta(days=1),
        )


def test_target_date_bounds_are_dynamic_today_through_tomorrow(monkeypatch):
    today = date(2026, 12, 10)
    monkeypatch.setattr(pipeline, "_today", lambda: today)

    assert pipeline.get_target_date_bounds() == (today, today + timedelta(days=1))
    assert pipeline._normalize_target_date(today) == today
    assert pipeline._normalize_target_date(today + timedelta(days=1)) == today + timedelta(days=1)
    with pytest.raises(ValueError, match="Tanggal target harus antara"):
        pipeline._normalize_target_date(today + timedelta(days=2))


def test_app_contains_no_historical_mode_or_csv_dependencies():
    import inspect

    import app

    source = inspect.getsource(app)
    assert not hasattr(app, "load_aligned_test_data")
    assert not hasattr(app, "resolve_raw_dataset_path")
    assert not hasattr(app, "LEAKAGE_COLS")
    assert "Mode Data" not in source
    assert "Evaluasi Historis" not in source
    assert "X_test.csv" not in source
    assert "y_test.csv" not in source
    assert "dataset_cuaca_elnino_merged.csv" not in source
