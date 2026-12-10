"""Weather/ONI ingestion and feature construction for real-time inference."""

from __future__ import annotations

import json
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = BASE_DIR / "data" / "cache"
SCALER_PATH = BASE_DIR / "data" / "processed" / "scaler.joblib"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
TIMEZONE = ZoneInfo("Asia/Jakarta")

CITIES = [
    "Balikpapan",
    "Jakarta",
    "Jayapura",
    "Madiun",
    "Makasar",
    "Medan",
    "Surabaya",
]

CITY_COORDS = {
    "Balikpapan": {"latitude": -1.2302285, "longitude": 116.85083, "elevation": 16.0},
    "Jakarta": {"latitude": -6.221441, "longitude": 106.856186, "elevation": 12.0},
    "Jayapura": {"latitude": -2.565905, "longitude": 140.69711, "elevation": 45.0},
    "Madiun": {"latitude": -7.627416, "longitude": 111.505104, "elevation": 68.0},
    "Makasar": {"latitude": -5.1669593, "longitude": 119.43022, "elevation": 5.0},
    "Medan": {"latitude": 3.6203866, "longitude": 98.68613, "elevation": 26.0},
    "Surabaya": {"latitude": -7.2759223, "longitude": 112.785774, "elevation": 8.0},
}

WEATHER_COLUMNS = [
    "radiation_sum",
    "temp_max",
    "apparent_temp_max",
    "wind_speed_max",
    "precip_sum",
]
DAILY_API_COLUMNS = {
    "shortwave_radiation_sum": "radiation_sum",
    "temperature_2m_max": "temp_max",
    "apparent_temperature_max": "apparent_temp_max",
    "wind_speed_10m_max": "wind_speed_max",
    "precipitation_sum": "precip_sum",
}
NUMERIC_FEATURES = [
    "radiation_sum",
    "temp_max",
    "apparent_temp_max",
    "wind_speed_max",
    "precip_sum",
    "latitude",
    "longitude",
    "elevation",
    "oni_anom_lag1m",
    "oni_anom_lag2m",
    "oni_anom_lag3m",
    "temp_max_lag1d",
    "apparent_temp_lag1d",
    "precip_lag1d",
    "temp_max_lag2d",
    "apparent_temp_lag2d",
    "precip_lag2d",
    "temp_max_lag3d",
    "apparent_temp_lag3d",
    "precip_lag3d",
    "month",
    "sin_doy",
    "cos_doy",
    "temp_range_or_heat_gap",
    "apparent_temp_diff_1d",
]
FEATURE_NAMES = NUMERIC_FEATURES + [f"kota_{city}" for city in CITIES]
ONI_SEASONS = frozenset({"DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"})


def _today() -> date:
    return datetime.now(TIMEZONE).date()


def get_target_date_bounds() -> tuple[date, date]:
    """Return the supported prediction range: today through tomorrow."""
    today = _today()
    return today, today + timedelta(days=1)


def _normalize_target_date(target_date: date | str | None) -> date:
    minimum, maximum = get_target_date_bounds()
    if target_date is None:
        return minimum
    try:
        if isinstance(target_date, datetime):
            normalized = target_date.date()
        elif isinstance(target_date, date):
            normalized = target_date
        else:
            normalized = date.fromisoformat(target_date)
    except (TypeError, ValueError) as exc:
        raise ValueError("Tanggal target harus berupa tanggal yang valid.") from exc
    if not minimum <= normalized <= maximum:
        raise ValueError(
            f"Tanggal target harus antara {minimum.isoformat()} dan {maximum.isoformat()}."
        )
    return normalized


def _cache_weather_path(city: str) -> Path:
    if city not in CITY_COORDS:
        raise ValueError(f"Kota tidak dikenal: {city}")
    return CACHE_DIR / f"weather_{city.lower()}.csv"


def _clean_weather(frame: pd.DataFrame) -> pd.DataFrame:
    required = ["time", *WEATHER_COLUMNS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Kolom cuaca tidak tersedia: {', '.join(missing)}")
    cleaned = frame[required].copy()
    cleaned["time"] = pd.to_datetime(cleaned["time"], errors="coerce").dt.date
    for column in WEATHER_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    values = cleaned[WEATHER_COLUMNS].to_numpy(dtype=float)
    cleaned = cleaned.loc[cleaned["time"].notna() & np.isfinite(values).all(axis=1)]
    return cleaned.drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)


def _has_recent_weather(frame: pd.DataFrame, through: date) -> bool:
    clean = _clean_weather(frame)
    dates = clean.loc[clean["time"] <= through, "time"].tail(10).tolist()
    return len(dates) == 10 and dates == list(pd.date_range(end=through, periods=10).date)


def _has_feature_window(frame: pd.DataFrame, target_date: date) -> bool:
    clean = _clean_weather(frame)
    required_dates = list(
        pd.date_range(end=target_date - timedelta(days=1), periods=10).date
    )
    available_dates = set(clean["time"])
    return all(day in available_dates for day in required_dates)


def get_weather_with_cache(
    city: str,
    force_refresh: bool = False,
    target_date: date | str | None = None,
) -> pd.DataFrame:
    """Fetch daily weather, preferring a current cache and falling back when offline."""
    target = _normalize_target_date(target_date)
    cache_path = _cache_weather_path(city)
    cache = None
    if cache_path.exists():
        cache = _clean_weather(pd.read_csv(cache_path))
        today = _today()
        latest_observation = today - timedelta(days=1)
        cached_on = datetime.fromtimestamp(cache_path.stat().st_mtime, TIMEZONE).date()
        if (
            not force_refresh
            and cached_on == today
            and _has_recent_weather(cache, latest_observation)
            and _has_feature_window(cache, target)
        ):
            cache.attrs.update(source="Cache Lokal", observation_date=latest_observation.isoformat())
            return cache

    coordinates = CITY_COORDS[city]
    params = {
        **coordinates,
        "daily": ",".join(DAILY_API_COLUMNS),
        "past_days": 12,
        "forecast_days": 2,
        "timezone": "Asia/Jakarta",
    }
    try:
        response = requests.get(WEATHER_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        daily = payload["daily"]
        fresh = pd.DataFrame({"time": daily["time"]})
        for api_column, feature_column in DAILY_API_COLUMNS.items():
            fresh[feature_column] = daily[api_column]
        fresh = _clean_weather(fresh)
        combined = pd.concat([cache, fresh], ignore_index=True) if cache is not None else fresh
        combined = _clean_weather(combined)
        latest_observation = _today() - timedelta(days=1)
        if not _has_recent_weather(combined, latest_observation):
            raise ValueError("API belum menyediakan 10 hari observasi harian lengkap berturut-turut.")
        if not _has_feature_window(combined, target):
            raise ValueError(
                f"API belum menyediakan data cuaca lengkap H-10 hingga H-1 untuk "
                f"target {target.isoformat()}."
            )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(cache_path, index=False)
        combined.attrs.update(source="Live API", observation_date=latest_observation.isoformat())
        return combined
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        if (
            cache is not None
            and not cache.empty
            and _has_recent_weather(cache, _today() - timedelta(days=1))
            and _has_feature_window(cache, target)
        ):
            warnings.warn(
                f"API cuaca tidak tersedia untuk {city}; digunakan cache lokal terakhir ({exc}).",
                RuntimeWarning,
                stacklevel=2,
            )
            latest = min(_today() - timedelta(days=1), max(cache["time"]))
            cache.attrs.update(
                source="Cache Lokal",
                observation_date=latest.isoformat(),
                warning=f"API cuaca tidak tersedia; data cache terakhir digunakan: {exc}",
            )
            return cache
        raise RuntimeError(f"Gagal memperoleh data cuaca untuk {city} dan cache tidak tersedia: {exc}") from exc


def _parse_oni(text: str) -> list[dict]:
    seasons = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        try:
            if fields[0] in ONI_SEASONS:
                season = fields[0]
                year = int(fields[1])
            else:
                year = int(fields[0])
                season = fields[1]
            anomaly = float(fields[3])
        except ValueError:
            continue
        if season not in ONI_SEASONS:
            continue
        if np.isfinite(anomaly):
            seasons.append({"season": season, "year": year, "value": anomaly})
    if len(seasons) < 3:
        raise ValueError("Kurang dari tiga periode ONI valid ditemukan pada respons NOAA.")
    return seasons[-3:][::-1]


def _oni_cache_is_fresh(payload: dict, today: date) -> bool:
    try:
        fetched = date.fromisoformat(payload["fetched_date"])
    except (KeyError, TypeError, ValueError):
        return False
    age = (today - fetched).days
    if age < 0 or age >= 7:
        return False
    if today.day > 6 and (fetched.year, fetched.month) != (today.year, today.month):
        return False
    return True


def get_oni_with_cache(force_refresh: bool = False) -> dict:
    """Return the latest three NOAA ONI seasons, using a seven-day local cache."""
    cache_path = CACHE_DIR / "oni_latest.json"
    today = _today()
    cached = None
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = None
        if cached and not force_refresh and _oni_cache_is_fresh(cached, today):
            result = dict(cached)
            result["source"] = "Cache Lokal"
            return result

    try:
        response = requests.get(ONI_URL, timeout=30)
        response.raise_for_status()
        seasons = _parse_oni(response.text)
        result = {
            "fetched_date": today.isoformat(),
            "seasons": seasons,
            "oni_anom_lag1m": seasons[0]["value"],
            "oni_anom_lag2m": seasons[1]["value"],
            "oni_anom_lag3m": seasons[2]["value"],
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        result["source"] = "Live API"
        return result
    except (requests.RequestException, ValueError) as exc:
        if cached and len(cached.get("seasons", [])) >= 3:
            warnings.warn(
                f"NOAA ONI tidak tersedia; digunakan cache lokal terakhir ({exc}).",
                RuntimeWarning,
                stacklevel=2,
            )
            result = dict(cached)
            result["source"] = "Cache Lokal"
            result["warning"] = f"NOAA tidak tersedia; cache terakhir digunakan: {exc}"
            return result
        raise RuntimeError(f"Gagal memperoleh ONI NOAA dan cache tidak tersedia: {exc}") from exc


def build_realtime_features(
    city: str,
    weather: pd.DataFrame,
    oni: dict,
    scaler=None,
    target_date: date | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build model-compatible feature arrays from the 10 days before a target date."""
    if city not in CITY_COORDS:
        raise ValueError(f"Kota tidak dikenal: {city}")
    target = _normalize_target_date(target_date)
    if scaler is None:
        scaler = joblib.load(SCALER_PATH)
    if getattr(scaler, "n_features_in_", None) != len(NUMERIC_FEATURES):
        raise ValueError("Scaler tidak memiliki tepat 25 fitur numerik.")
    for key in ("oni_anom_lag1m", "oni_anom_lag2m", "oni_anom_lag3m"):
        if key not in oni or not np.isfinite(float(oni[key])):
            raise ValueError(f"Nilai ONI tidak valid atau tidak tersedia: {key}")

    raw = _clean_weather(weather)
    if not _has_feature_window(raw, target):
        raise ValueError(
            f"Diperlukan data cuaca lengkap H-10 hingga H-1 untuk target {target.isoformat()}."
        )
    start_date = target - timedelta(days=10)
    end_date = target - timedelta(days=1)
    raw = raw.loc[raw["time"].between(start_date, end_date)].copy().reset_index(drop=True)

    for key, value in CITY_COORDS[city].items():
        raw[key] = value
    for lag in (1, 2, 3):
        raw[f"temp_max_lag{lag}d"] = raw["temp_max"].shift(lag)
        raw[f"apparent_temp_lag{lag}d"] = raw["apparent_temp_max"].shift(lag)
        raw[f"precip_lag{lag}d"] = raw["precip_sum"].shift(lag)
    raw["oni_anom_lag1m"] = float(oni["oni_anom_lag1m"])
    raw["oni_anom_lag2m"] = float(oni["oni_anom_lag2m"])
    raw["oni_anom_lag3m"] = float(oni["oni_anom_lag3m"])
    parsed_dates = pd.to_datetime(raw["time"])
    raw["month"] = parsed_dates.dt.month
    day_of_year = parsed_dates.dt.dayofyear
    raw["sin_doy"] = np.sin(2 * np.pi * day_of_year / 365.25)
    raw["cos_doy"] = np.cos(2 * np.pi * day_of_year / 365.25)
    raw["temp_range_or_heat_gap"] = raw["apparent_temp_max"] - raw["temp_max"]
    raw["apparent_temp_diff_1d"] = raw["apparent_temp_max"] - raw["apparent_temp_lag1d"]
    features = raw.dropna(subset=NUMERIC_FEATURES).copy()
    if len(features) < 7:
        raise ValueError("Tidak tersedia jendela fitur tujuh hari setelah perhitungan lag.")

    scaled = scaler.transform(features[NUMERIC_FEATURES])
    model_features = pd.DataFrame(scaled, columns=NUMERIC_FEATURES, index=features.index)
    for feature_city in CITIES:
        model_features[f"kota_{feature_city}"] = float(feature_city == city)
    model_features = model_features[FEATURE_NAMES].to_numpy(dtype=np.float32)
    if model_features.shape[1] != 32 or not np.isfinite(model_features).all():
        raise ValueError("Matriks fitur real-time tidak valid (harus 32 fitur finite).")

    tab_1d = model_features[-1:].reshape(1, 32)
    seq_7d = model_features[-7:].reshape(1, 7, 32)
    return tab_1d, seq_7d
