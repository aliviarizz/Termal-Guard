import os
import numpy as np
import pandas as pd

# ==============================================================================
# TAHAP 1: BACA & GABUNGKAN 7 DATASET CUACA KOTA
# ==============================================================================
files_kota = [
    'Balikpapan.csv',
    'Jakarta.csv',
    'Jayapura.csv',
    'Madiun.csv',
    'Makasar.csv',
    'Medan.csv',
    'Surabaya.csv',
]

list_df_kota = []

for file_path in files_kota:
  # Ambil nama kota dari nama file (tanpa ekstensi .csv)
  nama_kota = os.path.splitext(os.path.basename(file_path))[0]

  # Baca baris pertama untuk mengekstrak metadata geografis kota
  meta = pd.read_csv(file_path, nrows=1)
  lat = float(meta['latitude'].iloc[0])
  lon = float(meta['longitude'].iloc[0])
  elev = float(meta['elevation'].iloc[0])

  # Baca data cuaca utama dengan melewati 2 baris metadata di atasnya
  df_temp = pd.read_csv(file_path, skiprows=2)

  # Tambahkan identitas kota & koordinat spasial ke setiap baris
  df_temp['kota'] = nama_kota
  df_temp['latitude'] = lat
  df_temp['longitude'] = lon
  df_temp['elevation'] = elev

  list_df_kota.append(df_temp)

# Gabungkan seluruh kota menjadi satu DataFrame
df_weather = pd.concat(list_df_kota, ignore_index=True)

# Standarisasi nama kolom cuaca agar ringkas dan bebas karakter simbol
df_weather = df_weather.rename(
    columns={
        'shortwave_radiation_sum (MJ/m²)': 'radiation_sum',
        'temperature_2m_max (°C)': 'temp_max',
        'apparent_temperature_max (°C)': 'apparent_temp_max',
        'wind_speed_10m_max (km/h)': 'wind_speed_max',
        'precipitation_sum (mm)': 'precip_sum',
    }
)

# Konversi kolom 'time' menjadi datetime dan buat kunci 'year_month' (YYYY-MM)
df_weather['time'] = pd.to_datetime(df_weather['time'])
df_weather['year_month'] = df_weather['time'].dt.to_period('M')


# ==============================================================================
# TAHAP 2: BACA & PROSES FILE INDEKS EL NINO (oni.ascii.txt)
# ==============================================================================
# File menggunakan pemisah spasi (whitespace), gunakan sep=r'\s+'
df_oni = pd.read_csv('oni.ascii.txt', sep=r'\s+')

# Pemetaan kode musim 3-bulanan NOAA ke bulan tengah (1 = Januari ... 12 = Desember)
seas_to_month = {
    'DJF': 1,
    'JFM': 2,
    'FMA': 3,
    'MAM': 4,
    'AMJ': 5,
    'MJJ': 6,
    'JJA': 7,
    'JAS': 8,
    'ASO': 9,
    'SON': 10,
    'OND': 11,
    'NDJ': 12,
}
df_oni['month'] = df_oni['SEAS'].map(seas_to_month)

# Buat indeks periode bulanan (YYYY-MM) agar cocok dengan df_weather
df_oni['year_month'] = pd.to_datetime(
    dict(year=df_oni['YR'], month=df_oni['month'], day=1)
).dt.to_period('M')

# Urutkan secara kronologis sebelum membuat fitur lag El Nino
df_oni = df_oni.sort_values('year_month').reset_index(drop=True)

# Rekayasa Fitur El Nino (Sangat disarankan karena dampak El Nino ke Indonesia bersifat tertunda/lagged)
df_oni = df_oni.rename(
    columns={'TOTAL': 'oni_sst_total', 'ANOM': 'oni_anomaly'}
)
df_oni['oni_anom_lag1m'] = df_oni['oni_anomaly'].shift(
    1
)  # Anomali ONI 1 bulan lalu (bebas leakage)
df_oni['oni_anom_lag2m'] = df_oni['oni_anomaly'].shift(
    2
)  # Anomali ONI 2 bulan lalu
df_oni['oni_anom_lag3m'] = df_oni['oni_anomaly'].shift(
    3
)  # Anomali ONI 3 bulan lalu

# Klasifikasi fase ENSO berdasarkan standar NOAA (threshold +/- 0.5)
df_oni['enso_phase'] = np.select(
    [df_oni['oni_anomaly'] >= 0.5, df_oni['oni_anomaly'] <= -0.5],
    [1, -1],  # 1 = El Nino, -1 = La Nina, 0 = Netral
    default=0,
)

# Perluas rentang bulan ONI hingga mencakup bulan maksimum di dataset cuaca (Nov 2026)
# Lalu lakukan forward-fill (ffill) agar Okt-Nov 2026 terisi nilai valid terakhir (ASO 2026)
all_months = pd.period_range(
    start=df_oni['year_month'].min(),
    end=df_weather['year_month'].max(),
    freq='M',
)
df_oni_full = (
    df_oni.set_index('year_month')
    .reindex(all_months)
    .ffill()  # Meneruskan nilai bulan terakhir yang tersedia tanpa membocorkan masa depan
    .reset_index()
    .rename(columns={'index': 'year_month'})
)

# Pilih kolom ONI yang relevan untuk digabungkan
kolom_oni = [
    'year_month',
    'oni_sst_total',
    'oni_anomaly',
    'oni_anom_lag1m',
    'oni_anom_lag2m',
    'oni_anom_lag3m',
    'enso_phase',
]


# ==============================================================================
# TAHAP 3: MERGE DATASET CUACA & ONI + PEMBUATAN TARGET PREDIKSI (t+1)
# ==============================================================================
# Left join berdasarkan 'year_month'
df_final = pd.merge(
    df_weather, df_oni_full[kolom_oni], on='year_month', how='left'
)

# Urutkan berdasarkan kota dan tanggal (WAJIB sebelum operasi shift/lag harian)
df_final = df_final.sort_values(by=['kota', 'time']).reset_index(drop=True)

# Buat fitur historis harian (lag 1-3 hari) per kota sebagai prediktor dasar
for lag in [1, 2, 3]:
  df_final[f'temp_max_lag{lag}d'] = df_final.groupby('kota')['temp_max'].shift(
      lag
  )
  df_final[f'apparent_temp_lag{lag}d'] = df_final.groupby('kota')[
      'apparent_temp_max'
  ].shift(lag)
  df_final[f'precip_lag{lag}d'] = df_final.groupby('kota')['precip_sum'].shift(
      lag
  )

# Buat fitur musiman kalender (Day of Year) untuk membantu model menangkap pola monsun
df_final['day_of_year'] = df_final['time'].dt.dayofyear
df_final['month'] = df_final['time'].dt.month

# Buat TARGET prediksi tingkat panas 1 hari ke depan (t+1) per kota
df_final['target_temp_max_besok'] = df_final.groupby('kota')['temp_max'].shift(
    -1
)
df_final['target_apparent_temp_besok'] = df_final.groupby('kota')[
    'apparent_temp_max'
].shift(-1)

# Hapus kolom bantu 'year_month'
df_final = df_final.drop(columns=['year_month'])

# Simpan hasil gabungan ke file CSV siap pakai untuk tahap cleaning & modeling
df_final.to_csv('dataset_cuaca_elnino_merged.csv', index=False)

# ==============================================================================
# VERIFIKASI HASIL AKHIR
# ==============================================================================
print('Shape dataset final:', df_final.shape)
print(
    'Jumlah missing values per kolom (selain lag/target ujung):\n',
    df_final.isnull().sum()[df_final.isnull().sum() > 0],
)
print(
    '\nCek sampel data November 2026 (memastikan ONI terisi dengan ffill):'
)
print(
    df_final[df_final['time'] >= '2026-11-08'][
        ['kota', 'time', 'temp_max', 'oni_anomaly', 'target_temp_max_besok']
    ].head(10)
)