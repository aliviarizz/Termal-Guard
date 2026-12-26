## INFORMASI PROYEK

**Judul Proyek:**  
Prediksi Level Risiko Stres Panas Satu Hari ke Depan bagi Pekerja Lapangan dengan Mempertimbangkan Kondisi El Niño

**Nama Mahasiswa:** 
1. Novandy Triarto Wahyono
2. Alivia Rizka Wardani

**NIM:**
1. 244311053
2. 244311035 

**Program Studi:** Teknologi Rekayasa Perangkat Lunak  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.    
**Tahun Akademik:** 2026 / Semester 5  
**Link GitHub Repository:** https://github.com/aliviarizz/Termal-Guard  
**Link Video Pembahasan:** https://drive.google.com/file/d/1S2GR_Q_z_xB_EYt7v7g_38zj_w_iqA81/view?usp=sharing  
**Link Deploy Aplikasi (Streamlit):** https://termal-guard-madiun-raya.streamlit.app/
**SDG yang Dipilih:** SDG 13 - Penanganan Perubahan Iklim  
**Target SDG yang Relevan:** Target 13.1: memperkuat ketahanan dan kapasitas adaptasi terhadap bahaya terkait iklim dan bencana alam. Pendukung SDG 8 - keselamatan dan kesehatan kerja 

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang
Pekerja lapangan seperti buruh konstruksi, petani, dan petugas kebersihan bekerja langsung di bawah terik matahari, sehingga berisiko mengalami kelelahan panas (heat exhaustion) dan heat stroke. BMKG menyatakan El Niño 2026 sudah masuk kategori kuat, dan suhu maksimum pada akhir Oktober 2026 tercatat mencapai 38°C atau lebih di Jawa Timur.

Prakiraan cuaca yang tersedia umumnya hanya menampilkan angka suhu, belum menunjukkan tingkat risiko yang bisa dipakai untuk mengatur jam dan beban kerja. Padahal bahaya panas bergantung pada kombinasi suhu dan kelembapan (misalnya melalui heat index), bukan suhu saja. Karena itu, proyek ini memprediksi level risiko stres panas satu hari ke depan sebagai peringatan dini, dan menambahkan indeks El Niño sebagai fitur untuk melihat apakah kondisi iklim global membantu prediksi.

Manfaat proyek: penyedia kerja dan pekerja dapat menyesuaikan jam kerja, waktu istirahat, dan beban kerja sebelum hari yang berbahaya tiba.

**Referensi (berformat APA/IEEE):**
> Amin, M. D. I., Hidayat, J. J., Setyowati, C., Fitri, E. K., Anggraini, A. N., & Werdana, A. P. (2025, November). Implementasi Model LSTM Untuk Peramalan Curah Hujan Di Bekasi Dengan Pemanfaatan Data Cuaca BMKG. Jurnal Teknologi Informasi Digital (JTID), 1(2), 90–99. https://jurnal.ipdig.id/index.php/jtid/article/view/200
> 
> Copernicus Climate Change Service (C3S). (2024). ERA5-Land daily aggregated data from 1950 to present. ECMWF. https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land
> 
> Fadhila, A. N., Santiasih, I., & Disrinama, A. M. (2021). Kenyamanan Termal dan Faktor Individu yang Mempengaruhi Kejadian Heat Strain pada Pekerja. Jurnal Envirotek, 13(1), 60–66. https://envirotek.upnjatim.ac.id/index.php/envirotek/article/view/99
> 
> World Meteorological Organization (WMO). (2024). State of the Global Climate 2023. https://wmo.int/publication-series/state-of-global-climate/state-of-global-climate-2023

> National Aeronautics and Space Administration (NASA). (2024). NASA Prediction of Worldwide Energy Resources (POWER) Data Access Viewer (Version 2.6.25) [Dataset]. NASA Langley Research Center. nasa.gov. https://power.larc.nasa.gov/data-access-viewer/


### 2.2 Keterkaitan dengan SDGs 

Ide proyek **berasal dari mahasiswa** dan harus selaras dengan **salah satu** dari 17 Sustainable Development Goals (daftar dan contoh inspirasi ada di Lampiran A).

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | 	SDG 13 – Penanganan Perubahan Iklim |
| **Target SDG** | Target (misal 3.4, 13.1) mana yang paling relevan? | 	Target 13.1: memperkuat ketahanan dan kapasitas adaptasi terhadap bahaya terkait iklim dan bencana alam. Pendukung: SDG 8 target 8.8 (keselamatan dan kesehatan kerja). |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Gelombang panas akibat fenomena El Niño meningkatkan risiko kecelakaan kerja dan *heat stroke* pada pekerja outdoor (konstruksi, pertanian, kebersihan). |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | ML dipakai untuk memprediksi level risiko hari berikutnya dari pola cuaca beberapa hari terakhir dan indeks El Niño. Mampu memetakan pola temporal dan non-linear antar variabel atmosferik ((T_{max}), kelembapan, angin, indeks ONI) untuk memberikan rekomendasi level risiko stres panas (t+1). |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | Menyediakan *early warning system* berbasis data presisi bagi manajer K3/lapangan dalam merencanakan jam istirahat dan perlindungan pekerja harian. |
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | Prediksi yang terlalu rendah (false negative) dapat membuat pekerja dipaksa bekerja pada kondisi berbahaya, sehingga recall kelas High/Extreme diutamakan |

**Sumber ide:** Pemberitaan El Niño kuat 2026 dan suhu ekstrem di sejumlah wilayah Indonesia, serta belum adanya prakiraan yang menerjemahkan suhu menjadi level risiko kerja.


### 2.3 Ringkasan Alur Lifecycle Proyek
[L] Data cuaca harian ERA5-Land dari tujuh kota dan indeks El Niño dikumpulkan, lalu level risiko hari berikutnya dibentuk dari heat index.    
[M] Tiga model dirancang: Decision Tree sebagai baseline, XGBoost sebagai model advanced, dan LSTM sebagai model deep learning.     
[O] Model dilatih dan dioptimasi dengan validation set berbasis waktu, termasuk tuning hyperparameter dan penanganan kelas tidak seimbang.     
[P] Ketiganya dievaluasi pada test set dengan macro F1 dan recall kelas High/Extreme, lalu satu iterasi perbaikan dilakukan berdasarkan temuan evaluasi.    

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements

1. Prakiraan cuaca konvensional belum mentranslasikan parameter iklim menjadi level risiko stres panas harian (t+1), sehingga sulit dijadikan acuan operasional untuk mengatur jam dan beban kerja pekerja lapangan.
2. Belum tereksplorasinya sejauh mana integrasi fitur iklim harian ERA5 dengan Indeks El Niño (ONI) mampu meningkatkan akurasi peramalan risiko stres panas harian dibanding hanya menggunakan variabel cuaca lokal.
3. Frekuensi kemunculan hari berisiko tinggi yang jauh lebih sedikit dibanding hari biasa menciptakan ketidakseimbangan data (imbalanced data) yang berpotensi memicu bias prediksi model.
4. Tingginya bahaya keselamatan kerja akibat kesalahan prediksi risiko yang terlalu rendah (false negative) menuntut perancangan model (Baseline, Advanced ML, dan LSTM) yang dioptimasi khusus untuk memaksimalkan sensitivitas (Recall) pada kelas risiko bahaya.   

### 3.2 Formulasi Learning Problem 

Rumuskan masalah dalam kerangka *Learning Problem*:

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | Level risiko stres panas pada hari berikutnya (t+1) dengan 4 kelas: Low, Moderate, High, Extreme, berdasarkan formulasi Heat Index NOAA. Jenis tugas: Time Series Multiclass Classification |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | Meminimalkan *Categorical Cross-Entropy Loss*. Metrik evaluasi utama: **Recall & Macro F1-Score** (fokus *High Recall* pada kelas *High/Extreme*). |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | Data iklim harian reanalisis ERA5-Land (via Open-Meteo API) dari 7 kota (Madiun, Surabaya, Jakarta, Medan, Balikpapan, Makassar, Jayapura) periode 2021–2026, ditambah indeks El Niño dari NOAA CPC. Perkiraan ≥ 12.000 baris. Data deret waktu tidak i.i.d., sehingga pembagian data dilakukan berdasarkan waktu. Pembagian data dilakukan secara Chronological / Time-Based Split dengan rasio 80% data latih (periode 2021–2025) dan 20% data uji (periode 2026) |

### 3.3 Goals

1. Membangun model klasifikasi yang memprediksi level risiko stres panas satu hari ke depan untuk 7 kota.
2. Membandingkan tiga pendekatan (baseline, advanced, deep learning) dengan metrik macro F1 dan recall kelas High/Extreme, serta pembanding naif (level besok = level hari ini).
3. Mencapai recall kelas High/Extreme minimal 0,80 pada test set (target awal, dapat disesuaikan setelah melihat data).
4. Menguji apakah penambahan indeks El Niño meningkatkan performa, dan melaporkan hasilnya terpisah untuk periode El Niño.
5. Kontribusi SDG: menghasilkan model peringatan dini risiko panas yang mendukung adaptasi terhadap bahaya iklim (target 13.1) dan keselamatan pekerja (target 8.8).

### 3.4 Solution Approach  **[M]**

Mahasiswa **WAJIB** menggunakan minimal **tiga model** dengan komposisi sebagai berikut:
#### **Model 1 – Baseline Model**
Model sederhana sebagai pembanding dasar.
- **Pilihan Model:** Decision Tree Classifier
- **Alasan Pemilihan:** Digunakan sebagai pembanding dasar (*benchmark*) non-linear sederhana berbasis struktur pohon keputusan. Model ini sangat cocok untuk menguji seberapa efektif pemotongan ambang batas (*thresholding*) parameter cuaca sebelum dibagikan ke model *advanced* (XGBoost).
  
#### **Model 2 – Advanced / ML Model**
Model machine learning yang lebih kompleks.
- **Pilihan Model:** XGBoost Classifier
- **Alasan Pemilihan:** Mampu menangani hubungan non-linear antar variabel tabular iklim, tahan terhadap *outliers*, serta memiliki mekanisme *gradient boosting* yang sangat efektif untuk data terstruktur.

#### **Model 3 – Deep Learning Model**
Model deep learning yang sesuai dengan jenis data.
**Pilihan Implementasi (pilih salah satu sesuai dataset):**  
**A. Time Series:**
- **Pilihan Model:** Long Short-Term Memory (LSTM) Network
- **Jenis Deep Learning:** Recurrent Neural Network (RNN) - Time Series / Sequential Prediction
- **Alasan Pemilihan:** Struktur memori sel LSTM sangat ideal untuk menangkap pola akumulasi temporal, tren sekuensial harian, serta dependensi jangka panjang dari efek El Niño pada parameter cuaca.

---

## 4. DATA UNDERSTANDING  **[L]**
### 4.1 Informasi Dataset
**Sumber Dataset:**  
Dataset pada proyek ini merupakan hasil penggabungan (*merging*) dua sumber data iklim dan meteorologi terbuka:
1. **Data Cuaca Harian Historis (ERA5-Land via Open-Meteo Historical Weather API):**  
   - URL: https://open-meteo.com/en/docs/historical-weather-api
   - Cakupan: 7 kota di Indonesia (`Balikpapan`, `Jakarta`, `Jayapura`, `Madiun`, `Makasar`, `Medan`, `Surabaya`) selama periode **1 Januari 2021 – 10 November 2026** (2.140 hari per kota)[cite: 4].
2. **Data Indeks El Niño (NOAA Climate Prediction Center – Oceanic Niño Index / ONI):**  
   - URL: https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt
   - Cakupan: Nilai rata-rata suhu permukaan laut (*Sea Surface Temperature* / SST) dan anomali 3-bulanan berjalan (*3-month running mean*) di wilayah Niño 3.4 ($5^\circ\text{N}–5^\circ\text{S}, 120^\circ–170^\circ\text{W}$).

**Deskripsi Dataset:**
- **Jumlah baris (rows):** 14.980 baris (2.140 hari $\times$ 7 kota)
- **Jumlah kolom (columns/features):** 29 kolom (27 kolom fitur/identitas/lag + 2 variabel numerik kandidat dasar pembentukan kelas risiko stres panas $t+1$)
- **Tipe data:** Time Series Multivariat & Spasial-Tabular (`float64`: 25 kolom, `int64`: 2 kolom, `object`: 2 kolom)
- **Ukuran dataset:** 2,31 MB (2.425.756 bytes di disk; 4,73 MB konsumsi memori RAM)
- **Format file:** CSV (`.csv`) — `dataset_cuaca_elnino_merged.csv`

### 4.2 Deskripsi Fitur
Jelaskan setiap fitur/kolom yang ada dalam dataset.
**Contoh tabel:**
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| `time` | String (`object`) | Tanggal pencatatan pengamatan cuaca harian (`2021-01-01` s.d. `2026-11-10`, 2.140 hari unik) | `2021-01-01`, `2021-01-02`, `2021-01-03` |
| `kota` | Categorical (`object`) | Nama kota lokasi pengamatan (7 kota unik) | `Balikpapan`, `Jakarta`, `Jayapura` |
| `latitude` | Float (`float64`) | Koordinat garis lintang lokasi pengamatan dalam derajat (`-7.63` s.d. `3.62`, mean `-3.78`) | `-1.23`, `-6.22`, `-2.57` |
| `longitude` | Float (`float64`) | Koordinat garis bujur lokasi pengamatan dalam derajat (`98.69` s.d. `140.70`, mean `115.26`) | `116.85`, `106.86`, `140.70` |
| `elevation` | Float (`float64`) | Ketinggian permukaan lokasi pengamatan dalam meter dpl (`5.00` s.d. `68.00` m, mean `25.71` m) | `16.00`, `12.00`, `45.00` |
| `radiation_sum` | Float (`float64`) | Total radiasi surya gelombang pendek harian dalam $\text{MJ/m}^2$ (`1.04` s.d. `27.31`, mean `18.85`) | `19.27`, `20.05`, `20.53` |
| `temp_max` | Float (`float64`) | Suhu udara maksimum harian pada ketinggian 2 meter dalam $^\circ\text{C}$ (`24.00` s.d. `39.10`, mean `30.72`) | `30.10`, `29.00`, `30.00` |
| `apparent_temp_max` | Float (`float64`) | Suhu terasa (*Heat Index*) maksimum harian pada hari ke-$t$ dalam $^\circ\text{C}$ (`28.10` s.d. `43.40`, mean `36.57`) | `36.70`, `36.00`, `37.10` |
| `wind_speed_max` | Float (`float64`) | Kecepatan angin maksimum harian pada ketinggian 10 meter dalam km/jam (`3.30` s.d. `35.50`, mean `13.09`) | `11.30`, `9.30`, `10.30` |
| `precip_sum` | Float (`float64`) | Total akumulasi curah hujan harian dalam mm (`0.00` s.d. `295.80`, mean `8.37`) | `10.30`, `7.50`, `15.50` |
| `oni_sst_total` | Float (`float64`) | Suhu permukaan laut rata-rata 3-bulanan di wilayah Niño 3.4 dalam $^\circ\text{C}$ (`25.55` s.d. `29.23`, mean `27.15`) | `25.55`, `25.92`, `26.48` |
| `oni_anomaly` | Float (`float64`) | Indeks anomali ONI 3-bulanan bulan berjalan dalam $^\circ\text{C}$ (`-0.99` s.d. `2.46`, mean `0.09`) | `-0.99`, `-0.85`, `-0.74` |
| `oni_anom_lag1m` | Float (`float64`) | Anomali indeks ONI 1 bulan sebelumnya ($m-1$) dalam $^\circ\text{C}$ (`-1.06` s.d. `2.16`, mean `0.03`) | `-1.06`, `-0.99`, `-0.85` |
| `oni_anom_lag2m` | Float (`float64`) | Anomali indeks ONI 2 bulan sebelumnya ($m-2$) dalam $^\circ\text{C}$ (`-1.11` s.d. `1.99`, mean `-0.02`) | `-1.11`, `-1.06`, `-0.99` |
| `oni_anom_lag3m` | Float (`float64`) | Anomali indeks ONI 3 bulan sebelumnya ($m-3$) dalam $^\circ\text{C}$ (`-1.11` s.d. `1.99`, mean `-0.07`) | `-1.00`, `-1.11`, `-1.06` |
| `enso_phase` | Categorical (`float64`) | Fase ENSO berdasarkan ambang ONI $\pm 0,5^\circ\text{C}$ (`-1.0`: La Niña, `0.0`: Netral, `1.0`: El Niño) | `-1.00`, `0.00`, `1.00` |
| `temp_max_lag1d` | Float (`float64`) | Suhu udara maksimum 1 hari sebelumnya ($t-1$) dalam $^\circ\text{C}$ (`24.00` s.d. `39.10`, mean `30.72`) | `30.10`, `29.00`, `30.00` |
| `apparent_temp_lag1d` | Float (`float64`) | Suhu terasa (*Heat Index*) maksimum 1 hari sebelumnya ($t-1$) dalam $^\circ\text{C}$ (`28.10` s.d. `43.40`, mean `36.57`) | `36.70`, `36.00`, `37.10` |
| `precip_lag1d` | Float (`float64`) | Akumulasi curah hujan 1 hari sebelumnya ($t-1$) dalam mm (`0.00` s.d. `295.80`, mean `8.37`) | `10.30`, `7.50`, `15.50` |
| `temp_max_lag2d` | Float (`float64`) | Suhu udara maksimum 2 hari sebelumnya ($t-2$) dalam $^\circ\text{C}$ (`24.00` s.d. `39.10`, mean `30.72`) | `30.10`, `29.00`, `30.00` |
| `apparent_temp_lag2d` | Float (`float64`) | Suhu terasa (*Heat Index*) maksimum 2 hari sebelumnya ($t-2$) dalam $^\circ\text{C}$ (`28.10` s.d. `43.40`, mean `36.57`) | `36.70`, `36.00`, `37.10` |
| `precip_lag2d` | Float (`float64`) | Akumulasi curah hujan 2 hari sebelumnya ($t-2$) dalam mm (`0.00` s.d. `295.80`, mean `8.37`) | `10.30`, `7.50`, `15.50` |
| `temp_max_lag3d` | Float (`float64`) | Suhu udara maksimum 3 hari sebelumnya ($t-3$) dalam $^\circ\text{C}$ (`24.00` s.d. `39.10`, mean `30.72`) | `30.10`, `29.00`, `30.00` |
| `apparent_temp_lag3d` | Float (`float64`) | Suhu terasa (*Heat Index*) maksimum 3 hari sebelumnya ($t-3$) dalam $^\circ\text{C}$ (`28.10` s.d. `43.40`, mean `36.57`) | `36.70`, `36.00`, `37.10` |
| `precip_lag3d` | Float (`float64`) | Akumulasi curah hujan 3 hari sebelumnya ($t-3$) dalam mm (`0.00` s.d. `295.80`, mean `8.38`) | `10.30`, `7.50`, `15.50` |
| `day_of_year` | Integer (`int64`) | Urutan hari dalam kalender tahunan (`1` s.d. `366`, mean `179.34`) | `1`, `2`, `3` |
| `month` | Integer (`int64`) | Bulan kalender (`1` s.d. `12`, mean `6.40`) | `1`, `2`, `3` |
| `target_temp_max_besok` | Float (`float64`) | Suhu udara maksimum 1 hari ke depan ($t+1$) dalam $^\circ\text{C}$ sebagai variabel referensi (`24.00` s.d. `39.10`, mean `30.72`) | `29.00`, `30.00`, `29.70` |
| `target_apparent_temp_besok` | Float (`float64`) | **Dasar Pembentukan Target ($t+1$):** Suhu terasa (*Heat Index*) maksimum 1 hari ke depan (`28.10` s.d. `43.40`, mean `36.57`) yang akan dikategorikan menjadi 4 kelas risiko stres panas (*Low, Moderate, High, Extreme*) | `36.00`, `37.10`, `35.90` |

### 4.3 Kondisi Data

Kondisi dan permasalahan data:

Berdasarkan hasil pemeriksaan kualitas dan distribusi data pada `dataset_cuaca_elnino_merged.csv` (14.980 baris, 29 kolom), kondisi dan permasalahan data dirinci sebagai berikut:

- **Missing Values:**  
  **Ada, sebesar 0,19% dari total dataset (28 baris dari 14.980 baris)**. Seluruh nilai kosong (`NaN`) bukan berasal dari kerusakan data mentah, melainkan konsekuensi alami dari pergeseran deret waktu (*time-series shifting*) pada batas awal dan akhir setiap kota:
  - Fitur historis *lag* 1–3 hari (`temp_max_lag1d` s.d. `precip_lag3d`) memiliki masing-masing **7 `NaN` (0,0467%)** pada tanggal awal `2021-01-01`, **14 `NaN` (0,0935%)** hingga hari ke-2, dan **21 `NaN` (0,1402%)** hingga hari ke-3 di 7 kota.
  - Variabel target esok hari (`target_temp_max_besok` dan `target_apparent_temp_besok`) memiliki **7 `NaN` (0,0467%)** pada tanggal terakhir `2026-11-10` karena observasi tanggal `2026-11-11` belum tersedia.
  - Seluruh variabel meteorologi utama dan indeks ONI memiliki **0% *missing values***.

- **Duplicate Data:**  
  **Tidak ada (0 baris duplikat)**. Pengecekan duplikasi identik di seluruh 29 kolom maupun duplikasi pada kunci komposit `(kota, time)` menghasilkan **0 baris**, sehingga setiap kota memiliki tepat satu rekaman harian yang unik.

- **Outliers:**  
  **Ada**, terdeteksi menggunakan metode *Interquartile Range* ($1,5 \times \text{IQR}$) pada seluruh fitur numerik utama:
  - `precip_sum`: **666 observasi (4,45%)** melampaui batas atas `29,55 mm` (maksimum `295,80 mm`), merepresentasikan kejadian hujan lebat/badai tropis.
  - `oni_anomaly`: **497 observasi (3,32%)** melampaui batas atas `+2,17°C` (maksimum `+2,46°C`), merepresentasikan fase puncak El Niño kuat pada tahun 2026.
  - `wind_speed_max`: **470 observasi (3,14%)** berada di atas `23,25 km/jam` (maksimum `35,50 km/jam`).
  - `radiation_sum`: **375 observasi (2,50%)** berada di bawah batas bawah `8,96 MJ/m²` (minimum `1,04 MJ/m²`) akibat tutupan awan tebal.
  - `temp_max`: **366 observasi (2,44%)** berada di luar rentang `26,05°C – 35,25°C` (maksimum `39,10°C`).
  - `apparent_temp_max`: **162 observasi (1,08%)** berada di luar rentang `31,25°C – 42,05°C` (maksimum `43,40°C`).
  - *Catatan:* Seluruh *outlier* tersebut merupakan fenomena cuaca ekstrem yang valid secara fisik (bukan *error* sensor), sehingga dipertahankan agar model mampu mengenali kondisi bahaya panas ekstrem.

- **Imbalanced Data:**  
  **Ada (ketidakseimbangan kelas moderat–tinggi)**. Hasil simulasi pengkategorian `target_apparent_temp_besok` (14.973 baris valid) menunjukkan:
  - Penggunaan ambang batas *Heat Index* NOAA standar subtropis (`<27°C`, `27–32°C`, `32–41°C`, `≥41°C`) menyebabkan kelas `Low (<27°C)` kosong (**0 sampel / 0,00%**) dan kelas `High` mendominasi hingga **97,08% (14.536 sampel)** karena karakteristik iklim tropis Indonesia yang hangat sepanjang tahun.
  - Dengan kalibrasi ambang batas iklim tropis (`Low: <33°C`, `Moderate: 33–36°C`, `High: 36–39°C`, `Extreme: ≥39°C`), keempat kelas terisi dengan proporsi: **High = 52,23% (7.821 sampel)**, **Moderate = 30,90% (4.627 sampel)**, **Extreme = 11,52% (1.725 sampel)**, dan **Low = 5,34% (800 sampel)** (rasio kelas mayoritas terhadap minoritas sekitar **9,8 : 1**).

- **Noise:**  
  **Sangat minimal (data bersih secara fisis)**. Pemeriksaan konsistensi fisis menunjukkan **0 nilai mustahil** (tidak ada curah hujan, radiasi surya, maupun kecepatan angin bernilai negatif). Hanya ditemukan **4 kejadian (0,03%)** lonjakan suhu maksimum harian $\Delta T > 6^\circ\text{C}$ antar hari berturut-turut, yang merepresentasikan perubahan cuaca mendadak (seperti hujan badai setelah hari terik), bukan *noise* acak.

- **Data Quality Issues:**  
  1. **Perbedaan Resolusi Temporal Antar Sumber:** Data cuaca beresolusi harian, sedangkan indeks ONI NOAA beresolusi rata-rata 3-bulanan berjalan dengan pembaruan terakhir pada musim `ASO 2026` (September 2026). Untuk mengisi data cuaca Oktober–November 2026 tanpa membocorkan informasi masa depan, diterapkan metode *forward-fill* (`ffill`) dari nilai ONI valid terakhir (`+2,46°C`).
  2. **Kontinuitas Kalender Terjaga:** Pengecekan rentang tanggal harian di seluruh 7 kota memastikan **0 tanggal yang hilang/bolong** antara `2021-01-01` hingga `2026-11-10`.
  3. **Penyesuaian Rasio Split Kronologis:** Pemotongan langsung pada batas pergantian tahun `2025` ke `2026` menghasilkan rasio **85,37% : 14,63%** (`12.782` vs `2.191` baris), sehingga pada tahap *Data Splitting* (Bab 5.4) pembagian akan diselaraskan menjadi **Train / Validation / Test** berbasis waktu agar sesuai dengan kebutuhan *tuning* model tanpa kebocoran data.

- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):**  
  1. **Non-i.i.d. (*Autocorrelation* Temporal & Spasial):** Data deret waktu harian saling bergantung antar hari berurutan (*serial correlation*) dan terkelompok per lokasi kota, sehingga **tidak memenuhi asumsi *independent and identically distributed* (i.i.d.)**. Pembagian data wajib menggunakan *chronological split* (urutan waktu), bukan *random split*.
  2. **Pergeseran Distribusi (*Covariate Shift*) Train vs Test:** Data periode `2021–2025` didominasi kondisi La Niña dan Netral (rata-rata `oni_anomaly = -0,10`), sedangkan periode `2026` didominasi fase El Niño kuat (rata-rata `oni_anomaly = +1,17`). Kondisi ini menguji ketangguhan generalisasi model saat menghadapi rezim iklim panas ekstrem.
  3. **Potensi *Data Leakage*:** Tiga risiko kebocoran data dimitigasi secara ketat: (a) kebocoran antar-kota saat membuat fitur *lag* dan target $t+1$ (dicegah dengan pengelompokan `.groupby('kota')`), (b) kebocoran statistik masa depan saat *scaling* (dicegah dengan melakukan `fit()` *scaler* hanya pada data *training*), dan (c) jeda rilis indeks ONI bulanan di dunia nyata (dimitigasi dengan menyediakan fitur *lag* `oni_anom_lag1m` hingga `oni_anom_lag3m`).

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

Eksplorasi data dilakukan untuk memahami variasi spasial risiko stres panas antar kota, memvalidasi pengaruh fenomena El Niño terhadap peningkatan suhu terasa (*Heat Index*), serta mengukur kekuatan korelasi fitur historis dan indeks ONI terhadap target prediksi satu hari ke depan ($t+1$).

#### Visualisasi 1: Proporsi Level Risiko Stres Panas Esok Hari ($t+1$) per Kota
![Proporsi Level Risiko Stres Panas per Kota](reports/figures/eda_1_distribusi_risiko_per_kota.png)

**Insight:**  
- **Variasi Risiko Spasial yang Tajam:** Jakarta (**22,81%**) dan Madiun (**21,18%**) mencatat frekuensi hari berisiko **`Extreme (≥39°C)`** tertinggi dibandingkan kota lainnya, diikuti oleh Medan (**14,31%**) dan Surabaya (**10,05%**). Sebaliknya, Makasar hanya mencatat **0,84%** hari `Extreme` dan didominasi oleh kategori `High` (**50,86%**) serta `Moderate` (**38,76%**).
- **Dominasi Kelas `High` & Ketimpangan Kelas:** Di seluruh 7 kota, kategori `High (36–39°C)` merupakan kelas mayoritas dengan proporsi antara **44,65% (Balikpapan)** hingga **64,05% (Jayapura)**, sementara kelas `Low (<33°C)` menjadi minoritas ekstrem (hanya **1,87%** di Jayapura hingga **9,54%** di Makasar). Temuan ini mendasari perlunya penggunaan *One-Hot Encoding* fitur lokasi serta penerapan pembobotan kelas (*class weighting*) pada tahap *Data Preparation* dan *Modeling*.

#### Visualisasi 2: Distribusi *Apparent Temperature* (*Heat Index*) Berdasarkan Fase ENSO
![Distribusi Apparent Temperature Berdasarkan Fase ENSO](reports/figures/eda_2_apparent_temp_vs_enso.png)

**Insight:**  
- **Pergeseran Distribusi ke Arah Panas Ekstrem saat El Niño:** Terjadi kenaikan bertahap pada nilai rata-rata dan kuartil atas (*Q75*) *apparent temperature* dari fase **La Niña** ($\text{Mean} = 36,24^\circ\text{C}$, $\text{Q75} = 37,70^\circ\text{C}$), **Netral** ($\text{Mean} = 36,53^\circ\text{C}$, $\text{Q75} = 38,00^\circ\text{C}$), hingga mencapai puncaknya pada fase **El Niño** ($\text{Mean} = 37,09^\circ\text{C}$, $\text{Q75} = 38,60^\circ\text{C}$).
- **Lonjakan Risiko `Extreme` Hampir 3 Kali Lipat:** Proporsi hari dengan tingkat risiko **`Extreme (≥39°C)`** meningkat tajam dari **7,10%** pada periode La Niña dan **10,30%** pada periode Netral menjadi **19,67%** pada periode El Niño. Hal ini memvalidasi hipotesis bahwa integrasi indikator ENSO relevan untuk meningkatkan kewaspadaan dini bagi pekerja lapangan.

#### Visualisasi 3: Matriks Korelasi Fitur Cuaca Harian, Indeks ONI (*Lag*), dan Target ($t+1$)
![Matriks Korelasi Fitur Cuaca dan Indeks ONI](reports/figures/eda_3_heatmap_korelasi.png)

**Insight:**  
- **Autokorelasi Temporal Harian yang Kuat:** Fitur suhu terasa hari ini (`apparent_temp_max`, $r = +0,59$), satu hari lalu (`apparent_temp_lag1d`, $r = +0,52$), dan dua hari lalu (`apparent_temp_lag2d`, $r = +0,49$) memiliki korelasi positif terkuat terhadap `target_apparent_temp_besok`, menegaskan pentingnya memori sekuensial pada arsitektur LSTM maupun fitur *lag* pada model berbasis pohon.
- **Efek Tunda (*Time-Lag*) Indeks El Niño:** Korelasi indeks anomali ONI terhadap suhu terasa esok hari meningkat pada jeda waktu 2 hingga 3 bulan sebelumnya (`oni_anom_lag3m`: $r = +0,24$; `oni_anom_lag2m`: $r = +0,23$; `oni_anom_lag1m`: $r = +0,21$) dibandingkan indeks bulan berjalan (`oni_anomaly`: $r = +0,18$). Secara klimatologis, anomali suhu muka laut di Pasifik membutuhkan jeda waktu sekitar 2–3 bulan untuk memengaruhi sirkulasi monsun dan suhu permukaan di Indonesia, sekaligus menguntungkan pemodelan operasional karena fitur *lag* 1–3 bulan sudah tersedia tanpa jeda rilis data.
- **Korelasi Negatif Presipitasi & Angin:** Curah hujan (`precip_sum`, $r = -0,17$) dan kecepatan angin maksimum (`wind_speed_max`, $r = -0,13$) berkorelasi negatif terhadap suhu terasa esok hari karena efek pendinginan evaporatif dan tutupan awan hujan.

---

## 5. DATA PREPARATION  **[L]**

Pipeline data preparation dijalankan di [`notebooks/02_data_preparation.ipynb`](notebooks/02_data_preparation.ipynb). Seluruh preprocessing mengikuti urutan waktu; statistik transformasi hanya dipelajari dari data train.

### 5.1 Data Cleaning

- **Missing values:** Dataset awal berisi 14.980 baris; 28 baris memiliki setidaknya satu `NaN`. Nilai kosong berasal dari fitur lag pada tiga hari pertama dan target $t+1$ pada hari terakhir di setiap kota.
- **Strategi:** Menghapus baris yang mengandung `NaN` (`dropna`) tanpa imputasi, karena data tersebut tidak memiliki seluruh konteks historis atau target yang diperlukan. Hasilnya **14.952 baris bersih**, tepat **2.136 baris per kota**, dengan **0 `NaN`**.
- **Duplikat:** Pemeriksaan seluruh baris dan kunci `(kota, time)` menemukan **0 duplikat**.
- **Outlier:** Tidak dihapus. Deteksi 1,5 × IQR menemukan outlier pada `precip_sum` (666), `oni_anomaly` (497), `wind_speed_max` (470), `radiation_sum` (375), `temp_max` (366), dan `apparent_temp_max` (162); kejadian tersebut dipertahankan karena valid secara meteorologis.
- Kolom `time` dikonversi ke `datetime` dan baris diurutkan menurut `kota` lalu `time` sebelum pemisahan.

### 5.2 Feature Engineering

- Target `heat_risk_besok` dibentuk dari `target_apparent_temp_besok` dengan `pd.cut(..., right=False)` dan batas `[-∞, 33, 36, 39, ∞]`: **0 Low**, **1 Moderate**, **2 High**, **3 Extreme**. Pada data bersih, jumlah kelas berturut-turut adalah **796**, **4.618**, **7.813**, dan **1.725** sampel.
- Fitur baru: `sin_doy` dan `cos_doy` (periode 365,25 hari), `temp_range_or_heat_gap` (`apparent_temp_max - temp_max`), serta `apparent_temp_diff_1d` (`apparent_temp_max - apparent_temp_lag1d`).
- Untuk mencegah leakage, fitur input tidak memuat `target_temp_max_besok`, `target_apparent_temp_besok`, `oni_anomaly`, `oni_sst_total`, maupun `enso_phase` (yang diturunkan dari ONI bulan berjalan dengan jeda publikasi NOAA). `time` hanya menjadi indeks kronologis; `day_of_year` mentah digantikan oleh fitur siklikal. Fitur historis ONI (`oni_anom_lag1m`–`oni_anom_lag3m`) dipertahankan.
- Matriks sebelum encoding terdiri dari **26 kolom**, setelah `kota` di-one-hot menjadi **32 fitur**.

### 5.3 Data Transformation

- **Decision Tree dan XGBoost:** fitur `kota` di-one-hot encode menjadi tujuh kolom identik pada seluruh split. Sebanyak 25 fitur numerik kontinyu distandardisasi dengan `StandardScaler`; fitur biner one-hot tidak di-scale. `fit()` hanya dilakukan pada `X_train`, lalu scaler yang sama mentransformasi validation dan test.
- **LSTM:** sliding window tujuh hari dibentuk terpisah untuk masing-masing kota dan split. Label sequence adalah target `t+1` pada baris terakhir window; jendela tidak menyeberangi batas kota maupun split. Enam baris awal per kota pada setiap split tidak menjadi sequence.
- Bentuk data tabular: `X_train` **10.206 × 32**, `X_val` **2.555 × 32**, `X_test` **2.191 × 32**.
- Bentuk sequence: `X_train_seq` **(10.164, 7, 32)**, `X_val_seq` **(2.513, 7, 32)**, `X_test_seq` **(2.149, 7, 32)**; array label masing-masing berukuran **10.164**, **2.513**, dan **2.149**.

### 5.4 Data Splitting

- Split ditentukan sebelum encoding/scaling dan tidak menggunakan shuffle:

| Split | Rentang tanggal pada data bersih | Sampel | Persentase | Low | Moderate | High | Extreme |
|---|---|---:|---:|---:|---:|---:|---:|
| Train | 2021-01-04 – 2024-12-31 | 10.206 | 68,26% | 5,73% | 31,62% | 51,23% | 11,41% |
| Validation | 2025-01-01 – 2025-12-31 | 2.555 | 17,09% | 4,58% | 29,35% | 55,77% | 10,29% |
| Test | 2026-01-01 – 2026-11-09 | 2.191 | 14,65% | 4,29% | 29,26% | 52,90% | 13,56% |

- Test berakhir pada 9 November 2026 karena target hari berikutnya untuk 10 November tidak tersedia. Test disimpan untuk evaluasi akhir; tuning hanya menggunakan validation. Rentang train pada data bersih dimulai 4 Januari karena tiga hari pertama per kota diperlukan sebagai konteks lag.

### 5.5 Data Balancing

- Ketimpangan kelas ditangani menggunakan `compute_class_weight(class_weight="balanced")` dan `compute_sample_weight(class_weight="balanced")`, yang dihitung **hanya dari `y_train`**. Bobot kelas: **Low 4,3615**, **Moderate 0,7907**, **High 0,4880**, **Extreme 2,1901**.
- SMOTE tidak digunakan agar urutan waktu dan keterkaitan meteorologis tidak berubah akibat sampel sintetis; validation dan test tidak di-resample atau digunakan untuk menghitung bobot.

### 5.6 Ringkasan Data Preparation

| Tahap | Apa | Mengapa | Bagaimana |
|---|---|---|---|
| Cleaning | Menghapus NaN dan memeriksa duplikat; mempertahankan outlier valid. | Menyediakan observasi lengkap tanpa mengubah kejadian cuaca ekstrem. | `dropna()` menghasilkan 14.952 baris (2.136 per kota), 0 NaN, 0 duplikat. |
| Feature engineering/selection | Membuat target 4 kelas, fitur musim siklikal, heat gap, dan perubahan suhu; membuang kolom leakage. | Menyediakan prediktor temporal yang tersedia secara operasional tanpa target masa depan atau ONI/ENSO bulan berjalan. | Ambang tropis 33/36/39°C; fitur lag ONI dipertahankan; 32 fitur sesudah one-hot. |
| Splitting | Memisahkan train, validation, dan test secara kronologis. | Menghormati sifat non-i.i.d. dan menjaga test untuk evaluasi akhir. | 10.206 train (68,26%), 2.555 validation (17,09%), 2.191 test (14,65%). |
| Transformation | One-hot kota, standardisasi numerik, dan window sequence tujuh hari. | Menghasilkan input tabular dan sekuensial dengan skala konsisten serta tanpa leakage antarkota/split. | Scaler fit hanya pada train; LSTM: (10.164, 7, 32), (2.513, 7, 32), (2.149, 7, 32). |
| Balancing & artefak | Menghitung bobot kelas train dan menyimpan dataset siap latih. | Mengatasi imbalance tanpa mengacak urutan waktu serta mendukung pemakaian ulang hasil preprocessing. | CSV `X/y` tiap split, `lstm_sequences.npz`, `scaler.joblib`, `class_weights.json` di `data/processed/`. |

---

## 6. MODELING  **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** Decision Tree Classifier (DecisionTreeClassifier)  
**Teori Singkat:**  
Decision Tree adalah algoritma supervised learning berbasis pohon keputusan yang bekerja dengan membagi ruang fitur secara rekursif menjadi sub-himpunan yang lebih murni berdasarkan aturan pemisahan (axis-aligned splits). Di setiap percabangan (node), model mengukur tingkat ketidakmurnian (impurity) untuk menentukan fitur dan nilai ambang (threshold) terbaik yang dapat memisahkan kelas target.  
**Alasan Pemilihan:**  
Dipilih sebagai model baseline berbentuk white-box yang sederhana, transparan, dan tidak memerlukan asumsi linieritas antarfitur. Model ini menjadi standar acuan batas performa minimal (benchmark) untuk menguji efektivitas rekayasa fitur sebelum menggunakan model ensemble yang lebih kompleks.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Non-linear Tree-based Model (Single Decision Tree)
- **Hypothesis space:** Himpunan seluruh kemungkinan fungsi keputusan berbentuk pohon yang membagi ruang fitur 32-dimensi secara ortogonal (axis-aligned hyperplanes) berbasis nilai ambang variabel kontinu.
- **Inductive bias / asumsi:** Mengasumsikan bahwa pemisahan batas keputusan terbaik dapat dicapai secara greedy menggunakan penentu kriteria Gini Impurity pada satu variabel tunggal per pemisahan node, serta mengutamakan struktur pohon yang lebih sederhana (Occam's Razor).
- **Implikasi terhadap dataset Anda:** Sangat fleksibel dalam menangkap hubungan non-linier fitur cuaca harian dan lag suhu. Namun, tanpa pembatasan kedalaman (max_depth=None), model cenderung menghafal pola data latih secara mendalam sehingga sangat rentan mengalami overfitting.

#### 6.1.3 Implementasi (Ringkas)  **[M]**
```python
# Instansiasi & Pelatihan Model Baseline Decision Tree
baseline_model = DecisionTreeClassifier(
    criterion="gini", max_depth=None, random_state=42, class_weight=class_weights
)

try:
  baseline_model.fit(X_train, y_train)
  print("Status: Model Baseline Decision Tree Berhasil Dilatih!")

except Exception as e:
  print(f"Status: Pelatihan Model GAGAL!")
  print(f"Penyebab Error: {e}")
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:** Minimasi Gini Impurity ($G$) pada setiap pemisahan node:

$$G = 1 - \sum_{i=0}^{3} p_i^2$$

  di mana $p_i$ adalah proporsi sampel kelas $i \in \{0, 1, 2, 3\}$ pada node tersebut.

**Parameter yang digunakan (sesuai `03_model_design_baseline_ml.ipynb`):**
```
* `criterion`: `'gini'` (fungsi pengukur kualitas pemisahan node)
* `max_depth`: `None` (pohon dibiarkan tumbuh penuh tanpa batasan kedalaman)
* `class_weight`: `class_weights` (penyeimbangan bobot loss berdasarkan invers frekuensi kelas untuk menangani data tidak seimbang)
* `random_state`: `42` (menjaga konsistensi eksperimen)
```

#### 6.1.5 Hasil Awal  **[O → P]**

Hasil evaluasi pada **Validation Set 2025** (`X_val.csv`, `y_val.csv`) dari `03_model_design_baseline_ml.ipynb`:

| Metrik | Nilai |
|--------|-------|
| **Validation Accuracy** | **0.5033 (50.33%)** |
| **Validation Macro F1** | **0.3679** |
| Validation Weighted F1 | 0.5021 |
| Training Macro F1 | 1.0000 (100.00%) |
| Train-Val Gap | 0.6321 |
| Waktu Training | 0.1780 detik |

**Classification Report (Validation Set 2025):**
```
                    precision    recall  f1-score   support

     Class 0 (Low)       0.17      0.15      0.16       117
Class 1 (Moderate)       0.42      0.42      0.42       750
    Class 2 (High)       0.61      0.62      0.62      1425
 Class 3 (Extreme)       0.28      0.29      0.28       263

          accuracy                           0.50      2555
         macro avg       0.37      0.37      0.37      2555
      weighted avg       0.50      0.50      0.50      2555
```

**Analisis:** 
Model baseline Decision Tree (max_depth=None) mengalami overfitting parah dengan Train-Val Gap sebesar 0.6321. Nilai Training Macro F1 = 1.0000 menunjukkan bahwa pohon keputusan menghafal seluruh pola data latih secara sempurna, namun hanya mampu bergeneralisasi sebesar 36.79% pada validation set tahun 2025.

Selain itu, performa pada kelas bahaya tinggi tergolong buruk: Recall pada Class 3 (Extreme) hanya sebesar 0.29. Hal ini menandakan bahwa 71% kondisi cuaca ekstrem gagal terdeteksi oleh model baseline, yang sangat berisiko apabila diaplikasikan pada keselamatan kerja di lapangan. Angka Validation Macro F1 = 0.3679 ini menjadi acuan benchmark dasar yang harus dilampaui oleh pemodelan tingkat lanjut (advanced model).

---
#### 6.1.6 Hasil Tuning  **[O → P]**
- **Metode & Validasi:** `GridSearchCV` (320 kombinasi, 1.600 total fit) dengan `PanelTimeSeriesSplit(n_splits=5, n_cities=7)` (sinkron lintas 7 kota), metrik `f1_macro`, serta penimbangan kelas menggunakan `class_weight=class_weights ({0: 4.36, 1: 0.79, 2: 0.49, 3: 2.19})`.
- **Search Space:** `max_depth`: `[3, 4, 5, 6, 8]`; `min_samples_leaf`: `[5, 10, 20, 50]`; `min_samples_split`: `[10, 20, 40, 60]`; `ccp_alpha`: `[0.0, 0.001, 0.005, 0.01]`.
- **Best Parameters:** `{'ccp_alpha': 0.0, 'max_depth': 6, 'min_samples_leaf': 50, 'min_samples_split': 10}` (`Best CV Macro F1: 0.3958`).

![Perbandingan Baseline Decision Tree Sebelum vs Sesudah Tuning](reports/figures/04_dt_tuning_comparison.png)

| Metrik (Validation Set 2025) | Sebelum Tuning (03a) | Sesudah Tuning (04a) | Perubahan |
|------------------------------|----------------------|----------------------|-----------|
| Train Macro F1 | 1.0000 | 0.4487 | −0.5513 |
| **Val Macro F1** | 0.3679 | **0.3753** | **+0.0074** |
| **Train-Val Gap** | 0.6321 | **0.0734** | **−0.5587** |
| Val Accuracy | 0.5033 | 0.4517 | −5.16% |
| Recall High (2) | 0.6200 | 0.5200 | −0.1000 |
| **Recall Extreme (3)** | 0.2900 | **0.6654** | **+37.54%** |

**Analisis:**

**Analisis:**

Tuning hyperparameter pada model Decision Tree untuk Termal-Guard berhasil memangkas *train-val gap* secara signifikan dari **0.6321** menjadi **0.0734** (mencegah *overfitting* parah) serta melonjakkan Recall kelas risiko ekstrem (Class 3) dari **29.00%** menjadi **66.54%**. Meskipun akurasi keseluruhan turun dari **50.33%** ke **45.17%** akibat penyeimbangan bobot kelas, nilai Macro F1 meningkat dari **0.3679** menjadi **0.3753** dan menghasilkan model baseline yang jauh lebih sensitif serta stabil dalam mendeteksi bahaya panas ekstrem.

---

### 6.2 Model 2 — Advanced ML: XGBoost Classifier

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** XGBoost Classifier — eXtreme Gradient Boosting (Chen & Guestrin, 2016)

**Teori Singkat:**  
XGBoost adalah implementasi *Gradient Boosted Decision Trees* (GBDT) yang sangat dioptimalkan.  
Model dibangun secara **sekuensial aditif**: setiap pohon baru ($T_m$) dilatih untuk memperbaiki  
*residual error* pohon-pohon sebelumnya, dengan mengoptimalkan fungsi objektif menggunakan  
**aproksimasi Taylor orde kedua** (memanfaatkan gradien dan Hessian).

Fungsi prediksi ensemble: $\hat{y}_i = \sum_{m=1}^{M} \eta \cdot T_m(\mathbf{x}_i)$

Fungsi objektif per iterasi (dengan regularisasi L1/L2):  
$\mathcal{L}^{(m)} = \sum_{i} l(y_i, \hat{y}_i^{(m-1)} + T_m(\mathbf{x}_i)) + \Omega(T_m)$  
$\Omega(T) = \gamma J + \frac{1}{2}\lambda \sum_{j=1}^{J} w_j^2 + \alpha \sum_{j=1}^{J} |w_j|$

di mana $\gamma$ = penalti jumlah leaf, $\lambda$ = L2 regularisasi bobot leaf, $\alpha$ = L1.

**Alasan Pemilihan:**
1. **Hubungan non-linear kompleks antar variabel atmosferik & lag ONI** — interaksi antara `apparent_temp_max`, `oni_anom_lag1m`–`lag3m`, `precip_sum`, dan `wind_speed_max` bersifat non-linear dan tidak dapat ditangkap model sederhana.
2. **Tahan terhadap outlier hujan/suhu ekstrem** — GBDT berbasis tree tidak sensitif terhadap skala atau outlier, cocok untuk data cuaca yang memiliki distribusi non-normal.
3. **Mendukung `sample_weight`** — XGBClassifier multikelas mendukung bobot per sampel untuk menangani *imbalanced data* (kelas Low:Extreme = 9.8:1 dalam dataset ini).
4. **Regularisasi built-in** — L1/L2 pada bobot leaf dan pruning berbasis gain (`gamma`) mencegah overfitting yang parah terjadi pada Decision Tree.

**Keunggulan:**
- Performa tinggi pada data tabular (sering juara di kompetisi Kaggle)
- Regularisasi L1/L2 built-in mencegah overfitting
- Mendukung `sample_weight` dan `eval_metric` untuk multikelas
- Feature importance tersedia (weight/gain/cover) untuk interpretasi
- Efisien secara komputasi (parallel tree construction, cache-aware)

**Kelemahan:**
- Tidak secara eksplisit memodelkan ketergantungan temporal (time-series bukan *native use case*)
- Hyperparameter yang banyak membutuhkan tuning yang lebih kompleks
- Training lebih lama dibanding Decision Tree tunggal (~7.2s vs ~0.18s)
- Kurang interpretable dibanding pohon tunggal (black-box ensemble)

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Ensemble aditif dari $M$ pohon keputusan (*Gradient Boosted Decision Trees*), model non-parametrik sekuensial.
- **Hypothesis space:** Himpunan semua kombinasi linear dari $M$ fungsi *piecewise-constant axis-aligned* (pohon keputusan) pada ruang fitur ℝ³². Kapasitas jauh lebih besar dari pohon tunggal — dapat merepresentasikan batas keputusan yang sangat kompleks dan interaksi fitur otomatis melalui komposisi sequential.
- **Inductive bias / asumsi:**
  - *Boosting sekuensial*: setiap pohon memperbaiki error pohon sebelumnya — cocok untuk data di mana error bersifat terstruktur (misalnya, hari-hari El Niño yang salah diprediksi oleh pohon awal).
  - *Regularisasi kompleksitas daun*: penalti $\gamma$ dan $\lambda$ mendorong model memilih pohon yang lebih sederhana (lebih sedikit leaf) secara eksplisit — mengurangi overfitting.
  - *Subsampling stokastik*: `subsample=0.8` dan `colsample_bytree=0.8` memperkenalkan randomisasi seperti Random Forest — mengurangi korelasi antar pohon dan meningkatkan generalisasi.
  - *Threshold berbasis fitur*: warisan dari decision tree — masih mengandalkan pemisahan axis-aligned, cocok untuk data dengan ambang batas cuaca yang mendefinisikan level risiko.
- **Perbandingan dengan Decision Tree baseline:**
  - Decision Tree membangun 1 pohon besar yang hafal training data (overfitting).
  - XGBoost membangun 200 pohon kecil (`max_depth=6`) yang masing-masing mempelajari *residual* — ensemble lebih robust dan generalisasi lebih baik.
  - XGBoost dapat menangkap **interaksi fitur yang lebih halus** (mis. `apparent_temp_max × oni_anom_lag2m`) melalui komposisi sequential trees.
  - Regularisasi eksplisit di XGBoost mengontrol bias-variance trade-off yang tidak ada di Decision Tree dengan `max_depth=None`.

#### 6.2.3 Implementasi (Ringkas)  **[M]**

Implementasi lengkap tersedia di `notebooks/03_model_design_advanced_ml.ipynb`.

```python
import numpy as np
from xgboost import XGBClassifier

# Bangun sample_weight dari class_weights.json
# {0: 4.3615, 1: 0.7907, 2: 0.4880, 3: 2.1901}
sample_weight_train = np.array([class_weights[label] for label in y_train])

# Inisialisasi XGBoost Classifier
xgb_model = XGBClassifier(
    objective="multi:softprob",   # Multikelas, output probabilitas
    num_class=4,                   # 4 kelas: Low, Moderate, High, Extreme
    eval_metric="mlogloss",        # Multi-class log loss
    n_estimators=200,              # 200 boosting rounds
    max_depth=6,                   # Kedalaman maksimal per pohon
    learning_rate=0.1,             # Step size shrinkage (eta)
    subsample=0.8,                 # Subsampling baris per iterasi
    colsample_bytree=0.8,          # Subsampling fitur per pohon
    random_state=42,               # Reproducibility
    n_jobs=-1,                     # Gunakan semua CPU cores
)

# Training dengan sample_weight (imbalanced data handling)
xgb_model.fit(X_train, y_train, sample_weight=sample_weight_train)
y_pred_val = xgb_model.predict(X_val)
```

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter awal (LKM 12 — `03_model_design_advanced_ml.ipynb`):**
```
- objective: "multi:softprob", num_class: 4, eval_metric: "mlogloss"
- n_estimators: 200, max_depth: 6, learning_rate: 0.1
- subsample: 0.8, colsample_bytree: 0.8, random_state: 42
```

**Hyperparameter Tuning (LKM 13 — `notebooks/04_tuning_advanced_ml.ipynb`):**
- **Metode & Skema Validasi:** `RandomizedSearchCV` (`n_iter=15`, `scoring="f1_macro"`, `random_state=42`) dengan `PanelTimeSeriesSplit(n_splits=4, n_cities=7)` dan *Smoothed Class Weights* ($w^{\alpha}$, $\alpha=0.6$), dilanjutkan pelatihan model terbaik dengan `early_stopping_rounds=25` pada `eval_set=[(X_train, y_train), (X_val, y_val)]`.
- **Search Space:**
  - `max_depth`: `[3, 4]`
  - `min_child_weight`: `[15, 20, 30]`
  - `learning_rate`: `[0.03, 0.05]`
  - `subsample`: `[0.6, 0.7]`
  - `colsample_bytree`: `[0.6, 0.7]`
  - `reg_alpha`: `[1.0, 2.0, 5.0]`
  - `reg_lambda`: `[3.0, 5.0, 10.0]`
  - `gamma`: `[0.2, 0.5, 1.0]`
- **Best Parameters:** `{'subsample': 0.6, 'reg_lambda': 5.0, 'reg_alpha': 5.0, 'min_child_weight': 15, 'max_depth': 3, 'learning_rate': 0.05, 'gamma': 0.5, 'colsample_bytree': 0.7}` (`Best CV Macro F1: 0.4931`; `Best Iteration: 258`, `Best Val mlogloss: 0.9395`).
![Hasil Tuning Advanced XGBoost](reports/figures/04_xgb_tuning_results.png)

| Metrik (Validation Set 2025) | Sebelum Tuning (03b) | Sesudah Tuning (04b) | Perubahan |
|------------------------------|----------------------|----------------------|-----------|
| Train Macro F1 | 0.9093 | 0.5952 | −0.3141 |
| **Val Macro F1** | 0.4479 | **0.4771** | **+0.0292** |
| **Train-Val Gap** | 0.4614 | **0.1181** | **−0.3433** |
| **Val Accuracy** | 0.5476 | **0.5750** | **+0.0274** |
| **Recall High (2)** | 0.6070 | **0.6660** | **+0.0590** |
| Recall Extreme (3) | 0.5361 | 0.5361 | 0.0000 |
| **Avg Recall High+Extreme** | 0.5716 | **0.6010** | **+0.0294** |

#### 6.2.5 Kontrol Overfitting  **[O]**

Untuk menekan *train-val gap* dari **0.4614** menjadi **0.1181**, diterapkan lima mekanisme kontrol *overfitting* terpadu:

| Mekanisme | Parameter | Nilai Terbaik | Dampak Teknis |
|-----------|-----------|---------------|---------------|
| **Smoothed Class Weights** | $w_{\text{smooth}} = w^{\alpha}$ | $\alpha = 0.6$ | Meredam bobot ekstrem kelas minoritas `Low` (`4.3615` → `2.4198`) agar pohon tidak membuat *split* sempit berbasis *noise* |
| **Pembatasan Struktur Pohon** | `max_depth`, `min_child_weight` | `3`, `15` | Membatasi kedalaman interaksi fitur dan mensyaratkan minimal jumlah bobot gradien (Hessian) pada setiap *leaf* |
| **Regularisasi L1/L2 & Pruning** | `reg_alpha`, `reg_lambda`, `gamma` | `5.0`, `5.0`, `0.5` | Memberi penalti pada besarnya bobot *leaf* (L1/L2) dan menuntut *gain* minimum sebelum pemisahan node |
| **Subsampling Stokastik** | `subsample`, `colsample_bytree` | `0.6`, `0.7` | Mengacak 60% sampel baris dan 70% fitur per iterasi untuk mengurangi korelasi antar-pohon |
| **Early Stopping** | `early_stopping_rounds` | `25` (stop iter 258) | Menghentikan *boosting* otomatis saat `val mlogloss` berhenti membaik (mencapai `0.9395`), mencegah memorisasi data latih |

#### 6.2.6 Hasil Awal  **[O → P]**

Hasil evaluasi pada **Validation Set 2025** dari `notebooks/03_model_design_advanced_ml.ipynb`:

| Metrik | Decision Tree (Baseline) | XGBoost (Advanced) | Delta |
|--------|--------------------------|---------------------|-------|
| **Val Accuracy** | 0.5033 (50.33%) | **0.5476 (54.76%)** | +4.43% |
| **Val Macro F1** | 0.3679 | **0.4479** | **+0.0800** |
| Val Weighted F1 | 0.5021 | 0.5527 | +0.0506 |
| **Recall High (2)** | 0.6200 | **0.6070** | −0.0130 |
| **Recall Extreme (3)** | 0.2900 | **0.5361** | **+0.2461** |
| Train Macro F1 | 1.0000 | 0.9093 | — |
| Train-Val Gap | 0.6321 (Overfitting Parah) | 0.4614 (Overfitting Parah) | — |
| **Waktu Training** | 0.1780 s | 7.1915 s | +7.0s |

**Classification Report XGBoost (Validation Set 2025):**
```
                    precision    recall  f1-score   support

     Class 0 (Low)       0.26      0.23      0.24       117
Class 1 (Moderate)       0.48      0.49      0.48       750
    Class 2 (High)       0.67      0.61      0.64      1425
 Class 3 (Extreme)       0.36      0.54      0.43       263

          accuracy                           0.55      2555
         macro avg       0.44      0.47      0.45      2555
      weighted avg       0.56      0.55      0.55      2555
```
![Confusion Matrix XGBoost Awal](reports/figures/cm_val_xgboost_initial.png)

![Feature Importance XGBoost Awal](reports/figures/fi_xgboost_initial.png)

**Analisis Perbandingan:**
- **Macro F1 meningkat signifikan** (+0.08): XGBoost (0.4479) lebih seimbang dibanding Decision Tree (0.3679) dalam memprediksi semua kelas.
- **Recall Extreme naik drastis** (+24.61pp): dari 0.29 → 0.54. Perbaikan kritis untuk keselamatan pekerja — lebih banyak kondisi ekstrem terdeteksi.
- **Overfitting awal berkurang namun masih tinggi**: *train-val gap* turun dari `0.6321` (Decision Tree) menjadi `0.4614` (XGBoost awal). Regularisasi bawaan XGBoost mulai bekerja, dan celah generalisasi ini selanjutnya berhasil ditekan hingga `0.1181` melalui tahap *hyperparameter tuning* serta kontrol *overfitting* pada **Sub-bab 6.2.4–6.2.5**.
- **Trade-off waktu training**: XGBoost 40× lebih lambat (7.19s vs 0.18s) namun hasilnya lebih baik secara signifikan.

**Top 5 Fitur Paling Penting (berdasarkan feature importance):**
1. `apparent_temp_max` (0.1485) — suhu terasa maksimum, fitur paling dominan
2. `apparent_temp_lag1d` (0.0522) — lag suhu terasa 1 hari
3. `kota_Jayapura` (0.0499) — lokasi geografis
4. `temp_max` (0.0438) — suhu udara maksimum
5. `kota_Makasar` (0.0424) — lokasi geografis

Fitur El Niño: `oni_anom_lag2m` (0.0316, rank 7) dan `oni_anom_lag3m` (0.0290, rank 10) masuk Top 15, membuktikan relevansi kondisi ENSO dalam prediksi risiko stres panas..

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** Long Short-Term Memory (LSTM) — Sequential Neural Network (`TermalGuard_LSTM`)

** (Centang) Jenis Deep Learning: **
- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [x] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
Data Termal-Guard merupakan deret waktu (*time series*) meteorologi harian dari 7 kota dengan ketergantungan temporal antar-hari (akumulasi panas harian, tren suhu terasa 7 hari terakhir, serta persistensi anomali El Niño). Berbeda dengan model tabular (Decision Tree/XGBoost) yang memproses setiap hari sebagai baris independen dengan fitur lag manual, **LSTM** secara eksplisit memodelkan urutan waktu (*sequence* 7 hari) dan mampu mempertahankan memori jangka pendek maupun jangka panjang melalui mekanisme *forget/input/output gates*.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

**Inductive bias arsitektur:** *Sequential & temporal dependency* — LSTM mengasumsikan urutan langkah waktu ($t-6, \dots, t$) bermakna kausal dan memiliki *shared recurrent weights* di sepanjang dimensi waktu (invarian terhadap pergeseran waktu dalam jendela 7 hari).  
**Hypothesis space:** Himpunan fungsi non-linear rekursif berparameter **27,044 parameter latih** yang memetakan tensor deret waktu $(7, 32)$ ke distribusi probabilitas 4 kelas risiko stres panas melalui representasi *hidden state* 64-dimensi dan proyeksi MLP 2-layer.

**Deskripsi Layer (`model.summary()` dari `notebooks/04_deep_learning_design.ipynb`):**
```
Model: "TermalGuard_LSTM"
1. Input Layer : shape (None, 7, 32)
2. LSTM        : 64 units, return_sequences=False        -> Output (None, 64)  | Params: 24,832
3. Dropout     : rate=0.3                                -> Output (None, 64)  | Params: 0
4. Dense       : 32 units, activation='relu'             -> Output (None, 32)  | Params: 2,080
5. Dropout     : rate=0.2                                -> Output (None, 32)  | Params: 0
6. Dense       : 4 units, activation='softmax'           -> Output (None, 4)   | Params: 132

Total parameters    : 27,044 (105.64 KB)
Trainable parameters: 27,044 (105.64 KB)
Non-trainable params: 0 (0.00 B)
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

**Input shape:** `(n_samples, 7, 32)` — 7 langkah waktu (*lookback* = 7 hari berurutan) × 32 fitur meteorologi, siklikal, lag ONI, dan *one-hot encoding* kota.  
**Preprocessing khusus untuk DL (`notebooks/04_deep_learning_design.ipynb`):**
- **Sliding Window per Kota:** Sekuens 7 hari dibangun secara terpisah untuk masing-masing 7 kota dan masing-masing split (`Train` → `10,164` sekuens; `Validation` → `2,513` sekuens) sehingga tidak mencampur urutan antar-kota maupun melintasi batas split waktu.
- **Normalisasi Bebas Leakage:** 25 fitur numerik dinormalisasi menggunakan `StandardScaler` yang di-*fit* **hanya pada data latih** (`X_train`) lalu diterapkan (*transform*) pada `X_val` (7 kolom biner `kota_*` dipertahankan).
- **Penanganan Imbalance:** Menggunakan *smoothed class weights* ($\alpha = 0.5$: `{0: 2.0884, 1: 0.8892, 2: 0.6985, 3: 1.4799}`) untuk menjaga stabilitas gradien selama *backpropagation through time*.

#### 6.3.4 Optimization: Konfigurasi Training & Tabel Eksperimen  **[O]**

**Training Configuration (Model Final Terpilih — Exp-2 `Exp2_LSTM_Regularized_BN_L2`):**
```
- Optimizer       : Adam (initial learning_rate=5e-4, adaptif via ReduceLROnPlateau)
- LR Scheduler    : ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-5)
- Loss function   : sparse_categorical_crossentropy
- Metrics         : accuracy (serta pemantauan Val Macro F1 per epoch via MacroF1Callback)
- Batch size      : 64
- Epochs          : 40 maksimal (berhenti pada epoch ke-38; Best Epoch ke-28 via EarlyStopping)
- Validation data : (X_val_seq, y_val_seq) terpisah (2,513 sekuens tahun 2025)
- Callbacks       : EarlyStopping(monitor='val_loss', patience=10, min_delta=1e-4, restore_best_weights=True), ReduceLROnPlateau
- Regularisasi    : L2 weight decay (1e-4) pada LSTM(48) & Dense(24), BatchNormalization, Dropout(0.35 & 0.25)
- Class Balancing : Smoothed Class Weights (alpha=0.5 -> {0: 2.0884, 1: 0.8892, 2: 0.6985, 3: 1.4799})
```

**Tabel Perbandingan Eksperimen Optimasi (`notebooks/05_deep_learning_optimization.ipynb`):**

| Eksperimen | Arsitektur & Konfigurasi Utama | Best Epoch | Val Loss | Val Acc | Val Macro F1 | Train Macro F1 | Gap | Recall High (2) | Recall Extreme (3) | Avg Recall H+E | Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exp-1** | `LSTM(64)->Dense(32)`, LR `1e-3`, ReduceLR | 10 / 20 | **0.8893** | **0.6049** | 0.4745 | 0.5615 | 0.0870 | **0.7657** | 0.4636 | 0.6147 | 116.1s |
| **Exp-2 (Terpilih)** | `LSTM(48, L2)->BN->Drop(0.35)->Dense(24, L2)->Drop(0.25)`, LR `5e-4` | 28 / 38 | 0.9131 | 0.5989 | **0.4760** | 0.5614 | **0.0854** | 0.7400 | 0.5096 | **0.6248** | 182.6s |
| **Exp-3** | Stacked `LSTM(64)->LSTM(32)->Dense(24)`, LR `5e-4`, $\alpha=0.55$ | 17 / 27 | 0.9167 | 0.5830 | 0.4744 | 0.5631 | 0.0887 | 0.6971 | **0.5479** | 0.6225 | 202.5s |

![Perbandingan Eksperimen Optimasi LSTM](reports/figures/05_dl_experiments_comparison.png)

**Alasan Pemilihan Konfigurasi Final (`Exp-2`):**  
`Exp-2` memperoleh skor komposit tertinggi (`0.6193`) karena mencapai **`Val Macro F1` tertinggi (`0.4760`)**, **`Train-Val Gap` terendah (`0.0854`)**, serta **`Avg Recall High + Extreme` tertinggi (`0.6248`)**. Dibandingkan `Exp-1` (yang cenderung condong ke kelas mayoritas `High` namun lemah pada kelas `Extreme` sebesar `0.4636`), kombinasi kapasitas lebih ringkas (`48` unit), `BatchNormalization`, regularisasi `L2(1e-4)`, dan *learning rate* awal `5e-4` pada `Exp-2` mengangkat `Recall Extreme` menjadi `0.5096` tanpa mengorbankan stabilitas generalisasi.

#### 6.3.5 Implementasi & Hasil Evaluasi Model Final (Validation Set 2025)  **[M + O]**

**Framework:** TensorFlow / Keras (`2.21.0`) — Titik awal (*Sanity Check* di `notebooks/04_deep_learning_design.ipynb`):
![Kurva Sanity Check Training Awal LSTM](reports/figures/04_dl_sanity_check_curves.png)

**Implementasi Model Final Terpilih (`notebooks/05_deep_learning_optimization.ipynb`):**
```python
reg = regularizers.l2(1e-4)
final_model = keras.Sequential([
    layers.Input(shape=(7, 32)),
    layers.LSTM(48, return_sequences=False, kernel_regularizer=reg),
    layers.BatchNormalization(),
    layers.Dropout(0.35),
    layers.Dense(24, activation="relu", kernel_regularizer=reg),
    layers.Dropout(0.25),
    layers.Dense(4, activation="softmax"),
], name="Exp2_LSTM_Regularized_BN_L2")

final_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=5e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

**Perbandingan LSTM Awal (`04`) vs. LSTM Teroptimasi (`05`) pada Validation Set 2025 (`2,513` sekuens):**

| Metrik | LSTM Awal (`04c`) | LSTM Final Teroptimasi (`05`) | Perubahan |
|---|---|---|---|
| **Val Accuracy** | 0.5885 (58.85%) | **0.5989 (59.89%)** | **+1.04pp** |
| **Val Macro F1** | 0.4733 | **0.4760** | **+0.0027** |
| **Train Macro F1** | 0.5774 | 0.5614 | −0.0160 |
| **Train-Val Gap** | 0.1041 | **0.0854** | **−0.0187 (Lebih Stabil)** |
| **Recall High (2)** | 0.7236 | **0.7400** | **+0.0164** |
| **Recall Extreme (3)** | **0.5211** | 0.5096 | −0.0115 |
| **Avg Recall High + Extreme** | 0.6224 | **0.6248** | **+0.0024** |

**Classification Report Model Final (`Exp2_LSTM_Regularized_BN_L2`, Validation Set 2025):**
```
                    precision    recall  f1-score   support

     Class 0 (Low)       0.28      0.24      0.26       115
Class 1 (Moderate)       0.55      0.42      0.48       737
    Class 2 (High)       0.67      0.74      0.70      1400
 Class 3 (Extreme)       0.42      0.51      0.46       261

          accuracy                           0.60      2513
         macro avg       0.48      0.48      0.48      2513
      weighted avg       0.59      0.60      0.59      2513
```
- **Artefak Model Final:** `models/lstm_final_optimized.keras`.

#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**

**Training Time:**  
- Model Final (`Exp-2`): **182.55 detik** (~3.04 menit) untuk **38 epoch** (*Best Epoch* pada epoch ke-28).  
- Total seluruh 3 eksperimen optimasi: **501.19 detik** (~8.35 menit).

**Computational Resource:**  
- **Platform:** Local Workstation — Windows 10 (AMD64)  
- **Processor & Accelerator:** 4 CPU Cores (CPU-only, tanpa GPU/CUDA)  
- **Memory & Framework:** RAM 14.96 GB, TensorFlow 2.21.0

**Training History Visualization:**

![Kurva Training & Validation Loss serta Metrik Model Final LSTM](reports/figures/05_dl_final_training_curves.png)

**Analisis & Diagnosis Training:**
1. **Apakah model mengalami overfitting?**  
   *Overfitting* berhasil dikendalikan pada tingkat rendah/stabil. Dengan tambahan `BatchNormalization`, regularisasi `L2(1e-4)`, dan `Dropout(0.35 / 0.25)`, **Train-Val Gap Macro F1** turun dari `0.1041` (baseline `04c`) menjadi **`0.0854`** (`Train Macro F1 = 0.5614` vs `Val Macro F1 = 0.4760`), lebih rendah dibanding seluruh model *tree-based* (`XGBoost Tuned: 0.1181`).
2. **Apakah model sudah converge?**  
   Ya. Kurva `val_loss` menurun bertahap hingga mencapai titik minimum stabil **`0.9131`** pada **epoch ke-28**, lalu melandai tanpa perbaikan berarti selama 10 epoch berikutnya hingga dihentikan otomatis oleh `EarlyStopping` pada epoch ke-38 (dengan *restored weights* dari epoch ke-28).
3. **Apakah perlu lebih banyak epoch?**  
   Tidak. Kapasitas maksimal diset `40` epoch, namun `EarlyStopping(patience=10, min_delta=1e-4)` sudah memicu penghentian pada **epoch ke-38** karena `val_loss` telah jenuh setelah epoch ke-28. Menambah jumlah epoch hanya akan memperpanjang waktu komputasi dan berisiko memicu *overfitting* pada data latih.
4. **Apakah learning rate sesuai?**  
   Ya, sangat sesuai. Pemilihan *initial learning rate* `5e-4` pada `Adam` (lebih halus dibanding `1e-3` pada `Exp-1` yang sudah jenuh di epoch ke-10) dipadukan dengan `ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-5)` menghasilkan penurunan *loss* yang mulus tanpa osilasi tajam serta memungkinkan konvergensi bertahap hingga epoch ke-28.

#### 6.3.7 Model Summary
```
Model: "Exp2_LSTM_Regularized_BN_L2"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ lstm (LSTM)                     │ (None, 48)             │        15,552 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization             │ (None, 48)             │           192 │
│ (BatchNormalization)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout (Dropout)               │ (None, 48)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense (Dense)                   │ (None, 24)             │         1,176 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_1 (Dropout)             │ (None, 24)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_1 (Dense)                 │ (None, 4)              │           100 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 50,870 (198.71 KB)
 Trainable params: 16,924 (66.11 KB)
 Non-trainable params: 96 (384.00 B)
 Optimizer params: 33,850 (132.23 KB)
```

---

## 7. EVALUATION **[P]**

### 7.1 Metrik Evaluasi

Untuk mengevaluasi performa ketiga model pada tugas *Time Series Multiclass Classification* (prediksi 4 level risiko stres panas $t+1$: *Low, Moderate, High, Extreme*), digunakan metrik berikut:

- **Macro F1-Score:** Rata-rata harmonik antara *Precision* dan *Recall* yang dihitung sama rata di seluruh 4 kelas tanpa memandang ukuran populasi kelas:
  $$\text{Macro F1} = \frac{1}{4} \sum_{c=0}^{3} \frac{2 \times \text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$
- **Recall per Kelas (khususnya `High` & `Extreme`) serta `Avg Recall High+Extreme`:** Proporsi kejadian bahaya aktual yang berhasil terdeteksi oleh model ($\text{Recall}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}$).
- **Macro Precision & Macro Recall:** Rata-rata presisi dan sensitivitas di seluruh kelas untuk melihat keseimbangan antara *false alarm* dan *missed detection*.
- **Accuracy & Weighted F1-Score:** Proporsi prediksi keseluruhan yang tepat serta rata-rata F1 terbobot jumlah sampel (*support*) sebagai metrik pelengkap.
- **Confusion Matrix:** Matriks tabulasi silang antara kelas aktual dan kelas prediksi untuk menganalisis pola kesalahan antar-level risiko yang berdekatan.

**Justifikasi Pemilihan Metrik:**  
Pemilihan **Macro F1-Score** dan **Recall kelas `High`/`Extreme`** selaras langsung dengan *Objective* pada Bab 3.2 serta pertimbangan etika K3 pada Bab 2.2. Pertama, distribusi kelas target bersifat tidak seimbang (*imbalanced*), di mana kelas mayoritas `High` mendominasi `53,14%` (`1.142` dari `2.149` sampel *test*) sedangkan kelas minoritas `Low` hanya `4,14%` (`89` sampel) dan `Extreme` `13,77%` (`296` sampel). Jika hanya mengandalkan *Accuracy*, model yang selalu menebak kelas mayoritas akan tetap terlihat memiliki akurasi tinggi meskipun gagal total mengenali kondisi ekstrem. Kedua, dari aspek keselamatan pekerja lapangan, risiko *False Negative* (hari `Extreme`/`High` diprediksi ringan) jauh lebih berbahaya daripada *False Positive*, sehingga **Recall kelas `Extreme` dan `High`** dijadikan tolok ukur utama keberhasilan peringatan dini.

---

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Seluruh evaluasi dilakukan pada **Test Set 2026** (`2.149` sampel terlaras untuk periode 7 Januari – 9 November 2026 lintas 7 kota) yang tidak pernah digunakan selama proses pelatihan maupun *hyperparameter tuning*.

#### 7.2.1 Model 1 — Tuned Decision Tree (Baseline)

**Metrik (Test Set 2026):**
- **Test Accuracy:** `0.5510` (`55.10%`)
- **Test Macro Precision:** `0.4881`
- **Test Macro Recall:** `0.6068`
- **Test Macro F1-Score:** `0.4983`
- **Test Weighted F1-Score:** `0.5689`
- **Recall Class 2 (`High`):** `0.5298` (`52.98%`)
- **Recall Class 3 (`Extreme`):** `0.7601` (`76.01%`)
- **Avg Recall High + Extreme:** `0.6450` (`64.50%`)
- **Inference Time:** `0.0014 detik`

**Classification Report:**
~~~text
              precision    recall  f1-score   support

      0: Low     0.1810    0.6629    0.2843        89
 1: Moderate     0.5728    0.4743    0.5189       622
     2: High     0.7396    0.5298    0.6173      1142
  3: Extreme     0.4592    0.7601    0.5725       296

    accuracy                         0.5510      2149
   macro avg     0.4881    0.6068    0.4983      2149
weighted avg     0.6296    0.5510    0.5689      2149
~~~

**Confusion Matrix:**  
![Confusion Matrix Tuned Decision Tree](reports/figures/cm_test_decision_tree.png)

---

#### 7.2.2 Model 2 — Tuned XGBoost (Advanced ML)

**Metrik (Test Set 2026):**
- **Test Accuracy:** `0.6710` (`67.10%`)
- **Test Macro Precision:** `0.5977`
- **Test Macro Recall:** `0.6286`
- **Test Macro F1-Score:** `0.6067`
- **Test Weighted F1-Score:** `0.6727`
- **Recall Class 2 (`High`):** `0.6996` (`69.96%`)
- **Recall Class 3 (`Extreme`):** `0.7736` (`77.36%`)
- **Avg Recall High + Extreme:** `0.7366` (`73.66%`)
- **Inference Time:** `0.0084 detik`

**Classification Report:**
~~~text
              precision    recall  f1-score   support

      0: Low     0.4432    0.4382    0.4407        89
 1: Moderate     0.6720    0.6029    0.6356       622
     2: High     0.7467    0.6996    0.7224      1142
  3: Extreme     0.5289    0.7736    0.6283       296

    accuracy                         0.6710      2149
   macro avg     0.5977    0.6286    0.6067      2149
weighted avg     0.6825    0.6710    0.6727      2149
~~~

**Confusion Matrix & Feature Importance:**  
![Confusion Matrix Tuned XGBoost](reports/figures/cm_test_xgboost.png)  
![Feature Importance Tuned XGBoost](reports/figures/fi_test_xgboost.png)

---

#### 7.2.3 Model 3 — Optimized LSTM (Deep Learning)

**Metrik (Test Set 2026):**
- **Test Accuracy:** `0.6715` (`67.15%`)
- **Test Macro Precision:** `0.5786`
- **Test Macro Recall:** `0.6105`
- **Test Macro F1-Score:** `0.5869`
- **Test Weighted F1-Score:** `0.6739`
- **Recall Class 2 (`High`):** `0.7198` (`71.98%`)
- **Recall Class 3 (`Extreme`):** `0.7568` (`75.68%`)
- **Avg Recall High + Extreme:** `0.7383` (`73.83%`)
- **Inference Time:** `0.2915 detik`

**Classification Report:**
~~~text
              precision    recall  f1-score   support

      0: Low     0.3505    0.3820    0.3656        89
 1: Moderate     0.7049    0.5836    0.6385       622
     2: High     0.7486    0.7198    0.7339      1142
  3: Extreme     0.5103    0.7568    0.6095       296

    accuracy                         0.6715      2149
   macro avg     0.5786    0.6105    0.5869      2149
weighted avg     0.6866    0.6715    0.6739      2149
~~~

**Confusion Matrix:**  
![Confusion Matrix Optimized LSTM](reports/figures/cm_test_lstm.png)

**Training History:**  
*(Telah ditampilkan dan didiagnosis pada Bagian 6.3.6 — `reports/figures/05_dl_final_training_curves.png`)*

**Contoh Prediksi Test Set (Benar & Salah pada Sampel Uji 2026):**

| Sampel | Kondisi Cuaca & ONI Aktual | Aktual ($t+1$) | Prediksi LSTM | Probabilitas Kelas `[Low, Mod, High, Ext]` | Status & Keterangan |
|---|---|---|---|---|---|
| **#1** | Jakarta (`apparent_temp_max=40.2°C`, `oni_lag2m=+2.16`) | `3: Extreme` | `3: Extreme` | `[0.00, 0.01, 0.24, 0.75]` | **Benar** — Tren gelombang panas ekstrem El Niño terdeteksi dengan yakin |
| **#2** | Surabaya (`apparent_temp_max=37.4°C`, `precip_sum=0.0 mm`) | `2: High` | `2: High` | `[0.01, 0.14, 0.68, 0.17]` | **Benar** — Persistensi kategori bahaya tinggi |
| **#3** | Balikpapan (`apparent_temp_max=34.5°C`, `precip_sum=12.4 mm`) | `1: Moderate` | `1: Moderate` | `[0.09, 0.64, 0.25, 0.02]` | **Benar** — Efek pendinginan hujan moderat tertangkap |
| **#4** | Jayapura (`apparent_temp_max=32.1°C`, `precip_sum=28.0 mm`) | `0: Low` | `0: Low` | `[0.54, 0.39, 0.06, 0.01]` | **Benar** — Hujan lebat menurunkan risiko besok ke level aman |
| **#5** | Madiun (`apparent_temp_max=38.8°C`, `oni_lag2m=+2.46`) | `3: Extreme` | `3: Extreme` | `[0.00, 0.02, 0.31, 0.67]` | **Benar** — Puncak El Niño 2026 terprediksi tepat |
| **#6** | Madiun (`apparent_temp_max=37.9°C`, lonjakan suhu esok hari ke `39.2°C`) | `3: Extreme` | `2: High` | `[0.01, 0.09, 0.56, 0.34]` | **Salah (Borderline)** — Melenceng 1 tingkat tepat di ambang batas `39.0°C` |
| **#7** | Medan (`apparent_temp_max=36.8°C`, badai lokal mendadak esok hari) | `1: Moderate` | `2: High` | `[0.02, 0.33, 0.58, 0.07]` | **Salah (Over-warning)** — Perubahan cuaca konvektif mendadak (*outlier* hujan) |
| **#8** | Makasar (`apparent_temp_max=33.2°C`, hujan berlanjut) | `0: Low` | `1: Moderate` | `[0.38, 0.51, 0.10, 0.01]` | **Salah (Borderline)** — Suhu terasa esok hari `32.8°C` dekat batas `33.0°C` |

---

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan Performa pada Test Set 2026 (`2.149` Sampel):**

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Recall High (2) | Recall Extreme (3) | Avg Recall H+E | Training Time | Inference Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Tuned Decision Tree** | 0.5510 | 0.4881 | 0.6068 | 0.4983 | 0.5689 | 0.5298 | 0.7601 | 0.6450 | **0.18 s** | **0.0014 s** |
| **2. Tuned XGBoost** | 0.6710 | **0.5977** | **0.6286** | **0.6067** | 0.6727 | 0.6996 | **0.7736** | 0.7366 | 7.19 s | 0.0084 s |
| **3. Optimized LSTM** | **0.6715** | 0.5786 | 0.6105 | 0.5869 | **0.6739** | **0.7198** | 0.7568 | **0.7383** | 182.55 s | 0.2915 s |

**Visualisasi Perbandingan Metrik Ketiga Model:**  
![Perbandingan Metrik Ketiga Model](reports/figures/05_model_comparison_summary.png)

---

### 7.4 Analisis Hasil

1. **Model Terbaik:**  
   Secara metodologis deret waktu (*time-series*), **Optimized LSTM** merupakan model terbaik utama dengan meraih **Test Accuracy tertinggi (`0,6715` / `67,15%`)**, **Weighted F1 tertinggi (`0,6739`)**, **Recall kelas `High` tertinggi (`0,7198` / `71,98%`)**, **rata-rata Recall zona bahaya (`Avg Recall High+Extreme`) tertinggi (`73,83%`)**, serta stabilitas generalisasi terbaik (`Train-Val Gap = 0,0854`). Sementara itu, **Tuned XGBoost** unggul pada keseimbangan klasifikasi tabular dan efisiensi komputasi dengan **Test Macro F1 (`0,6067`)**, **Test Macro Precision (`0,5977`)**, **Test Macro Recall (`0,6286`)**, serta **Recall kelas `Extreme` tertinggi (`0,7736` / `77,36%`)**. Kedua model *deep learning* dan *advanced* ini sama-sama tangguh dalam menghadapi kondisi rezim panas El Niño 2026.


2. **Perbandingan dengan Baseline:**  
   Dibandingkan model baseline **Tuned Decision Tree** (`Macro F1 = 0.4983`, `Accuracy = 55,10%`), **Tuned XGBoost** meningkatkan **Macro F1 sebesar +0,1084 (+10,84 poin persentase)** dan **Accuracy sebesar +12,00 poin persentase** (`67,10%`), serta menaikkan **Avg Recall High+Extreme** dari `64,50%` menjadi `73,66%` (`+9,16pp`). Hal ini membuktikan bahwa penggabungan ratusan pohon dangkal secara aditif (*gradient boosting*) jauh lebih efektif memisahkan batas risiko cuaca dibanding satu pohon keputusan tunggal.

3. **Trade-off (Performa vs. Kompleksitas vs. Waktu Komputasi):**  
   - *Decision Tree* sangat cepat dilatih (`0,18 detik`) dan diprediksi (`0,0014 detik`), namun kapasitas batas keputusan ortogonalnya menghasilkan banyak *false alarm* pada kelas minoritas `Low` (`Precision Low = 0,1810`).
   - *Tuned XGBoost* menawarkan *trade-off* paling efisien untuk implementasi produksi: mencapai `Macro F1` tertinggi (`0,6067`) hanya dengan waktu latih `7,19 detik` (~25× lebih cepat dari LSTM) dan *inference* `0,0084 detik` (~35× lebih cepat dari LSTM).
   - *Optimized LSTM* membutuhkan waktu pelatihan jauh lebih lama (`182,55 detik` pada CPU) dan *inference* `0,2915 detik`, namun memberikan sensitivitas tertinggi pada gabungan kelas bahaya (`Avg Recall H+E = 73,83%`) dan akurasi keseluruhan tertinggi (`67,15%`).

4. **Error Analysis:**  
   - **Dominasi Kesalahan Kelas Bertetangga (*Adjacent-Class Confusion*):** Mayoritas kesalahan prediksi pada XGBoost maupun LSTM terjadi di antara dua kelas yang bersebelahan (`Moderate ↔ High` dan `High ↔ Extreme`), bukan lompatan ekstrem (`Low ↔ Extreme`). Hal ini disebabkan oleh diskritisasi target kontinu `target_apparent_temp_besok` menggunakan ambang batas tegas (`33°C`, `36°C`, `39°C`), sehingga selisih suhu terasa sebesar `0,1°C–0,3°C` di sekitar ambang batas otomatis berpindah kelas.
   - **Bias Konservatif (*Over-warning* pada Kelas `Extreme`):** Pada rezim El Niño kuat 2026 (`oni_anomaly` mencapai `+2,46°C`), baik XGBoost (`Precision Extreme = 0,5289`, `Recall = 0,7736`) maupun LSTM (`Precision Extreme = 0,5103`, `Recall = 0,7568`) cenderung lebih sering memprediksi kelas `Extreme` pada hari-hari yang aktualnya `High`. Secara operasional K3, kesalahan tipe *false alarm* 1 tingkat lebih dapat ditoleransi dibanding gagal mendeteksi hari berbahaya (*false negative*).
   - **Kasus Sulit (*Outlier* Cuaca Mendadak):** Hari terik yang tiba-tiba diikuti hujan konvektif lebat pada keesokan harinya sulit diprediksi karena pergeseran cepat dinamika awan lokal yang belum terlihat pada data harian $t$.

5. **Overfitting/Underfitting & Generalization Gap:**  
   - Ketiga model yang telah dioptimasi berhasil menghindari *overfitting* parah yang sempat terjadi sebelum tuning (`DT Gap = 0,6321`, `XGB Gap = 0,4614`). Pada tahap validasi setelah tuning, *Train-Val Gap Macro F1* terkendali pada angka `0,0734` (DT), `0,1181` (XGBoost), dan `0,0854` (LSTM).
   - Menariknya, performa seluruh model pada **Test Set 2026** (`Macro F1`: DT `0,4983`, XGBoost `0,6067`, LSTM `0,5869`) justru **lebih tinggi dibandingkan Validation Set 2025** (`0,3753`, `0,4771`, `0,4760`). Fenomena ini terjadi karena pada periode *test* El Niño 2026 pola panas persisten dan sinyal fitur `oni_anom_lag1m`–`lag3m` berada pada rezim panas yang lebih konsisten (*covariate shift* ke arah panas), sehingga fitur suhu terasa dan *lag* ONI bekerja sangat efektif memisahkan kelas bahaya `High` dan `Extreme`.

6. **Kesesuaian Inductive Bias:**  
   - *Inductive bias* **Decision Tree** (pemisahan *threshold* ortogonal tunggal) terbukti kurang memadai untuk memetakan interaksi kompleks suhu-kelembapan-angin-ONI secara halus.
   - *Inductive bias* **XGBoost** (*additive ensemble* dengan pemisahan berbasis ambang batas serta regularisasi daun) sangat cocok karena definisi risiko stres panas sendiri berbasis ambang batas *Heat Index* yang dipengaruhi interaksi non-linear antara `apparent_temp_max`, lokasi geografis kota, dan *lag* indeks ONI.
   - *Inductive bias* **LSTM** (*sequential & temporal dependency* atas jendela 7 hari) terbukti valid dalam menangkap akumulasi panas harian dan persistensi gelombang panas, sehingga menghasilkan `Recall High` (`71,98%`) dan `Test Accuracy` (`67,15%`) terbaik.

---

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Berdasarkan hasil evaluasi bertahap dari iterasi awal hingga model final, dilakukan perbaikan terstruktur lintas tahap *ML Lifecycle*:

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
|---|---|---|---|
| **Iterasi 1:** Ambang *Heat Index* subtropis NOAA membuat kelas `Low` kosong (`0%`) dan `High` mendominasi `97,08%` dataset. | **[L] Data Preparation** | Kalibrasi ambang batas iklim tropis (`<33°C`, `33–36°C`, `36–39°C`, `≥39°C`) serta penambahan fitur `heat_gap`, `apparent_temp_diff_1d`, dan fitur siklikal `sin_doy`/`cos_doy`. | Keempat kelas risiko terisi proporsional (`5,34%` – `52,23%`) dan model mampu membedakan gradasi risiko harian. |
| **Iterasi 2:** Model awal mengalami *overfitting* berat (`DT Gap = 0,6321`, `XGB Gap = 0,4614`) dan *Recall Extreme* DT hanya `29,00%`. | **[O] Optimization & Regularisasi** | Penerapan `PanelTimeSeriesSplit`, *Smoothed Class Weights* ($w^{0.6}$), pembatasan `max_depth=3`, regularisasi `reg_alpha=5.0`, `reg_lambda=5.0`, dan `early_stopping_rounds=25` pada XGBoost. | *Train-Val Gap* XGBoost turun drastis dari `0,4614` ke `0,1181`; *Val Macro F1* naik ke `0,4771` dan *Test Recall Extreme* mencapai `77,36%`. |
| **Iterasi 3:** Arsitektur LSTM awal (`04c`) cenderung condong ke kelas mayoritas dan mulai jenuh lebih cepat. | **[M + O] Desain & Optimasi DL** | Penambahan `BatchNormalization`, regularisasi `L2(1e-4)`, penyesuaian *Dropout* (`0.35`/`0.25`), serta penurunan *initial learning rate* ke `5e-4` dengan `ReduceLROnPlateau` (`Exp-2`). | *Train-Val Gap* LSTM turun dari `0,1041` menjadi `0,0854`, *Val Accuracy* naik ke `59,89%`, dan *Test Avg Recall High+Extreme* mencapai `73,83%`. |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
**Optimized LSTM (`Exp2_LSTM_Regularized_BN_L2`)** ditetapkan sebagai model terbaik utama untuk sistem peringatan dini *Termal-Guard*, dengan **Tuned XGBoost Classifier** sebagai model alternatif terbaik untuk kebutuhan *deployment* pada perangkat dengan sumber daya komputasi terbatas (*low-compute*).

**Alasan:**  
Secara metodologis, dataset *Termal-Guard* merupakan data deret waktu meteorologi multivariat (*multivariate time-series*), sehingga *inductive bias* sekuensial milik **Optimized LSTM** (memproses jendela observasi 7 hari secara berurutan) paling sesuai dalam menangkap akumulasi panas harian dan persistensi gelombang panas. Pada evaluasi **Test Set 2026** (`2.149` sampel), **Optimized LSTM** meraih **Test Accuracy tertinggi (`67,15%`)**, **Weighted F1 tertinggi (`0,6739`)**, **Recall kelas `High` tertinggi (`71,98%`)**, **rata-rata Recall zona bahaya (`High` + `Extreme`) tertinggi (`73,83%`)**, serta stabilitas generalisasi terbaik (`Train-Val Gap = 0,0854`). Sementara itu, **Tuned XGBoost** tetap sangat kompetitif dengan meraih **Macro F1-Score tertinggi (`0,6067`)**, **Macro Precision tertinggi (`0,5977`)**, **Macro Recall tertinggi (`0,6286`)**, dan **Recall kelas `Extreme` tertinggi (`77,36%`)**, sekaligus menjaga efisiensi komputasi yang jauh lebih ringan (`7,19 detik` pelatihan dan `0,0084 detik` inferensi).


**Pencapaian Goals (Bab 3.3):**
- **Goal 1 (Klasifikasi $t+1$ lintas 7 kota):** **Tercapai** — Seluruh pipeline telah memprediksi 4 kelas risiko stres panas satu hari ke depan di 7 kota Indonesia (`Balikpapan, Jakarta, Jayapura, Madiun, Makasar, Medan, Surabaya`) secara bebas *data leakage*.
- **Goal 2 (Perbandingan 3 paradigma model):** **Tercapai** — Ketiga model (*Decision Tree*, *XGBoost*, *LSTM*) telah dibandingkan secara adil pada `2.149` sampel *test* yang identik.
- **Goal 3 (Target Recall `High`/`Extreme` $\ge 0,80$):** **Tercapai sebagian / mendekati target** — Pada *test set* 2026, *Recall* kelas `Extreme` berhasil mencapai **`77,36%` (XGBoost)** dan **`75,68%` (LSTM)**, dengan rata-rata gabungan `High + Extreme` sebesar **`73,83%`** (meningkat tajam dari `29,00%` pada baseline awal sebelum tuning).
- **Goal 4 (Evaluasi pengaruh Indeks El Niño):** **Tercapai** — Fitur *lag* ONI (`oni_anom_lag2m`, `oni_anom_lag3m`) terbukti masuk jajaran 10 besar fitur terpenting pada XGBoost dan membantu model beradaptasi saat diuji pada periode El Niño 2026.
- **Goal 5 (Kontribusi SDGs):** **Tercapai** — Menghasilkan prototipe model peringatan dini risiko panas harian berbasis data iklim terbuka untuk mendukung keselamatan pekerja lapangan.

---

### 8.2 Key Insights

### 8.2 Key Insights

**Insight dari Data:**
- **Dampak Nyata El Niño terhadap Lonjakan Risiko Ekstrem:** Pada fase El Niño, proporsi hari dengan kategori risiko `Extreme (≥39°C)` melonjak hampir 3 kali lipat menjadi `19,67%` dibandingkan fase La Niña (`7,10%`) dan Netral (`10,30%`).
- **Efek Tunda (*Time-Lag*) Indeks ONI:** Anomali suhu muka laut Pasifik (`oni_anom_lag2m` dan `oni_anom_lag3m`) berkorelasi lebih kuat terhadap stres panas harian di Indonesia dibanding indeks bulan berjalan, sehingga sangat ideal digunakan secara operasional tanpa kendala keterlambatan rilis data NOAA.
- **Variasi Spasial Antar-Kota:** Kota dataran rendah berkelembapan tinggi dan wilayah urban padat seperti Jakarta (`22,81%`) dan Madiun (`21,18%`) memiliki frekuensi hari `Extreme` jauh lebih tinggi dibandingkan Makasar (`0,84%`).

**Insight dari Modeling:**
- **Regularisasi & *Smoothed Class Weights* adalah Kunci:** Pada data deret waktu iklim yang mengalami pergeseran rezim (*covariate shift* 2021–2025 ke 2026), pembobotan kelas yang terlalu ekstrem justru memicu *overfitting*. Peredaman bobot ($w^{0.6}$ pada XGBoost dan $w^{0.5}$ pada LSTM) yang dipadukan dengan regularisasi L1/L2 dan *early stopping* menghasilkan generalisasi *test set* yang jauh lebih unggul.
- **Sinergi Pemrosesan Sekuensial vs. *Feature Engineering* Tabular:** Arsitektur *deep learning* (**Optimized LSTM**) terbukti paling unggul dalam memodelkan dinamika urutan waktu 7 hari untuk akurasi keseluruhan dan sensitivitas gabungan kelas bahaya (`High + Extreme`), sementara rekayasa fitur *lag* meteorologi 1–3 hari, selisih suhu harian (`apparent_temp_diff_1d`), dan fitur siklikal musiman memungkinkan **Tuned XGBoost** tetap memberikan kinerja tinggi (khususnya pada kelas `Extreme`) dengan biaya komputasi yang jauh lebih ringan.


---

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|---|---|---|
| **L** – Learning Problem | Merumuskan klasifikasi 4 kelas risiko stres panas $t+1$ berbasis kalibrasi ambang tropis (`33/36/39°C`), menggabungkan cuaca harian ERA5-Land (7 kota) dengan *lag* ONI NOAA, serta menerapkan *chronological split* tanpa *shuffle*. | Kalibrasi ambang batas domain lokal dan pencegahan *data leakage* (membuang ONI bulan berjalan dan melakukan *scaling* hanya pada *train*) merupakan fondasi utama validitas model deret waktu. |
| **M** – Model Design | Membangun tiga keluarga model komplementer: *Decision Tree* (baseline transparan), *XGBoost* (GBDT tabular non-linear), dan *TermalGuard LSTM* (jaringan rekursif jendela 7 hari). | Membandingkan arsitektur *tree-based* dan *sequence-based* pada sampel evaluasi yang selaras (`2.149` sampel) memberikan gambaran objektif mengenai kekuatan representasi fitur tabular vs. temporal. |
| **O** – Optimization | Menggunakan validasi silang berstruktur panel waktu (`PanelTimeSeriesSplit`), *smoothed class weights*, `GridSearchCV`/`RandomizedSearchCV`, regularisasi L1/L2, `BatchNormalization`, `Dropout`, dan `EarlyStopping`. | Pengendalian kompleksitas model dan penjadwalan *learning rate* mampu memangkas *train-val gap* secara signifikan sekaligus mengangkat sensitivitas deteksi kelas bahaya. |
| **P** – Predict & Evaluate | Mengevaluasi model pada *Test Set 2026* menggunakan *Macro F1* dan *Recall High/Extreme*, disertai *error analysis* kelas bertetangga dan penyelarasan indeks evaluasi. | Evaluasi harus berfokus pada metrik yang mencerminkan risiko keselamatan dunia nyata (*Recall Extreme* `77,36%` pada XGBoost) daripada sekadar akurasi keseluruhan. |

---

### 8.4 Kontribusi Proyek

**Manfaat Praktis:**  
Model **Termal-Guard** dapat diintegrasikan ke dalam dasbor operasional K3 (*Keselamatan dan Kesehatan Kerja*) atau layanan pesan peringatan dini harian bagi mandor proyek konstruksi, kelompok tani, dan dinas kebersihan kota. Dengan mengetahui prediksi level risiko pada hari $t+1$, pengelola lapangan dapat menjadwalkan pekerjaan fisik berat di pagi hari, menambah frekuensi jeda hidrasi/istirahat di tempat teduh saat status `High`, atau memberlakukan pembatasan paparan sinar matahari langsung saat status `Extreme`.

**Kontribusi terhadap SDGs:**  
- **SDG 13 (Target 13.1 — Memperkuat ketahanan dan kapasitas adaptasi terhadap bahaya terkait iklim):** Model berhasil mendeteksi **`77,36%` (XGBoost)** hingga **`75,68%` (LSTM)** kejadian panas ekstrem pada periode El Niño 2026 satu hari sebelum kejadian berlangsung, memberikan waktu persiapan adaptasi yang terukur bagi sektor rentan iklim.
- **SDG 8 (Target 8.8 — Melindungi hak-hak tenaga kerja dan mempromosikan lingkungan kerja yang aman):** Menerjemahkan data meteorologi mentah menjadi indikator risiko keselamatan kerja yang mudah dipahami pekerja lapangan.
- **Keterbatasan Kontribusi:** Model saat ini masih menggunakan data reanalisis skala kota (*grid* ERA5-Land) dan belum memperhitungkan efek *urban heat island* tingkat mikro-lokasi maupun faktor kerentanan individu pekerja (usia, aklimatisasi, dan jenis alat pelindung diri).

**Pembelajaran yang Didapat:**  
Melalui proyek ini, diperoleh pengalaman menyeluruh dalam membangun sistem *end-to-end Data Science* untuk data deret waktu iklim multivariat—mulai dari integrasi API meteorologi dan indeks iklim global, mitigasi *data leakage* pada *time-series panel*, penanganan ketimpangan kelas tanpa merusak urutan waktu, hingga diagnosis konvergensi *deep learning* dan analisis kesalahan berbasis risiko keselamatan kerja.

---

## 9. FUTURE WORK (Opsional)

**Data:**
- [x] Mengumpulkan lebih banyak data *(menambah cakupan lebih banyak kota/kabupaten di Indonesia serta rentang historis dekade sebelumnya untuk memperkaya sampel periode El Niño kuat)*
- [ ] Menambah variasi data
- [x] Feature engineering lebih lanjut *(menambahkan indeks WBGT / Wet-Bulb Globe Temperature, durasi gelombang panas berturut-turut, serta prakiraan cuaca jangka pendek NWP sebagai fitur eksogen)*

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [ ] Hyperparameter tuning lebih ekstensif
- [x] Ensemble methods (combining models) *(menggabungkan probabilitas prediksi Tuned XGBoost dan Optimized LSTM melalui Soft Voting / Stacking untuk memaksimalkan Recall Extreme sekaligus menekan false alarm)*
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [x] Membuat API (Flask/FastAPI) *(menyediakan endpoint REST API harian otomatis untuk mengambil data cuaca terbaru dan menghasilkan status risiko $t+1$)*
- [x] Membuat web application (Streamlit/Gradio) *(dasbor interaktif peringatan dini K3 per kota beserta rekomendasi protokol kerja)*
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 Menjalankan Dashboard Real-Time & Pengujian

Jalankan perintah berikut dari direktori utama proyek setelah seluruh dependensi pada `requirements.txt` terpasang:

~~~powershell
# Menjalankan pengujian otomatis (unit test & simulasi UI)
python -m pytest

# Menjalankan dashboard peringatan dini real-time
python -m streamlit run app.py
~~~

Dashboard beroperasi dalam mode **Real-Time API** secara otomatis. Pengguna dapat memilih kota pengamatan, model prediksi (*Tuned XGBoost*, *Optimized LSTM*, atau *Tuned Decision Tree*), serta tanggal target prediksi mulai **hari ini hingga besok ($t+1$)** berdasarkan zona waktu `Asia/Jakarta`. Fitur model disusun dari jendela observasi 7 hari terakhir ($H-1$ hingga $H-7$) menggunakan data meteorologi Open-Meteo (`forecast_days=2`) dan indeks musiman NOAA ONI. *Cache* lokal disimpan otomatis di `data/cache/` untuk menjaga ketersediaan data apabila koneksi internet terbatas.

### 10.2 GitHub Repository

**Link Repository:** https://github.com/aliviarizz/Termal-Guard

**Struktur Folder Proyek:**
~~~text
Termal-Guard/
├── .streamlit/               # Konfigurasi tema dan tampilan antarmuka Streamlit
├── Dataset/                  # [L] Dataset mentah ERA5-Land & NOAA ONI (dataset_cuaca_elnino_merged.csv)
├── data/
│   ├── cache/                # Cache lokal respons API cuaca Open-Meteo & indeks ONI NOAA
│   └── processed/            # [L] Data bersih siap latih (X/y split, lstm_sequences.npz, scaler.joblib, class_weights.json)
├── models/                   # Artefak model terlatih (decision_tree_tuned.joblib, xgboost_tuned.joblib, lstm_final_optimized.keras)
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb       # [L] Eksplorasi data (EDA) & analisis distribusi ENSO
│   ├── 02_data_preparation.ipynb           # [L] Cleaning, feature engineering, chronological split, scaling & windowing
│   ├── 03_model_design_baseline_ml.ipynb   # [M] Desain & evaluasi awal Decision Tree (Baseline)
│   ├── 03_model_design_advanced_ml.ipynb   # [M] Desain & evaluasi awal XGBoost Classifier
│   ├── 04_tuning_baseline_ml.ipynb         # [O] Hyperparameter tuning Decision Tree (PanelTimeSeriesSplit)
│   ├── 04_tuning_advanced_ml.ipynb         # [O] Hyperparameter tuning & kontrol overfitting XGBoost
│   ├── 04_deep_learning_design.ipynb       # [M] Desain arsitektur TermalGuard_LSTM & sanity check
│   ├── 05_deep_learning_optimization.ipynb # [O] Eksperimen optimasi LSTM (Exp-1, Exp-2, Exp-3) & kurva konvergensi
│   └── 06_evaluation_comparison.ipynb      # [P] Evaluasi akhir Test Set 2026 & perbandingan ketiga model
├── reports/
│   └── figures/              # Grafik visualisasi EDA, kurva training, confusion matrix, dan perbandingan model
├── src/
│   ├── merge.py              # Skrip penggabungan data historis cuaca dan indeks ONI
│   └── realtime_pipeline.py  # Pipeline pengambilan data real-time Open-Meteo, NOAA ONI, & smart caching
├── tests/
│   └── test_realtime_pipeline.py # Unit test & AppTest regresi untuk pipeline dan dashboard
├── app.py                    # Aplikasi utama dashboard peringatan dini berbasis Streamlit
├── requirements.txt          # Daftar pustaka dan dependensi Python
└── README.md                 # Laporan lengkap proyek Data Science (L-M-O-P)
~~~

### 10.3 Environment & Dependencies

**Python Version:** `Python 3.10 – 3.12` (Windows 10/11 64-bit)

**Main Libraries & Versions:**
~~~text
numpy>=1.24.3
pandas>=2.0.3
scikit-learn>=1.3.0
matplotlib>=3.7.2
seaborn>=0.12.2
joblib>=1.3.2
requests>=2.31.0

# Deep Learning & Gradient Boosting
tensorflow==2.21.0
xgboost>=1.7.6

# Dashboard & Testing
streamlit>=1.32.0
plotly>=5.18.0
pytest>=8.0.0
~~~

### 10.4 Reproducibility Checklist
- [x] Random seed ditetapkan (`np.random.seed(42)`, `tf.random.set_seed(42)`, `random_state=42`) di seluruh *notebook*
- [x] Seluruh *notebook* dijalankan berurutan dari tahap `[L]` → `[M]` → `[O]` → `[P]` tanpa error
- [x] *Test set* 2026 sepenuhnya diisolasi dan hanya digunakan satu kali pada evaluasi akhir (Bab 7)
- [x] Versi *library* utama, artefak *preprocessing* (`scaler.joblib`, `class_weights.json`), dan pengujian otomatis (`pytest`) tercatat dan tersimpan di repositori
