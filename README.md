# Segmentasi Pelanggan E-Commerce dengan K-Means pada Hadoop HDFS, Apache Spark, dan Spark MLlib

Proyek Akhir Big Data Kelompok 4, Program Studi S1 Informatika, Universitas Negeri Surabaya (2026).
Anggota: Miftachur Risky, Sutan Fil Ilmi, M Thoriq Dhiya Ul Haq, Achmad Hisyammuddin, Fatih Almas.

Alur: **Sumber data (Kaggle CSV) → HDFS → Apache Spark (SQL/DataFrame) → Spark MLlib K-Means → Evaluasi → Artikel**

## Dataset

- Nama: *E-Commerce Sales Analytics Dataset* oleh Shair Khan (Kaggle), versi 1 (diperbarui 2026-08-25)
- URL: https://www.kaggle.com/datasets/datascikhan/e-commerce-sales-and-customer-analytics
- Lisensi: **CC0: Public Domain** (diambil dari metadata API Kaggle)
- Metode pengumpulan: diunduh manual dari Kaggle (5 file CSV, total 88.588.419 byte, sama dengan
  ukuran yang tercatat di Kaggle), lalu diunggah ke HDFS dengan `00_upload_hdfs.sh`.
- File: `ecommerce_sales_customer_analytics_150k.csv`, `customer_master.csv`, `order_items.csv`,
  `product_catalog.csv`, `dataset_statistics.csv`.
- Deskripsi Kaggle tidak menyebutkan apakah data ini asli atau sintetis. Pola recency yang berulang
  tepat setiap ±365 hari mengindikasikan data sintetis, jadi bahas ini sebagai keterbatasan.
- Dataset tidak disertakan di repositori ini. Unduh dari Kaggle, ekstrak ke satu folder, lalu arahkan
  `ARCHIVE_DIR` ke folder itu (bawaan: `~/Downloads/archive`).
- Ukuran: 138.116 transaksi (46 kolom), 397.569 item pesanan, 25.000 pelanggan, 1.175 produk,
  periode 2021-01-01 s.d. 2025-12-31.

## Pemetaan ke persyaratan panduan

| Persyaratan panduan | File |
|---|---|
| A. HDFS: buat direktori, unggah data mentah, bukti tersimpan | `00_upload_hdfs.sh` |
| A/B. Spark membaca dari HDFS, cek struktur/tipe/jumlah baris, data kosong, duplikat, data tidak valid | `step1_eksplorasi.py` |
| B. Pembersihan dan transformasi; hasil olahan disimpan ke HDFS (Parquet) | `step2_pembersihan_rfm.py` |
| B. Minimal 3 analisis Spark SQL / DataFrame API (ada 4) | `step3_analisis_spark_sql.py` |
| C. Transformasi fitur, K-Means MLlib, pemilihan K dan evaluasi | `step4_k_optimal.py` |
| C. Model final, uji stabilitas, PCA, model disimpan ke HDFS | `step5_model_final.py` |
| C. Interpretasi klaster dan keterbatasan | `step6_profiling.py` |
| 6. Evaluasi waktu proses berdasarkan skenario eksperimen (skala data dan jumlah core) | `step7_eksperimen_skala.py` |

## Persiapan (sekali saja)

```bash
# 1. Hidupkan HDFS (Docker). hadoop/compose.yaml sudah membuka port 9866 (transfer data datanode).
cd hadoop
sudo docker compose up -d          # kalau sebelumnya sudah jalan: sudo docker compose up -d --force-recreate

# 2. Agar Spark di laptop dapat menghubungi datanode lewat hostname-nya:
echo "127.0.0.1 datanode namenode" | sudo tee -a /etc/hosts

# 3. Lingkungan Python (dari folder utama repositori):
cd ..
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Butuh Java 17+. Antarmuka web HDFS ada di http://localhost:9870.

## Menjalankan

```bash
chmod +x 00_upload_hdfs.sh run_all.sh
./run_all.sh                     # seluruh langkah, termasuk unggah ke HDFS
# atau satu per satu:
./00_upload_hdfs.sh
.venv/bin/python step1_eksplorasi.py
...
.venv/bin/python step7_eksperimen_skala.py   # paling lama (~10–20 menit); REPS=1 untuk uji cepat
```

Uji tanpa HDFS (memakai file lokal), misalnya kalau Docker sedang mati:

```bash
export RAW_DIR=file://$HOME/Downloads/archive PROC_DIR=file:///tmp/proyek_processed
```

Pilihan K bisa diganti dengan `K_FINAL=2 .venv/bin/python step4_k_optimal.py` lalu ulangi langkah 5–7.

ARCHIVE_DIR=/path/ke/folder/csv ./00_upload_hdfs.sh   # jika dataset tidak di ~/Downloads/archive

## Keputusan metodologi (ringkas)

- **Hanya pesanan `Completed`** yang dihitung (17,8% pesanan berstatus Cancelled/Returned/Pending
  dan bukan pendapatan riil).
- **Fitur K-Means (perilaku transaksi):** recency, frequency, monetary, avg_quantity,
  avg_discount_pct (diskon sebagai persentase dari gross sales, bukan nominal, agar tidak
  menduplikasi informasi monetary).
- Usia dan biaya akuisisi tidak dipakai sebagai fitur. Skenario B membuktikan keduanya menurunkan
  silhouette (0,385 → 0,293), dan kedua atribut hanya dipakai untuk profiling.
- log1p untuk fitur dengan skewness > 1, lalu StandardScaler (mean 0, std 1).
- **Pemilihan K:** semua K dengan silhouette ≥ (maksimum − 0,01) menjadi kandidat, lalu dipilih K
  terbesar. Hasilnya K = 4, yang merupakan K terakhir sebelum silhouette turun tajam di K = 5.
- Silhouette dari `ClusteringEvaluator` Spark memakai **squared Euclidean**, sehingga nilainya
  tidak dapat dibandingkan langsung dengan silhouette scikit-learn (Euclidean).

## Hasil utama

- K = 4, silhouette 0,3768 (squared Euclidean), stabil pada 5 seed.
- Segmen Loyal Bernilai Tinggi: 26,15% pelanggan, 45,29% pendapatan.
- Empat core 2,05 kali lebih cepat daripada satu core pada data asli.

## Struktur repositori

- `hadoop/`: `compose.yaml` dan konfigurasi `core-site.xml`, `hdfs-site.xml` untuk NameNode dan DataNode.
- `00_upload_hdfs.sh`, `step1_*.py` s.d. `step7_*.py`, `run_all.sh`, `common.py`: pipeline.
- `hasil/`: keluaran setiap langkah dari eksekusi pada HDFS (CSV, PNG, JSON, log).

## Struktur keluaran

- HDFS `/proyek_akhir/raw/`: 5 CSV mentah
- HDFS `/proyek_akhir/processed/`: `transaksi_bersih.parquet`, `pelanggan_rfm.parquet`,
  `pelanggan_klaster.parquet`, `model_kmeans_k4/`
- Lokal `hasil/`: tabel CSV, grafik PNG, dan ringkasan JSON setiap langkah, untuk artikel
