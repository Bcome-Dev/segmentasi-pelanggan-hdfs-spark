"""
Konfigurasi bersama untuk seluruh tahapan proyek.

Alur: Sumber Data (Kaggle CSV) -> HDFS -> Apache Spark -> Spark MLlib -> Evaluasi -> Artikel

Lokasi data diatur lewat variabel lingkungan agar kode yang sama bisa dijalankan
terhadap HDFS (default) maupun file lokal (untuk uji cepat):
    HDFS_URI   default hdfs://localhost:8020
    RAW_DIR    default <HDFS_URI>/proyek_akhir/raw        (CSV mentah)
    PROC_DIR   default <HDFS_URI>/proyek_akhir/processed  (Parquet hasil olahan, model)
"""

import os
import sys
import json
from pathlib import Path

# Spark menulis ke HDFS sebagai user ini (pemilik HDFS di container apache/hadoop).
os.environ.setdefault("HADOOP_USER_NAME", "hadoop")
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession, functions as F  # noqa: E402

HDFS_URI = os.environ.get("HDFS_URI", "hdfs://localhost:8020")
RAW_DIR = os.environ.get("RAW_DIR", f"{HDFS_URI}/proyek_akhir/raw")
PROC_DIR = os.environ.get("PROC_DIR", f"{HDFS_URI}/proyek_akhir/processed")

# Hasil kecil (tabel CSV, grafik PNG) disimpan lokal untuk dimasukkan ke artikel.
HASIL_DIR = Path(__file__).resolve().parent / "hasil"
HASIL_DIR.mkdir(exist_ok=True)

FILES = {
    "transaksi": "ecommerce_sales_customer_analytics_150k.csv",
    "customer_master": "customer_master.csv",
    "order_items": "order_items.csv",
    "product_catalog": "product_catalog.csv",
    "dataset_statistics": "dataset_statistics.csv",
}

SEED = 42

# Fitur perilaku transaksi (sesuai topik: frekuensi, nilai, dan pola transaksi).
FITUR_UTAMA = ["recency", "frequency", "monetary", "avg_quantity", "avg_discount_pct"]
# Fitur demografi/akuisisi, hanya dipakai di skenario pembanding.
FITUR_TAMBAHAN = ["customer_age", "customer_acquisition_cost"]

SKENARIO = {
    "A_perilaku": FITUR_UTAMA,
    "B_perilaku_demografi": FITUR_UTAMA + FITUR_TAMBAHAN,
}
SKENARIO_UTAMA = "A_perilaku"


def get_spark(app_name: str, master: str | None = None) -> SparkSession:
    spark = (
        SparkSession.builder.appName(app_name)
        .master(master or os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        # Datanode berjalan di Docker: klien harus menghubungi datanode lewat hostname,
        # bukan IP internal container.
        .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def baca_csv(spark: SparkSession, nama: str):
    """Membaca satu CSV mentah dari RAW_DIR (HDFS)."""
    return spark.read.csv(
        f"{RAW_DIR}/{FILES[nama]}",
        header=True,
        inferSchema=True,
        quote='"',
        escape='"',
    )


def kolom_log(df, fitur, ambang=1.0):
    """Fitur dengan skewness > ambang akan ditransformasi log1p."""
    row = df.select([F.skewness(c).alias(c) for c in fitur]).first()
    return {c: float(row[c]) for c in fitur}, [c for c in fitur if row[c] > ambang]


def transform_log(df, fitur, log_cols):
    """Menambahkan kolom <fitur>_t (log1p jika fitur miring, selain itu nilai asli)."""
    for c in fitur:
        expr = F.log1p(F.col(c)) if c in log_cols else F.col(c)
        df = df.withColumn(f"{c}_t", expr.cast("double"))
    return df


def simpan_json(obj, nama_file):
    with open(HASIL_DIR / nama_file, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def judul(teks):
    print("\n" + "=" * 72)
    print(teks)
    print("=" * 72)
