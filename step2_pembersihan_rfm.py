"""
LANGKAH 2: PEMBERSIHAN DATA & TRANSFORMASI KE LEVEL PELANGGAN (RFM) DENGAN SPARK
- Menghapus duplikat, baris tanpa kunci, dan nilai tidak valid
- Hanya pesanan berstatus Completed yang dihitung sebagai transaksi riil
- Agregasi per pelanggan: Recency, Frequency, Monetary + pola transaksi
- Menyimpan hasil ke HDFS dalam format Parquet
"""

from common import F, PROC_DIR, get_spark, baca_csv, simpan_json, judul

spark = get_spark("Step2-Pembersihan-RFM")
judul("LANGKAH 2: PEMBERSIHAN DATA & AGREGASI RFM")

trx = baca_csv(spark, "transaksi")
cm = baca_csv(spark, "customer_master")
log = {"baris_awal": trx.count()}

# 2.1 Pembersihan
trx = trx.dropDuplicates(["order_id"])
log["setelah_hapus_duplikat_order"] = trx.count()

trx = trx.dropna(subset=["order_id", "customer_id", "order_date", "net_sales", "quantity", "gross_sales"])
log["setelah_hapus_kunci_kosong"] = trx.count()

trx = trx.filter((F.col("net_sales") > 0) & (F.col("quantity") > 0) & (F.col("gross_sales") > 0)
                 & (F.col("discount_amount") >= 0))
log["setelah_hapus_nilai_tidak_valid"] = trx.count()

# Pesanan batal, diretur, atau belum selesai tidak mencerminkan belanja riil.
trx = trx.filter(F.col("order_status") == "Completed")
log["setelah_filter_completed"] = trx.count()

# 2.2 Transformasi tingkat transaksi
trx = (trx.withColumn("order_date", F.to_date("order_date"))
          .withColumn("discount_pct", F.col("discount_amount") / F.col("gross_sales")))

for k, v in log.items():
    print(f"  {k:<34}: {v:,}")

# Transaksi bersih disimpan untuk analisis Spark SQL (Langkah 3).
trx.write.mode("overwrite").parquet(f"{PROC_DIR}/transaksi_bersih.parquet")

# 2.3 Agregasi RFM per pelanggan
max_date = trx.agg(F.max("order_date")).first()[0]
print(f"\n  Tanggal referensi Recency: {max_date}")

rfm = (trx.groupBy("customer_id").agg(
            F.max("order_date").alias("last_order_date"),
            F.countDistinct("order_id").alias("frequency"),
            F.round(F.sum("net_sales"), 2).alias("monetary"),
            F.avg("quantity").alias("avg_quantity"),
            F.avg("discount_pct").alias("avg_discount_pct"))
          .withColumn("recency", F.datediff(F.lit(max_date), F.col("last_order_date")))
          .drop("last_order_date"))

# 2.4 Gabung dengan customer_master (atribut profil untuk profiling klaster)
pelanggan = rfm.join(
    cm.select("customer_id", "customer_age", "gender", "customer_segment", "region",
              "customer_state", "customer_acquisition_cost"),
    on="customer_id", how="inner")

n_pelanggan = pelanggan.count()
log.update({"tanggal_referensi": str(max_date), "pelanggan_unik": n_pelanggan})
print(f"  Jumlah pelanggan unik (1 baris = 1 pelanggan): {n_pelanggan:,}")

print("\n  Statistik deskriptif fitur level pelanggan:")
pelanggan.select("recency", "frequency", "monetary", "avg_quantity", "avg_discount_pct").summary(
    "count", "mean", "stddev", "min", "25%", "50%", "75%", "max").show(truncate=False)

pelanggan.write.mode("overwrite").parquet(f"{PROC_DIR}/pelanggan_rfm.parquet")
print(f"  Disimpan ke HDFS: {PROC_DIR}/transaksi_bersih.parquet")
print(f"  Disimpan ke HDFS: {PROC_DIR}/pelanggan_rfm.parquet")

simpan_json(log, "step2_log_pembersihan.json")
spark.stop()
