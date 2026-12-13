"""
LANGKAH 3: ANALISIS DATA DENGAN SPARK SQL / DATAFRAME API (minimal 3 analisis)
  A1. Tren penjualan bulanan & tahunan           (agregasi waktu, Spark SQL)
  A2. Kinerja kategori produk                    (join 3 tabel, agregasi, pengurutan)
  A3. Nilai pelanggan per segmen & wilayah       (pengelompokan, statistik, window function)
  A4. Kebocoran pendapatan: batal/retur per kanal (filter, pola data, DataFrame API)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pyspark.sql import Window
from common import F, PROC_DIR, HASIL_DIR, get_spark, baca_csv, judul

spark = get_spark("Step3-Analisis-SparkSQL")
judul("LANGKAH 3: ANALISIS DATA DENGAN SPARK SQL")

trx = spark.read.parquet(f"{PROC_DIR}/transaksi_bersih.parquet")
trx.createOrReplaceTempView("trx")
baca_csv(spark, "order_items").createOrReplaceTempView("order_items")
baca_csv(spark, "product_catalog").createOrReplaceTempView("product_catalog")


def simpan(df, nama, n=20):
    df.show(n, truncate=False)
    df.toPandas().to_csv(HASIL_DIR / nama, index=False)
    print(f"  -> hasil/{nama}")


# A1
judul("A1. Tren penjualan per tahun (pesanan Completed)")
tahunan = spark.sql("""
    SELECT YEAR(order_date) AS tahun,
           COUNT(*) AS jumlah_order,
           COUNT(DISTINCT customer_id) AS pelanggan_aktif,
           CAST(SUM(net_sales) AS DECIMAL(14,2)) AS pendapatan,
           CAST(AVG(net_sales) AS DECIMAL(10,2)) AS rata2_nilai_order,
           CAST(SUM(profit) AS DECIMAL(14,2)) AS laba
    FROM trx GROUP BY YEAR(order_date) ORDER BY tahun
""")
simpan(tahunan, "A1_tren_tahunan.csv")

bulanan = spark.sql("""
    SELECT DATE_FORMAT(order_date, 'yyyy-MM') AS bulan, CAST(SUM(net_sales) AS DECIMAL(14,2)) AS pendapatan,
           COUNT(*) AS jumlah_order
    FROM trx GROUP BY 1 ORDER BY 1
""").toPandas()
bulanan.to_csv(HASIL_DIR / "A1_tren_bulanan.csv", index=False)
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(pd.to_datetime(bulanan["bulan"]), bulanan["pendapatan"].astype(float) / 1e6, color="#2a6f97", linewidth=2)
ax.set_title("Pendapatan bulanan (pesanan Completed)", fontweight="bold")
ax.set_ylabel("Juta USD")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HASIL_DIR / "A1_tren_bulanan.png", dpi=150)
plt.close(fig)
print("  -> hasil/A1_tren_bulanan.png")

# A2
judul("A2. Kinerja kategori produk (order_items x product_catalog x transaksi)")
kategori = spark.sql("""
    SELECT p.product_category AS kategori,
           COUNT(DISTINCT i.order_id) AS jumlah_order,
           SUM(i.quantity) AS unit_terjual,
           CAST(SUM(i.net_sales) AS DECIMAL(14,2)) AS pendapatan,
           CAST(SUM(i.profit) AS DECIMAL(14,2)) AS laba,
           ROUND(100 * SUM(i.profit) / SUM(i.net_sales), 2) AS margin_pct,
           ROUND(100 * AVG(i.discount_percentage), 2) AS rata2_diskon_pct
    FROM order_items i
    JOIN trx t ON i.order_id = t.order_id
    JOIN product_catalog p ON i.product_id = p.product_id
    GROUP BY p.product_category
    ORDER BY pendapatan DESC
""")
simpan(kategori, "A2_kinerja_kategori.csv")

# A3
judul("A3. Nilai pelanggan per segmen & wilayah (dengan peringkat per wilayah)")
per_pelanggan = trx.groupBy("customer_id", "customer_segment", "region").agg(
    F.sum("net_sales").alias("total_belanja"), F.count("*").alias("jumlah_order"))
segmen = (per_pelanggan.groupBy("region", "customer_segment").agg(
              F.count("*").alias("jumlah_pelanggan"),
              F.round(F.avg("total_belanja"), 2).alias("rata2_belanja_pelanggan"),
              F.round(F.percentile_approx("total_belanja", 0.5), 2).alias("median_belanja"),
              F.round(F.avg("jumlah_order"), 2).alias("rata2_order"))
          .withColumn("peringkat_di_wilayah", F.rank().over(
              Window.partitionBy("region").orderBy(F.desc("rata2_belanja_pelanggan"))))
          .orderBy("region", "peringkat_di_wilayah"))
simpan(segmen, "A3_segmen_wilayah.csv", n=40)

# A4: memakai data mentah (sebelum filter) untuk melihat pesanan yang tidak menjadi pendapatan
judul("A4. Pesanan batal/retur/pending per kanal penjualan (data mentah)")
mentah = baca_csv(spark, "transaksi")
kanal = (mentah.groupBy("sales_channel").agg(
             F.count("*").alias("total_order"),
             F.round(100 * F.avg((F.col("order_status") == "Cancelled").cast("int")), 2).alias("batal_pct"),
             F.round(100 * F.avg((F.col("order_status") == "Returned").cast("int")), 2).alias("retur_pct"),
             F.round(100 * F.avg((F.col("order_status") == "Pending").cast("int")), 2).alias("pending_pct"),
             F.sum(F.when(F.col("order_status") != "Completed", F.col("net_sales"))).cast("decimal(14,2)")
              .alias("nilai_tidak_terealisasi"))
         .orderBy(F.desc("total_order")))
simpan(kanal, "A4_status_per_kanal.csv")

alasan = (mentah.filter(F.col("order_status") == "Returned").groupBy("return_reason").count()
          .orderBy(F.desc("count")))
simpan(alasan, "A4_alasan_retur.csv")

spark.stop()
