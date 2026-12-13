"""
LANGKAH 1: MEMBACA DATA DARI HDFS & EKSPLORASI/VALIDASI DENGAN SPARK
- Membaca 5 CSV mentah dari HDFS
- Memeriksa skema (tipe data), jumlah baris/kolom, data kosong, duplikasi
- Memvalidasi kunci relasi antar tabel dan data tidak valid
"""

from common import F, RAW_DIR, FILES, get_spark, baca_csv, simpan_json, judul

spark = get_spark("Step1-Eksplorasi")
judul(f"LANGKAH 1: EKSPLORASI & VALIDASI DATA (sumber: {RAW_DIR})")

ringkasan = {}
dfs = {}
for nama in FILES:
    df = baca_csv(spark, nama)
    dfs[nama] = df
    n = df.count()
    n_dup = n - df.dropDuplicates().count()
    nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first().asDict()
    nulls = {k: v for k, v in nulls.items() if v}
    ringkasan[nama] = {"baris": n, "kolom": len(df.columns), "duplikat": n_dup, "null": nulls}

    print(f"\n--- {FILES[nama]} ---")
    print(f"  Baris: {n:,} | Kolom: {len(df.columns)} | Duplikat baris: {n_dup}")
    print("  Kolom kosong: " + (", ".join(f"{k}={v:,}" for k, v in nulls.items()) or "tidak ada"))

judul("SKEMA TABEL TRANSAKSI (tipe data hasil inferensi Spark)")
dfs["transaksi"].printSchema()

trx, cm = dfs["transaksi"], dfs["customer_master"]
oi, pc = dfs["order_items"], dfs["product_catalog"]
trx.createOrReplaceTempView("transaksi")
cm.createOrReplaceTempView("customer_master")
oi.createOrReplaceTempView("order_items")
pc.createOrReplaceTempView("product_catalog")

judul("VALIDASI KUNCI RELASI ANTAR TABEL (Spark SQL)")
relasi = spark.sql("""
    SELECT
      (SELECT COUNT(*) FROM transaksi)                                   AS baris_transaksi,
      (SELECT COUNT(DISTINCT order_id) FROM transaksi)                   AS order_unik,
      (SELECT COUNT(DISTINCT customer_id) FROM transaksi)                AS pelanggan_bertransaksi,
      (SELECT COUNT(DISTINCT customer_id) FROM customer_master)          AS pelanggan_master,
      (SELECT COUNT(DISTINCT t.customer_id) FROM transaksi t
         LEFT ANTI JOIN customer_master c ON t.customer_id = c.customer_id) AS cust_trx_tanpa_master,
      (SELECT COUNT(*) FROM customer_master c
         LEFT ANTI JOIN (SELECT DISTINCT customer_id FROM transaksi) t
         ON c.customer_id = t.customer_id)                               AS cust_master_tanpa_trx,
      (SELECT COUNT(DISTINCT order_id) FROM order_items i
         LEFT ANTI JOIN transaksi t ON i.order_id = t.order_id)          AS order_item_tanpa_header,
      (SELECT COUNT(*) FROM order_items i
         LEFT ANTI JOIN product_catalog p ON i.product_id = p.product_id) AS item_tanpa_produk,
      (SELECT MIN(order_date) FROM transaksi)                            AS tanggal_awal,
      (SELECT MAX(order_date) FROM transaksi)                            AS tanggal_akhir
""").first().asDict()
for k, v in relasi.items():
    print(f"  {k:<28}: {v:,}" if isinstance(v, int) else f"  {k:<28}: {v}")
ringkasan["relasi"] = relasi

judul("PEMERIKSAAN DATA TIDAK VALID")
status = trx.groupBy("order_status").count().orderBy(F.desc("count"))
status.show()
ringkasan["order_status"] = {r["order_status"]: r["count"] for r in status.collect()}

invalid = trx.select(
    F.sum((F.col("net_sales") <= 0).cast("int")).alias("net_sales_<=0"),
    F.sum((F.col("quantity") <= 0).cast("int")).alias("quantity_<=0"),
    F.sum((F.col("discount_amount") < 0).cast("int")).alias("diskon_negatif"),
    F.sum((F.abs(F.col("gross_sales") - F.col("discount_amount") + F.col("tax_amount")
                 + F.col("shipping_cost") - F.col("net_sales")) > 0.01).cast("int")).alias("net_sales_tidak_konsisten"),
    F.sum((~F.col("customer_age").between(15, 100)).cast("int")).alias("usia_di_luar_15_100"),
).first().asDict()
for k, v in invalid.items():
    print(f"  {k:<28}: {v:,}")
ringkasan["data_tidak_valid"] = invalid
print("\n  Catatan: pesanan Cancelled/Returned/Pending bukan pendapatan riil -> difilter di Langkah 2.")

simpan_json(ringkasan, "step1_ringkasan_data.json")
print("\n  Ringkasan disimpan ke hasil/step1_ringkasan_data.json")
spark.stop()
