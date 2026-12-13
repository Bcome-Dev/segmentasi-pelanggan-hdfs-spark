"""
LANGKAH 6: PROFILING & INTERPRETASI KLASTER (Spark SQL + MLlib ChiSquareTest)
- Statistik per klaster (rata-rata, median) dalam skala asli
- Pemberian nama segmen berbasis aturan yang eksplisit
- Tabulasi silang klaster x customer_segment dan x region + uji Chi-square
- Kategori produk yang paling khas per klaster (lift terhadap rata-rata keseluruhan)
"""

import json

import pandas as pd
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.stat import ChiSquareTest

from common import F, PROC_DIR, HASIL_DIR, get_spark, baca_csv, simpan_json, judul

spark = get_spark("Step6-Profiling")
judul("LANGKAH 6: PROFILING KLASTER")

pk = spark.read.parquet(f"{PROC_DIR}/pelanggan_klaster.parquet").cache()
pk.createOrReplaceTempView("pk")
K = pk.select("cluster").distinct().count()

# 6.1 Statistik per klaster
profil = spark.sql("""
    SELECT cluster,
           COUNT(*) AS jumlah_pelanggan,
           ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS persen_pelanggan,
           ROUND(100 * SUM(monetary) / SUM(SUM(monetary)) OVER (), 2) AS persen_pendapatan,
           ROUND(AVG(recency), 1) AS recency_mean,
           PERCENTILE_APPROX(recency, 0.5) AS recency_median,
           ROUND(AVG(frequency), 2) AS frequency_mean,
           PERCENTILE_APPROX(frequency, 0.5) AS frequency_median,
           ROUND(AVG(monetary), 2) AS monetary_mean,
           ROUND(PERCENTILE_APPROX(monetary, 0.5), 2) AS monetary_median,
           ROUND(AVG(avg_quantity), 2) AS avg_quantity_mean,
           ROUND(100 * AVG(avg_discount_pct), 2) AS discount_pct_mean,
           ROUND(AVG(customer_age), 1) AS age_mean,
           ROUND(AVG(customer_acquisition_cost), 2) AS cac_mean
    FROM pk GROUP BY cluster ORDER BY cluster
""").toPandas()


# 6.2 Nama segmen berbasis aturan (urutan aturan dicatat agar dapat diulang):
#   1) recency rata-rata terendah             -> "Aktif Baru-Baru Ini"
#   2) dari sisa, monetary rata-rata tertinggi -> "Loyal Bernilai Tinggi"
#   3) dari sisa, diskon rata-rata tertinggi   -> "Tidak Aktif - Pembeli Banyak Berdiskon"
#   4) sisanya                                 -> "Tidak Aktif - Bernilai Rendah"
def beri_nama(p):
    if len(p) != 4:
        return {c: f"Klaster {c}" for c in p.cluster}
    sisa = p.copy()
    nama = {}
    for label, kolom, naik in [("Aktif Baru-Baru Ini", "recency_mean", True),
                               ("Loyal Bernilai Tinggi", "monetary_mean", False),
                               ("Tidak Aktif - Pembeli Banyak Berdiskon", "discount_pct_mean", False)]:
        c = sisa.sort_values(kolom, ascending=naik).iloc[0].cluster
        nama[int(c)] = label
        sisa = sisa[sisa.cluster != c]
    nama[int(sisa.iloc[0].cluster)] = "Tidak Aktif - Bernilai Rendah"
    return nama


nama = beri_nama(profil)
profil.insert(1, "segmen", profil.cluster.map(nama))
profil.to_csv(HASIL_DIR / "step6_profil_klaster.csv", index=False)
print(profil.T.to_string(header=False))

nama_df = spark.createDataFrame([(int(k), v) for k, v in nama.items()], ["cluster", "segmen"])
pk = pk.join(nama_df, "cluster")

# 6.3 Tabulasi silang + uji Chi-square (apakah klaster terkait dengan atribut demografi?)
judul("TABULASI SILANG & UJI CHI-SQUARE")
uji = []
for kolom in ["customer_segment", "region", "gender"]:
    ct = (pk.groupBy("segmen").pivot(kolom).count().fillna(0).orderBy("segmen").toPandas()
          .set_index("segmen"))
    persen = (100 * ct.div(ct.sum(axis=1), axis=0)).round(2)
    persen.to_csv(HASIL_DIR / f"step6_crosstab_{kolom}_persen.csv")
    print(f"\n  Klaster x {kolom} (% baris):\n{persen.to_string()}")

    idx = StringIndexer(inputCol=kolom, outputCol=f"{kolom}_idx").fit(pk).transform(pk)
    vec = VectorAssembler(inputCols=[f"{kolom}_idx"], outputCol="x").transform(idx)
    r = ChiSquareTest.test(vec, "x", "cluster").first()
    uji.append({"variabel": kolom, "chi2": float(r.statistics[0]), "df": int(r.degreesOfFreedom[0]),
                "p_value": float(r.pValues[0])})
    print(f"  Chi-square: chi2={uji[-1]['chi2']:.2f}, df={uji[-1]['df']}, p={uji[-1]['p_value']:.4f}")
pd.DataFrame(uji).to_csv(HASIL_DIR / "step6_uji_chisquare.csv", index=False)

# 6.4 Kategori produk khas per klaster (lift pangsa pendapatan vs keseluruhan)
judul("KATEGORI PRODUK KHAS PER KLASTER")
trx = spark.read.parquet(f"{PROC_DIR}/transaksi_bersih.parquet").select("order_id", "customer_id")
items = (baca_csv(spark, "order_items").join(trx, "order_id")
         .join(baca_csv(spark, "product_catalog").select("product_id", "product_category"), "product_id")
         .join(pk.select("customer_id", "segmen"), "customer_id"))
items.createOrReplaceTempView("items")
kat = spark.sql("""
    WITH per_seg AS (
      SELECT segmen, product_category, SUM(net_sales) AS pendapatan FROM items GROUP BY 1, 2),
    pangsa AS (
      SELECT *, pendapatan / SUM(pendapatan) OVER (PARTITION BY segmen) AS pangsa_seg FROM per_seg),
    total AS (
      SELECT product_category, SUM(pendapatan) / (SELECT SUM(pendapatan) FROM per_seg) AS pangsa_total
      FROM per_seg GROUP BY 1)
    SELECT p.segmen, p.product_category,
           ROUND(100 * p.pangsa_seg, 2) AS pangsa_segmen_pct,
           ROUND(100 * t.pangsa_total, 2) AS pangsa_total_pct,
           ROUND(p.pangsa_seg / t.pangsa_total, 3) AS lift,
           RANK() OVER (PARTITION BY p.segmen ORDER BY p.pangsa_seg / t.pangsa_total DESC) AS peringkat
    FROM pangsa p JOIN total t USING (product_category)
""")
kat.toPandas().to_csv(HASIL_DIR / "step6_kategori_per_klaster.csv", index=False)
kat.filter("peringkat <= 3").orderBy("segmen", "peringkat").show(20, truncate=False)

simpan_json({"nama_segmen": nama, "uji_chisquare": uji}, "step6_ringkasan.json")
print("  -> hasil/step6_profil_klaster.csv, step6_crosstab_*.csv, step6_uji_chisquare.csv,"
      " step6_kategori_per_klaster.csv")
spark.stop()
