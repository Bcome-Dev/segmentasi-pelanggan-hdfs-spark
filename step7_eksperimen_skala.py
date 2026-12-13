"""
LANGKAH 7: EKSPERIMEN SKALA DATA & WAKTU PEMROSESAN
Rancangan eksperimen:
  - Faktor skala data : 0.25, 0.5, 1, 2, 4 (x data asli)
      < 1 : sampel pelanggan (hash customer_id, seluruh transaksi pelanggan terpilih ikut)
      > 1 : replikasi sintetis dataset (customer_id & order_id diberi sufiks) KHUSUS untuk
            menguji waktu proses; tidak dipakai untuk interpretasi segmen.
  - Jumlah core Spark  : local[1], local[2], local[4]
  - Diulang REPS kali (default 3); dilaporkan median.
Yang diukur:
  t_olah  : baca CSV dari HDFS + pembersihan + agregasi RFM + join (sampai materialisasi)
  t_mllib : pelatihan Pipeline (VectorAssembler + StandardScaler + KMeans, K final)
  silhouette pada setiap skala (kualitas klaster harus stabil).
"""

import json
import os
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler

from common import (F, HASIL_DIR, SEED, SKENARIO, SKENARIO_UTAMA, get_spark, baca_csv,
                    kolom_log, transform_log, judul)

SKALA = [0.25, 0.5, 1, 2, 4]
MASTERS = os.environ.get("MASTERS", "local[1],local[2],local[4]").split(",")
REPS = int(os.environ.get("REPS", "3"))
K = json.load(open(HASIL_DIR / "step4_k_terpilih.json"))["k_final"]
fitur = SKENARIO[SKENARIO_UTAMA]


def siapkan_data(spark, skala):
    trx = baca_csv(spark, "transaksi")
    cm = baca_csv(spark, "customer_master")
    if skala < 1:
        pilih = (F.abs(F.hash("customer_id")) % 10000) < int(skala * 10000)
        trx, cm = trx.filter(pilih), cm.filter(pilih)
    elif skala > 1:
        trx = trx.withColumn("r", F.explode(F.sequence(F.lit(0), F.lit(int(skala) - 1))))
        cm = cm.withColumn("r", F.explode(F.sequence(F.lit(0), F.lit(int(skala) - 1))))
        trx = (trx.withColumn("customer_id", F.concat_ws("_r", "customer_id", "r"))
                  .withColumn("order_id", F.concat_ws("_r", "order_id", "r")).drop("r"))
        cm = cm.withColumn("customer_id", F.concat_ws("_r", "customer_id", "r")).drop("r")

    trx = (trx.dropDuplicates(["order_id"])
              .dropna(subset=["order_id", "customer_id", "order_date", "net_sales", "quantity"])
              .filter((F.col("net_sales") > 0) & (F.col("quantity") > 0) & (F.col("gross_sales") > 0)
                      & (F.col("order_status") == "Completed"))
              .withColumn("discount_pct", F.col("discount_amount") / F.col("gross_sales")))
    max_date = F.lit("2025-12-31").cast("date")
    rfm = (trx.groupBy("customer_id").agg(
               F.max("order_date").alias("last"), F.countDistinct("order_id").alias("frequency"),
               F.sum("net_sales").alias("monetary"), F.avg("quantity").alias("avg_quantity"),
               F.avg("discount_pct").alias("avg_discount_pct"))
           .withColumn("recency", F.datediff(max_date, F.col("last"))).drop("last"))
    return rfm.join(cm.select("customer_id", "customer_age", "customer_acquisition_cost"), "customer_id")


hasil = []
for master in MASTERS:
    spark = get_spark("Step7-Eksperimen-Skala", master=master)
    judul(f"EKSPERIMEN: {master} (core={spark.sparkContext.defaultParallelism})")
    evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette",
                                    distanceMeasure="squaredEuclidean")
    siapkan_data(spark, 0.25).count()  # pemanasan JVM, tidak dicatat

    for skala in SKALA:
        t_olah, t_ml, sil, n, iterasi = [], [], None, None, None
        for rep in range(REPS):
            t0 = time.perf_counter()
            pel = siapkan_data(spark, skala).cache()
            n = pel.count()
            t_olah.append(time.perf_counter() - t0)

            _, log_cols = kolom_log(pel, fitur)
            df = transform_log(pel, fitur, log_cols)
            pipe = Pipeline(stages=[
                VectorAssembler(inputCols=[f"{c}_t" for c in fitur], outputCol="raw"),
                StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True),
                KMeans(k=K, seed=SEED, maxIter=100)])
            t0 = time.perf_counter()
            model = pipe.fit(df)
            t_ml.append(time.perf_counter() - t0)
            if rep == 0:
                sil = evaluator.evaluate(model.transform(df))
                iterasi = model.stages[-1].summary.numIter
            pel.unpersist()

        baris = {"master": master, "skala": skala, "pelanggan": n,
                 "t_olah_median": statistics.median(t_olah), "t_mllib_median": statistics.median(t_ml),
                 "t_total_median": statistics.median([a + b for a, b in zip(t_olah, t_ml)]),
                 "silhouette": sil, "iterasi_kmeans": iterasi,
                 "t_mllib_per_iterasi": statistics.median(t_ml) / iterasi, "t_olah_semua": t_olah, "t_mllib_semua": t_ml}
        hasil.append(baris)
        print(f"  skala={skala:<5} pelanggan={n:>7,}  olah={baris['t_olah_median']:6.2f}s  "
              f"mllib={baris['t_mllib_median']:6.2f}s ({iterasi} iterasi)  silhouette={sil:.4f}")
    spark.stop()

df = pd.DataFrame(hasil)
df.to_csv(HASIL_DIR / "step7_eksperimen_skala.csv", index=False)

# Speedup relatif terhadap 1 core pada skala yang sama
base = df[df.master == MASTERS[0]].set_index("skala")["t_total_median"]
df["speedup_vs_1core"] = df.apply(lambda r: base[r.skala] / r.t_total_median, axis=1)
df.to_csv(HASIL_DIR / "step7_eksperimen_skala.csv", index=False)

judul("RINGKASAN (median detik)")
print(df.pivot(index="skala", columns="master", values="t_total_median").round(2).to_string())
print("\n  Speedup terhadap 1 core:")
print(df.pivot(index="skala", columns="master", values="speedup_vs_1core").round(2).to_string())
print("\n  Waktu latih K-Means per iterasi (detik):")
print(df.pivot(index="skala", columns="master", values="t_mllib_per_iterasi").round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
for m in MASTERS:
    d = df[df.master == m]
    axes[0].plot(d.skala, d.t_olah_median, "o-", label=m)
    axes[1].plot(d.skala, d.t_mllib_per_iterasi, "o-", label=m)
    axes[2].plot(d.skala, d.speedup_vs_1core, "o-", label=m)
for ax, t, y in zip(axes, ["Waktu baca + olah (Spark)", "Waktu latih K-Means per iterasi (MLlib)",
                           "Speedup terhadap 1 core"], ["detik", "detik", "x"]):
    ax.set_title(t, fontweight="bold"); ax.set_xlabel("Skala data (x data asli)"); ax.set_ylabel(y)
    ax.set_xscale("log", base=2); ax.set_xticks(SKALA); ax.set_xticklabels([str(s) for s in SKALA])
    ax.grid(alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(HASIL_DIR / "step7_eksperimen_skala.png", dpi=150)
print("\n  -> hasil/step7_eksperimen_skala.csv, hasil/step7_eksperimen_skala.png")
