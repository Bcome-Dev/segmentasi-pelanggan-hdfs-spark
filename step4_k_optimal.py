"""
LANGKAH 4: TRANSFORMASI FITUR & PENENTUAN K OPTIMAL DENGAN SPARK MLlib
- Transformasi log1p untuk fitur miring (skew > 1), VectorAssembler, StandardScaler
- K-Means (pyspark.ml.clustering.KMeans) untuk K = 2..10
- Evaluasi: WCSS (elbow, termasuk K=1), Silhouette (ClusteringEvaluator),
  dan Calinski-Harabasz (dihitung dari WCSS)
- Dua skenario fitur: A = perilaku transaksi, B = perilaku + demografi
"""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler

from common import (PROC_DIR, HASIL_DIR, SEED, SKENARIO, SKENARIO_UTAMA, get_spark,
                    kolom_log, transform_log, simpan_json, judul)

K_RANGE = range(2, 11)

spark = get_spark("Step4-K-Optimal")
judul("LANGKAH 4: PENENTUAN K OPTIMAL (Spark MLlib K-Means)")

pel = spark.read.parquet(f"{PROC_DIR}/pelanggan_rfm.parquet").cache()
n = pel.count()
print(f"  Pelanggan: {n:,}")

evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="prediction",
                                metricName="silhouette", distanceMeasure="squaredEuclidean")
semua_hasil = []
info_skenario = {}

for nama, fitur in SKENARIO.items():
    judul(f"Skenario {nama}: {fitur}")
    skew, log_cols = kolom_log(pel, fitur)
    for c, s in skew.items():
        print(f"    skewness {c:<26}: {s:7.3f}" + ("  -> log1p" if c in log_cols else ""))

    df = transform_log(pel, fitur, log_cols)
    prep = Pipeline(stages=[
        VectorAssembler(inputCols=[f"{c}_t" for c in fitur], outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
    ]).fit(df)
    X = prep.transform(df).select("features").cache()

    # WCSS untuk K=1 = total jumlah kuadrat (data sudah berpusat di 0).
    tss = X.rdd.map(lambda r: float(r.features.dot(r.features))).sum()
    semua_hasil.append({"skenario": nama, "K": 1, "WCSS": tss, "silhouette": None,
                        "calinski_harabasz": None, "waktu_latih_detik": 0.0})

    print(f"\n    {'K':>3} {'WCSS':>14} {'Silhouette':>11} {'Calinski-H':>11} {'waktu(s)':>9}")
    for k in K_RANGE:
        t0 = time.perf_counter()
        model = KMeans(k=k, seed=SEED, maxIter=100, featuresCol="features").fit(X)
        dt = time.perf_counter() - t0
        wcss = model.summary.trainingCost
        sil = evaluator.evaluate(model.transform(X))
        ch = ((tss - wcss) / (k - 1)) / (wcss / (n - k))
        semua_hasil.append({"skenario": nama, "K": k, "WCSS": wcss, "silhouette": sil,
                            "calinski_harabasz": ch, "waktu_latih_detik": dt})
        print(f"    {k:>3} {wcss:>14,.2f} {sil:>11.4f} {ch:>11,.1f} {dt:>9.2f}")

    info_skenario[nama] = {"fitur": fitur, "skewness": skew, "log1p": log_cols}
    X.unpersist()

hasil = pd.DataFrame(semua_hasil)
hasil.to_csv(HASIL_DIR / "step4_evaluasi_k.csv", index=False)

# Aturan pemilihan K (skenario utama):
#   kandidat = semua K dengan silhouette >= silhouette_maks - TOLERANSI
#   K final  = K terbesar di antara kandidat (segmentasi lebih rinci tanpa
#              mengorbankan kualitas pemisahan secara berarti).
# Dapat ditimpa dengan variabel lingkungan K_FINAL.
TOLERANSI = 0.01
utama = hasil[(hasil.skenario == SKENARIO_UTAMA) & (hasil.K > 1)]
sil_maks = utama.silhouette.max()
k_sil = int(utama.loc[utama.silhouette.idxmax(), "K"])
kandidat = utama[utama.silhouette >= sil_maks - TOLERANSI].K.astype(int).tolist()
k_final = int(os.environ.get("K_FINAL", max(kandidat)))
info = {"skenario_utama": SKENARIO_UTAMA, "k_silhouette_tertinggi": k_sil,
        "toleransi_silhouette": TOLERANSI, "kandidat_k": kandidat, "k_final": k_final,
        "skenario": info_skenario}
simpan_json(info, "step4_k_terpilih.json")

judul("RINGKASAN")
for nama in SKENARIO:
    h = hasil[(hasil.skenario == nama) & (hasil.K > 1)]
    b = h.loc[h.silhouette.idxmax()]
    print(f"  {nama:<22}: silhouette tertinggi {b.silhouette:.4f} pada K={int(b.K)}")
print(f"  Kandidat K (silhouette >= {sil_maks:.4f} - {TOLERANSI}): {kandidat}")
print(f"  K final (skenario {SKENARIO_UTAMA}): {k_final}")

# Grafik
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
warna = {"A_perilaku": "#2a6f97", "B_perilaku_demografi": "#c8553d"}
for nama in SKENARIO:
    h = hasil[hasil.skenario == nama]
    h2 = h[h.K > 1]
    axes[0].plot(h.K, h.WCSS, "o-", color=warna[nama], label=nama)
    axes[1].plot(h2.K, h2.silhouette, "o-", color=warna[nama], label=nama)
    axes[2].plot(h2.K, h2.calinski_harabasz, "o-", color=warna[nama], label=nama)
for ax, t, y in zip(axes, ["Elbow (WCSS)", "Silhouette (MLlib, squared Euclidean)", "Calinski-Harabasz"],
                    ["WCSS", "Silhouette", "CH index"]):
    ax.set_title(t, fontweight="bold"); ax.set_xlabel("Jumlah klaster K"); ax.set_ylabel(y)
    ax.set_xticks(range(1, 11)); ax.grid(alpha=0.3); ax.legend()
for ax in axes[1:]:
    ax.axvline(k_final, color="grey", linestyle="--", linewidth=1)
fig.tight_layout()
fig.savefig(HASIL_DIR / "step4_evaluasi_k.png", dpi=150)
print("\n  -> hasil/step4_evaluasi_k.csv, hasil/step4_evaluasi_k.png, hasil/step4_k_terpilih.json")
spark.stop()
