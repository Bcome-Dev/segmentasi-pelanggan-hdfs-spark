"""
LANGKAH 5: MODEL K-MEANS FINAL (Spark MLlib), UJI STABILITAS & VISUALISASI PCA
- Melatih Pipeline (log1p -> VectorAssembler -> StandardScaler -> KMeans) dengan K final
- Uji stabilitas: K-Means diulang dengan 5 seed berbeda
- PCA 2 komponen (pyspark.ml.feature.PCA) untuk visualisasi
- Menyimpan model dan hasil klaster ke HDFS
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array

from common import (F, PROC_DIR, HASIL_DIR, SEED, SKENARIO, SKENARIO_UTAMA, get_spark,
                    kolom_log, transform_log, simpan_json, judul)

info = json.load(open(HASIL_DIR / "step4_k_terpilih.json"))
K = info["k_final"]
fitur = SKENARIO[SKENARIO_UTAMA]

spark = get_spark("Step5-Model-Final")
judul(f"LANGKAH 5: MODEL K-MEANS FINAL (K={K}, fitur={fitur})")

pel = spark.read.parquet(f"{PROC_DIR}/pelanggan_rfm.parquet")
_, log_cols = kolom_log(pel, fitur)
df = transform_log(pel, fitur, log_cols).cache()
print(f"  Fitur dengan log1p: {log_cols}")


def pipeline(seed):
    return Pipeline(stages=[
        VectorAssembler(inputCols=[f"{c}_t" for c in fitur], outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
        KMeans(k=K, seed=seed, maxIter=100, featuresCol="features", predictionCol="cluster"),
    ])


evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="cluster",
                                metricName="silhouette", distanceMeasure="squaredEuclidean")

# 5.1 Model final
model = pipeline(SEED).fit(df)
pred = model.transform(df).cache()
sil = evaluator.evaluate(pred)
kmeans = model.stages[-1]
print(f"  Silhouette model final: {sil:.4f} | WCSS: {kmeans.summary.trainingCost:,.2f} "
      f"| iterasi: {kmeans.summary.numIter}")

ukuran = pred.groupBy("cluster").count().orderBy("cluster").toPandas()
ukuran["persen"] = (100 * ukuran["count"] / ukuran["count"].sum()).round(2)
print("\n  Jumlah anggota per klaster:")
print(ukuran.to_string(index=False))

pusat = pd.DataFrame([list(c) for c in kmeans.clusterCenters()], columns=fitur).round(3)
pusat.index.name = "cluster"
pusat.to_csv(HASIL_DIR / "step5_centroid_terstandar.csv")
print("\n  Centroid (skala terstandar, z-score):")
print(pusat.to_string())

# 5.2 Uji stabilitas terhadap inisialisasi
judul("UJI STABILITAS (5 seed berbeda)")
stabil = []
for s in [1, 7, 42, 123, 2026]:
    m = pipeline(s).fit(df)
    p = m.transform(df)
    sizes = sorted([r["count"] for r in p.groupBy("cluster").count().collect()], reverse=True)
    stabil.append({"seed": s, "silhouette": evaluator.evaluate(p),
                   "WCSS": m.stages[-1].summary.trainingCost, "ukuran_klaster": sizes})
    print(f"  seed={s:<5} silhouette={stabil[-1]['silhouette']:.4f} "
          f"WCSS={stabil[-1]['WCSS']:,.2f} ukuran={sizes}")
pd.DataFrame(stabil).to_csv(HASIL_DIR / "step5_stabilitas_seed.csv", index=False)

# 5.3 PCA untuk visualisasi
pca = PCA(k=2, inputCol="features", outputCol="pca").fit(pred)
ev = pca.explainedVariance.toArray()
print(f"\n  PCA: PC1={ev[0]:.2%}, PC2={ev[1]:.2%}, total={ev.sum():.2%}")
loading = pd.DataFrame(pca.pc.toArray(), index=fitur, columns=["PC1", "PC2"]).round(3)
loading.to_csv(HASIL_DIR / "step5_pca_loading.csv")
print("  Loading PCA:\n" + loading.to_string())

pts = (pca.transform(pred)
       .select("cluster", "recency", "monetary", vector_to_array("pca").alias("v"))
       .select("cluster", "recency", "monetary", F.col("v")[0].alias("pc1"), F.col("v")[1].alias("pc2"))
       .toPandas())
pc_pusat = pusat.values @ pca.pc.toArray()

warna = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#7f7f7f",
         "#bcbd22", "#17becf"]
# Klaster besar digambar lebih dulu agar klaster kecil tidak tertutup.
urutan = pts.cluster.value_counts().index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
for c in urutan:
    s = pts[pts.cluster == c]
    lbl = f"Klaster {c} (n={len(s):,})"
    axes[0].scatter(s.pc1, s.pc2, s=5, alpha=0.4, color=warna[c], label=lbl)
    axes[1].scatter(s.recency, s.monetary, s=5, alpha=0.4, color=warna[c], label=lbl)
axes[0].scatter(pc_pusat[:, 0], pc_pusat[:, 1], marker="X", s=200, c="black", edgecolors="white",
                linewidths=1.5, label="Centroid")
axes[0].set_xlabel(f"PC1 ({ev[0]:.1%} variansi)")
axes[0].set_ylabel(f"PC2 ({ev[1]:.1%} variansi)")
axes[0].set_title(f"Ruang PCA 2D (total {ev.sum():.1%} variansi)", fontweight="bold")
axes[1].set_xlabel("Recency (hari sejak transaksi terakhir)")
axes[1].set_ylabel("Monetary (total net sales, USD)")
axes[1].set_title("Recency vs Monetary (skala asli)", fontweight="bold")
for ax in axes:
    leg = ax.legend(fontsize=9)
    for h in leg.legend_handles[:-1] if ax is axes[0] else leg.legend_handles:
        h.set_sizes([40])
        h.set_alpha(1)
    ax.grid(alpha=0.3)
fig.suptitle(f"Klaster K-Means Spark MLlib (K={K})", fontweight="bold", fontsize=14)
fig.tight_layout()
fig.savefig(HASIL_DIR / "step5_pca_klaster.png", dpi=150)
plt.close(fig)

# 5.4 Simpan model dan hasil
model.write().overwrite().save(f"{PROC_DIR}/model_kmeans_k{K}")
keluar = pred.select("customer_id", "cluster", *fitur, "customer_age", "gender", "customer_segment",
                     "region", "customer_state", "customer_acquisition_cost")
keluar.write.mode("overwrite").parquet(f"{PROC_DIR}/pelanggan_klaster.parquet")

simpan_json({"K": K, "fitur": fitur, "log1p": log_cols, "silhouette": sil,
             "WCSS": kmeans.summary.trainingCost, "iterasi": kmeans.summary.numIter,
             "pca_explained_variance": ev.tolist(),
             "ukuran_klaster": dict(zip(ukuran.cluster.astype(str), ukuran["count"].astype(int)))},
            "step5_model_final.json")

print(f"\n  Model disimpan ke HDFS : {PROC_DIR}/model_kmeans_k{K}")
print(f"  Hasil klaster ke HDFS  : {PROC_DIR}/pelanggan_klaster.parquet")
print("  -> hasil/step5_pca_klaster.png, step5_centroid_terstandar.csv, step5_stabilitas_seed.csv,"
      " step5_pca_loading.csv, step5_model_final.json")
spark.stop()
