#!/usr/bin/env bash
# LANGKAH 0: PENYIMPANAN DATA MENTAH KE HDFS
# Menyiapkan direktori HDFS, mengunggah 5 CSV mentah, lalu membuktikan file tersimpan.
# Jalankan setelah container HDFS hidup:  cd hadoop && sudo docker compose up -d
# Screenshot output skrip ini sebagai bukti implementasi HDFS untuk artikel.

set -euo pipefail

ARCHIVE_DIR="${ARCHIVE_DIR:-$HOME/Downloads/archive}"
HDFS_RAW=/proyek_akhir/raw
HDFS_PROC=/proyek_akhir/processed
DOCKER="${DOCKER:-sudo docker}"
NN=bd-namenode

hdfs() { $DOCKER exec -u hadoop "$NN" hdfs "$@"; }

echo "== 0.1 Status cluster HDFS =="
hdfs dfsadmin -report | head -n 20 || true

echo; echo "== 0.2 Membuat direktori HDFS =="
hdfs dfs -mkdir -p "$HDFS_RAW" "$HDFS_PROC"

echo; echo "== 0.3 Mengunggah dataset mentah ke HDFS =="
for f in "$ARCHIVE_DIR"/*.csv; do
  name=$(basename "$f")
  echo "  -> $name"
  $DOCKER cp "$f" "$NN:/tmp/$name"
  hdfs dfs -put -f "/tmp/$name" "$HDFS_RAW/$name"
  $DOCKER exec "$NN" rm -f "/tmp/$name"
done

# Spark dijalankan dari laptop sebagai HADOOP_USER_NAME=hadoop; izin dibuka agar
# anggota kelompok lain juga bisa menulis hasil.
hdfs dfs -chmod -R 777 /proyek_akhir

echo; echo "== 0.4 Bukti: struktur direktori dan ukuran file di HDFS =="
hdfs dfs -ls -R /proyek_akhir
echo
hdfs dfs -du -h "$HDFS_RAW"

echo; echo "== 0.5 Bukti: 3 baris pertama transaksi dibaca langsung dari HDFS =="
hdfs dfs -cat "$HDFS_RAW/ecommerce_sales_customer_analytics_150k.csv" | head -n 3 | cut -c1-200 || true

echo; echo "== 0.6 Kesehatan blok file (fsck) =="
hdfs fsck "$HDFS_RAW" -files -blocks | sed -n '/^Status:/,$p'
