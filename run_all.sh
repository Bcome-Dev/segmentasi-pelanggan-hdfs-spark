#!/usr/bin/env bash
# Menjalankan seluruh pipeline: HDFS -> Spark -> Spark MLlib -> Evaluasi.
# Pemakaian:
#   ./run_all.sh            # termasuk unggah ke HDFS (langkah 0)
#   SKIP_UPLOAD=1 ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

[ "${SKIP_UPLOAD:-0}" = "1" ] || ./00_upload_hdfs.sh

for s in step1_eksplorasi step2_pembersihan_rfm step3_analisis_spark_sql \
         step4_k_optimal step5_model_final step6_profiling step7_eksperimen_skala; do
  echo; echo "########## $s ##########"
  $PY "$s.py" 2>&1 | grep -vE "WARN |log4j|setLogLevel|NativeCodeLoader" | tee "hasil/log_$s.txt"
done
