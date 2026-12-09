#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 1
root="$1"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p "$root/knn"
for dataset in lastfm1k movielens10m yandex; do
 echo "START $dataset $(date -Is)"
 "${PYTHON:-python}" experiments/knn_robustness.py \
  --config "config/embedding_distances/$dataset.yml" --output-dir "$root/knn/$dataset" \
  --k 100 --max-users 1000 > "$root/knn/$dataset.log" 2>&1
 result=$?
 echo "$result" > "$root/knn/$dataset.exitcode"
 echo "END $dataset exit=$result $(date -Is)"
 if [ "$result" -ne 0 ]; then exit "$result"; fi
 "${PYTHON:-python}" experiments/report_ablation_knn.py --run-dir "$root" --dataset "$dataset" --family knn || exit 1
done
echo 0 > "$root/knn/pipeline.exitcode"
