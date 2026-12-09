#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 1
run_dir="$1"
mkdir -p "$run_dir"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
status=0
for dataset in lastfm1k movielens10m yandex; do
  echo "START $dataset $(date -Is)"
  "${PYTHON:-python}" experiments/centroid_robustness.py \
    --config "config/embedding_distances/$dataset.yml" \
    --output-dir "$run_dir/$dataset" --max-users 1000 --seed 42 \
    --selection farthest --intensities 0.05 0.10 0.20 0.30 \
    --top-k 10 --rbo-p 0.9 --device cuda --inference-batch-size 128 \
    > "$run_dir/$dataset.log" 2>&1
  result=$?
  echo "$result" > "$run_dir/$dataset.exitcode"
  echo "END $dataset exit=$result $(date -Is)"
  if [ "$result" -ne 0 ]; then status=1; fi
done
echo "$status" > "$run_dir/pipeline.exitcode"
exit "$status"
