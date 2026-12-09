#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 1
run_dir="$1"
mkdir -p "$run_dir"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
status=0
for dataset in lastfm1k movielens10m yandex; do
 echo "START $dataset $(date -Is)"
 "${PYTHON:-python}" experiments/model_independent_robustness.py \
  --config "config/embedding_distances/$dataset.yml" --output-dir "$run_dir/$dataset" \
  --window 20 --random-repeats 5 --seed 42 --device cuda > "$run_dir/$dataset.log" 2>&1
 result=$?
 echo "$result" > "$run_dir/$dataset.exitcode"
 echo "END $dataset exit=$result $(date -Is)"
 if [ "$result" -ne 0 ]; then status=1; fi
done
echo "$status" > "$run_dir/pipeline.exitcode"
exit "$status"
