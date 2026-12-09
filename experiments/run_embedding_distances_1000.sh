#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 1
run_dir="$1"
mkdir -p "$run_dir"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
python_bin="${PYTHON:-python}"
status=0
for dataset in lastfm1k movielens10m yandex; do
  echo "START $dataset $(date -Is)"
  "$python_bin" experiments/embedding_distances.py \
    --config "config/embedding_distances/$dataset.yml" \
    --max-users 1000 --seed 42 --device cpu \
    --output-dir "$run_dir/$dataset" \
    > "$run_dir/$dataset.log" 2>&1
  result=$?
  echo "$result" > "$run_dir/$dataset.exitcode"
  echo "END $dataset exit=$result $(date -Is)"
  if [ "$result" -ne 0 ]; then status=1; fi
done
echo "$status" > "$run_dir/pipeline.exitcode"
exit "$status"
