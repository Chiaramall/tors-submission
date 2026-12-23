# Perturbations with new catalog items

`catalog_robustness.py` replaces the interactions of one temporal region with new catalog items. For each model and user:

1. Centroid: mean of the embeddings of the distinct items in the full training history.
2. Candidates: all real items of the model, excluding every item in the training history. Padding and mask tokens are excluded. Test positives are not used to choose candidates.
3. Float64 Euclidean distance. Items are ordered by decreasing distance, ties by increasing internal ID. The selection is model-specific and stays fixed across conditions.
4. The new items take the place of the interactions of one region of the input window: the last q positions (recent), q positions starting at floor(L/2) - floor(q/2) (middle) or the first q positions (old). The other interactions keep their position. The new items and their order are the same in the three conditions.
5. Intensities 5/10/20/30%; count floor(a L + 0.5), at least one, at most L−1. With L=20: 1/2/4/6. Length is unchanged. The new block follows decreasing distance, so increasing its size can change the last item.
6. The mask is fixed on the original training history, including removed items. New items remain candidates for recommendation, which keeps the evaluable catalog identical before and after. No new training in the evaluation pipeline.
7. All eligible users with at least 2 training interactions and test positives; for each model, those with a hit in the original top-20 are kept. FRBO@10 with p=0.9, using the normalized finite formula (see `FRBO.md`). The baseline is recomputed on the fixed checkpoint.

## Output

One directory per model, 12 per-user/condition CSVs with original and perturbed rankings, added items, replaced positions (zero-based, repeated in `removed_positions` and `inserted_positions`) and FRBO. `catalog_selection.csv` lists the new items and their distances. Checkpoints are identified by SHA256. Conditions are written atomically and can be resumed in the same directory if parameters and checkpoints are unchanged. `SUCCESS` is written only on completion. Checkpoints without a completed training are reported in `BLOCKED.json`; intermediate or older versions are not used.

`run_catalog_suite.py` evaluates Last.fm, MovieLens and Yandex and updates `status.json`, `aggregate_frbo10.csv` and `FRBO10.md` every 30 seconds. The report remains partial until all 27 cases are complete. Missing trainings are not launched automatically.

```bash
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python experiments/run_catalog_suite.py --output-dir results/catalog_injection
```

Tests: `python -m unittest discover -s experiments -p test_catalog_robustness.py`.
