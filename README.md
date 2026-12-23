# Robustness of sequential recommenders: SASRec-MLA and baselines

Code and configurations for the robustness study of SASRec with
Multi-head Latent Attention (SASRecMLA) against nine sequential baselines
(SASRec, BERT4Rec, gSASRec, GRU4Rec, LightSANs, DuoRec, CL4SRec, eSASRec, BSARec)
on LastFM-1K, MovieLens 10M and Yandex Music.

The code is built on the WarpRec framework (`warprec/`).

## Layout

| Path | Content |
| --- | --- |
| `warprec/` | WarpRec framework, including DuoRec, CL4SRec, eSASRec and BSARec |
| `custom_models/` | SASRecMLA and the other model implementations used here |
| `preprocessing/` | Dataset preparation |
| `config/` | Training and evaluation configurations, job manifests |
| `experiments/` | Training, perturbations, metrics, significance tests, reports and unit tests |

## Environment

Python 3.12 with PyTorch 2.7.0 (CUDA 12.6); the experiments ran on an NVIDIA RTX A6000.

```bash
conda env create -f environment.yml   # or: pip install -r requirements.txt
conda activate warprec
export PYTHONPATH=.:experiments
```

All commands are run from the repository root.

## Data

The datasets are not redistributed. Obtain them from their providers and place them under `data/`.

Place the original files as follows:

| Dataset | Files |
| --- | --- |
| LastFM-1K | `data/lastfm1k/userid-timestamp-artid-artname-traid-traname.tsv` |
| Yandex Music | `data/yandex/user_events` |
| MovieLens 10M | `data/movielens10m/ratings.dat`, `data/movielens10m/movies.dat` |

LastFM-1K and Yandex are first converted into an interaction log with columns
`user_id,item_id,rating,timestamp`. 30,000 items are then sampled with probability
proportional to their frequency (seed 27):

```bash
python preprocessing/convert_lastfm1k.py
python preprocessing/convert_yandex.py
python preprocessing/sample_items.py --reindex \
    --input data/lastfm1k/user_events1k.csv --output data/lastfm1k/user_events_30000.csv
python preprocessing/sample_items.py \
    --input data/yandex/user_events.csv --output data/yandex/user_events_30000.csv
python preprocessing/build_movielens.py
```

The split is a temporal holdout with test ratio 0.1.

## Training

Epochs and batch sizes are set in the training configurations. The trainer uses seed 42,
clips the gradient norm to 1 and applies no early stopping. Outputs are written under `results/`.

```bash
mkdir -p results

# baselines
python experiments/train_baseline_budget.py \
    --config config/baselines/lastfm1k_train.yml --model SASRec \
    --output-dir results/baselines/training/lastfm1k/SASRec

# SASRecMLA
python experiments/train_baseline_budget.py \
    --config config/sasrec_mla/lastfm1k_train.yml --model SASRECMLA \
    --output-dir results/mla_robustness/training/lastfm1k/SASRECMLA
```

Repeat for every model and dataset (`lastfm1k`, `movielens10m`, `yandex`). Training
resumes from the last complete epoch.

## Catalog-injection robustness (FRBO@10 and nDCG@10)

Items far from the centroid of the user's training profile are drawn from the catalog
and replace the first (old), central (middle) or last (recent) interactions of the
sequence (5, 10, 20 and 30%).
FRBO@10 uses p = 0.9. Each model is evaluated on the users with at least one relevant
item in its own original top-20, so cohorts differ between models and nDCG values are
not computed on a common user set.

```bash
# baselines, all datasets
python experiments/run_catalog_suite.py --output-dir results/catalog_injection

# SASRecMLA, one dataset at a time
python experiments/catalog_robustness.py \
    --config config/sasrec_mla/lastfm1k_eval.yml \
    --output-dir results/mla_robustness/catalog/lastfm1k

# nDCG@10 at 5% and 30%
python experiments/report_catalog_ndcg.py
python experiments/report_catalog_ndcg.py --datasets yandex --models baselines \
    --output-dir results/mla_robustness/ndcg_yandex_baselines
for d in lastfm1k movielens10m yandex; do
    python experiments/report_catalog_ndcg.py --datasets $d --models SASRECMLA \
        --source results/mla_robustness/catalog --output-dir results/mla_robustness/ndcg_$d
done

# main table
python experiments/build_main_table_with_mla.py
```

## Other analyses

| Analysis | Entry point |
| --- | --- |
| Centroid-guided deletion and adjacent swaps | `centroid_robustness.py` |
| Random, early and recent deletion | `model_independent_robustness.py` |
| Item and user KNN | `knn_robustness.py` |
| Pairwise-distance selection | `run_pairwise_suite.py` |
| Embedding distances | `embedding_distances.py` |
| SASRec ablation | `run_sasrec_ablation.py`, `config/sasrec_ablation/` |
| Paired t-tests with Holm correction | `paired_significance.py` |
| Qualitative examples | `qualitative_*.py` |

The centroid, model-independent, KNN, pairwise and embedding analyses use
`config/embedding_distances/`, which loads the baseline checkpoints produced by the
training step above.

The SASRec ablation (training and centroid-guided robustness) and the pairwise-distance
selection run from the job lists in `config/manifests/`. Reports are written next to
the copy of the manifest, so copy it into the run directory first:

```bash
mkdir -p results/robustness/ablation_knn
cp config/manifests/sasrec_ablation.json results/robustness/ablation_knn/manifest.json
python experiments/run_sasrec_ablation.py --manifest results/robustness/ablation_knn/manifest.json
```

The pairwise-distance selection compares its baselines with earlier runs, so execute it
after the centroid-guided analysis, KNN and the SASRec ablation:

```bash
bash experiments/run_centroid_robustness_1000.sh results/robustness/centroid_farthest_rbo
bash experiments/run_knn_robustness.sh results/robustness/ablation_knn

mkdir -p results/robustness/pairwise
cp config/manifests/pairwise.json results/robustness/pairwise/manifest.json
python experiments/run_pairwise_suite.py --manifest results/robustness/pairwise/manifest.json
```

## Tests

```bash
python -m pytest experiments
```
