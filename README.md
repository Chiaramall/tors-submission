# Regulating Self-Attention with Low-Rank Latent Projections for Effective and Robust Sequential Recommendation

Chiara Mallamaci, Vito Walter Anelli, Craig Macdonald, Tommaso Di Noia

SASRecMLA brings Multi-Head Latent Attention into SASRec: the full-rank Query and
Key-Value projections are replaced by low-rank latent projections, with Keys and Values
reconstructed from a shared latent state. This repository contains the model, its
transfer to gSASRec, the training and evaluation under sampled (P1) and full-catalogue
(P2) ranking, and the temporal robustness study (P3). SASRecMLA is compared with nine
sequential recommenders (SASRec, BERT4Rec, gSASRec, GRU4Rec, LightSANs, DuoRec, CL4SRec, eSASRec,
BSARec) on Last.fm-1K, MovieLens-10M and Yandex.

The code is built on the [WarpRec](https://github.com/sisinflab/warprec) framework,
included in `warprec/` under its MIT license (`warprec/LICENSE`).

## Layout

| Path | Content |
| --- | --- |
| `warprec/` | WarpRec framework, including DuoRec, CL4SRec, eSASRec and BSARec |
| `custom_models/` | SASRecMLA and the other model implementations used here |
| `preprocessing/` | Dataset preparation |
| `config/` | Training and evaluation configurations: `p1/`, `p2/`, and `baselines/` and `sasrec_mla/` for the robustness study |
| `experiments/` | Training, evaluation, perturbations, metrics, tables and unit tests |

## Paper and code

| Paper | Code |
| --- | --- |
| SASRecMLA architecture and training objective (Section 3) | `custom_models/sasrec_mla.py` |
| Accuracy and popularity bias, P1 (Table 2) | `config/p1/`, `experiments/train_early_stopping.py`, `experiments/original_evaluation.py` |
| Full-catalogue ranking, P2 (Table 3) | `config/p2/`, same scripts |
| gSASRec+MLA (Table 4) | `custom_models/gsasrec_mla.py`, `config/p1/` |
| Item sampling (Section 4.2) | `preprocessing/sample_items.py` |
| Perturbation protocol (Section 9.1) | `experiments/catalog_robustness.py`, `experiments/README_catalog_robustness.md` |
| FRBO@10 (Section 9.1) | `experiments/frbo.py`, `experiments/FRBO.md` |
| Stability and effectiveness under perturbation (Table 10) | `experiments/report_catalog_ndcg.py`, `experiments/build_main_table_with_mla.py` |
| Examples of ranking changes (Table 11) | `experiments/catalog_metadata.py`, `experiments/search_catalog_examples.py`, `experiments/report_catalog_examples.py` |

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
| Last.fm-1K | `data/lastfm1k/userid-timestamp-artid-artname-traid-traname.tsv` |
| Yandex | `data/yandex/user_events` |
| MovieLens-10M | `data/movielens10m/ratings.dat`, `data/movielens10m/movies.dat` |

Last.fm-1K and Yandex are first converted into an interaction log with columns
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

The split is a per-user temporal holdout with test ratio 0.1. P1 and P2 also hold out
10% of the remaining interactions for validation. P2 uses the complete catalogues of
Last.fm-1K (`user_events1k.csv`) and Yandex (`user_events.csv`), without item sampling.

## Training and evaluation under P1 and P2

Training stops when nDCG@10 on the validation split does not improve: at most 300 epochs,
patience 20 and grace period 50 in P1; at most 10 epochs, patience 2 and grace period 3 in
P2. The checkpoint with the best validation score is evaluated on the test split.

```bash
# P1: sampled ranking, 100 negatives per positive item
python experiments/train_early_stopping.py --config config/p1/lastfm1k.yml \
    --model SASRECMLA --output-dir results/p1/training/lastfm1k/SASRECMLA
python experiments/original_evaluation.py --config config/p1/lastfm1k.yml \
    --dataset-name lastfm1k --models SASRECMLA --device cuda --strict-load \
    --strategy sampled --num-negatives 100 --output-dir results/p1/evaluation

# P2: full-catalogue ranking
python experiments/train_early_stopping.py --config config/p2/lastfm1k.yml \
    --model SASRECMLA --output-dir results/p2/training/lastfm1k/SASRECMLA
python experiments/original_evaluation.py --config config/p2/lastfm1k.yml \
    --dataset-name lastfm1k --models SASRECMLA --device cuda --strict-load \
    --output-dir results/p2/evaluation
```

Repeat for every model and dataset. gSASRec+MLA is the model `gSASRecMLA` of `config/p1/`.

## Training for the robustness study

Models are trained for 50 epochs on all non-test interactions. The trainer uses seed 42,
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

## Examples of ranking changes

```bash
python experiments/catalog_metadata.py          # titles, genres and artists of the items
python experiments/search_catalog_examples.py   # candidate users
python experiments/report_catalog_examples.py   # table
```

## Tests

```bash
python -m pytest experiments
```

## License

The code is released under the MIT license (`LICENSE`). WarpRec is distributed under its own
MIT license (`warprec/LICENSE`).
