# FRBO@10 (Betello et al.)

Implementation: `experiments/frbo.py`, function `finite_rank_biased_overlap(first, second, p=0.9)`.

For two ordered lists of k unique items:

FRBO@k = sum_{d=1..k} p^(d-1) A_d / sum_{d=1..k} p^(d-1),

with A_d = |first[:d] intersection second[:d]| / d. This equals the truncated RBO sum multiplied by (1-p)/(1-p^k). The implemented normalization follows the authors' code and the case of the paper in which the catalog contains at least 2k items, as in the three datasets with k=10. The observed union of the two lists is not used as the catalog size. The function does not implement the different minimum correction needed for catalogs smaller than 2k.

References: [paper](https://ceur-ws.org/Vol-3802/paper3.pdf), [authors' code](https://github.com/federicosiciliano/finite_rank_biased_rbo/blob/main/frbo.py).

FRBO is a similarity: 1 for identical lists, 0 for disjoint lists. 1-FRBO measures the change. It does not measure relevance or accuracy. RBO_EXT, used elsewhere in this repository, includes the tail term A_k*p^k and is already normalized to 1 for identical rankings; it is a different metric. A saved RBO_EXT value must not be divided by 1-p^k.

Worked example, p=0.9: ABCDEFGHIJ versus ABXDYFZHKL gives FRBO@10 = 0.7384286233618614.

## Pipeline

`experiments/report_frbo.py` recomputes the metric on CPU from the original_top_items and perturbed_top_items columns of the CSVs, without new inference. For each model it checks the 12 conditions and that the user group is identical. It writes per-user CSVs, `aggregate_frbo.csv` and `injection_FRBO10_RBO10.md`, and does not modify the source RBO results.

```bash
python experiments/report_frbo.py --source SOURCE_DIR --output-dir OUTPUT_DIR
```

## Verification

Tests cover identical lists, disjoint lists, symmetry, top weighting, invalid inputs and stability for p close to 1, and compare against the formula on all pairs of short permutations (`experiments/test_frbo.py`). In 800 random comparisons with the authors' code the maximum error was 4.99e-11, due to its rounding to ten decimals.
