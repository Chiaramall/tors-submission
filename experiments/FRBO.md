# FRBO@10 (Betello et al.)

Implementation: `experiments/frbo.py`, function `finite_rank_biased_overlap(first, second, p=0.9)`.

For two ordered lists of k unique items:

FRBO@k = sum_{d=1..k} p^(d-1) A_d / sum_{d=1..k} p^(d-1),

with A_d = |first[:d] intersection second[:d]| / d. This equals the truncated RBO sum multiplied by (1-p)/(1-p^k). The implemented normalization follows the authors' code and the case of the paper in which the catalog contains at least 2k items, as in the three datasets with k=10. The observed union of the two lists is not used as the catalog size. The function does not implement the different minimum correction needed for catalogs smaller than 2k.

References: [paper](https://ceur-ws.org/Vol-3802/paper3.pdf), [authors' code](https://github.com/federicosiciliano/finite_rank_biased_rbo/blob/main/frbo.py).

FRBO is a similarity: 1 for identical lists, 0 for disjoint lists. 1-FRBO measures the change. It does not measure relevance or accuracy.

Worked example, p=0.9: ABCDEFGHIJ versus ABXDYFZHKL gives FRBO@10 = 0.7384286233618614.

## Verification

Tests cover identical lists, disjoint lists, symmetry, top weighting, invalid inputs and stability for p close to 1, and compare against the formula on all pairs of short permutations (`experiments/test_frbo.py`). In 800 random comparisons with the authors' code the maximum error was 4.99e-11, due to its rounding to ten decimals.
