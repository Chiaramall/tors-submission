"""Exact mean item-to-other-item distances for requested profile candidates."""
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist


def mean_pairwise_scores(vectors,candidate_indices):
    """Full profile contains distinct item IDs, not necessarily distinct vectors.

    Only candidate rows are computed; each row still compares with ALL other
    profile items. This equals the corresponding full pairwise matrix row mean.
    """
    indices=np.asarray(candidate_indices,dtype=int)
    n=vectors.shape[0]
    if n<1 or np.any(indices<0) or np.any(indices>=n):raise ValueError('Invalid profile/index')
    if n==1:return np.zeros(len(indices))
    if sparse.issparse(vectors):
        vectors=vectors.astype(np.float64).tocsr();q=vectors[indices]
        norms=np.asarray(vectors.multiply(vectors).sum(axis=1)).ravel()
        d=np.sqrt(np.maximum(0,norms[indices,None]+norms[None,:]-2*(q@vectors.T).toarray()))
    else:
        vectors=np.asarray(vectors,dtype=np.float64)
        d=cdist(vectors[indices],vectors,metric='euclidean')
    d[np.arange(len(indices)),indices]=0
    return d.sum(axis=1)/(n-1)
