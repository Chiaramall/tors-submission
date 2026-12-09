import unittest
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from pairwise_selection import mean_pairwise_scores


class PairwiseTests(unittest.TestCase):
    def test_matches_full_matrix_including_duplicate_vectors(self):
        x=np.array([[0.,0.],[3.,0.],[0.,4.],[3.,0.]])
        expected=cdist(x,x).sum(axis=1)/3
        for matrix in [x,sparse.csr_matrix(x)]:
            np.testing.assert_allclose(mean_pairwise_scores(matrix,[2,0,1,1]),expected[[2,0,1,1]])
    def test_singleton(self):
        np.testing.assert_array_equal(mean_pairwise_scores(np.array([[2.,3.]]),[0]),[0])
    def test_not_distance_to_centroid(self):
        x=np.array([[0.,0.],[3.,0.],[0.,4.]])
        np.testing.assert_allclose(mean_pairwise_scores(x,[0,1,2]),[3.5,4,4.5])
        self.assertFalse(np.allclose(mean_pairwise_scores(x,[0,1,2]),np.linalg.norm(x-x.mean(axis=0),axis=1)))


if __name__=='__main__':unittest.main()
