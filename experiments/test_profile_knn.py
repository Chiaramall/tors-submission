import unittest
import numpy as np
from scipy import sparse
from profile_knn import ProfileKNN,query_matrix,normalize_rows


class KNNTests(unittest.TestCase):
    def setUp(self):
        self.x=sparse.csr_matrix([[1,1,0,0],[1,0,1,0],[0,1,0,1]],dtype=float)
        self.knn=ProfileKNN(self.x,2);self.knn.fit_item(2)

    def test_item_dense_reference_and_swap(self):
        v=normalize_rows(self.x.T).toarray();sim=v@v.T;np.fill_diagonal(sim,0)
        np.testing.assert_allclose(self.knn.item_similarity.toarray(),sim,atol=1e-6)
        a=self.knn.score('ItemKNN',[0],[[0,1]])
        np.testing.assert_array_equal(a,self.knn.score('ItemKNN',[0],[[1,0]]))
        np.testing.assert_allclose(a,np.array([[1,1,0,0]])@sim,atol=1e-6)

    def test_user_query_recomputes_and_excludes_self(self):
        both=self.knn.score('UserKNN',[0],[[0,1]])
        changed=self.knn.score('UserKNN',[0],[[0]])
        self.assertNotEqual(both[0,3],changed[0,3])
        np.testing.assert_allclose(changed,np.array([[1,0,1,0]])/np.sqrt(2),atol=1e-6)
        np.testing.assert_array_equal(both,self.knn.score('UserKNN',[0],[[1,0]]))

    def test_centroid_matches_dense_and_duplicates(self):
        order,d=self.knn.centroid_ranking([0,1,0],[0,1])
        v=self.knn.item_vectors[[0,1]].toarray()
        np.testing.assert_allclose(d,np.linalg.norm(v-v.mean(axis=0),axis=1),atol=1e-6)
        np.testing.assert_array_equal(query_matrix([[0,0,1]],4).toarray(),[[1,1,0,0]])


if __name__=='__main__':unittest.main()
