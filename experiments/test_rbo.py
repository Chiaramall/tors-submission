import unittest
from centroid_robustness import rank_biased_overlap as rbo


class RBOTests(unittest.TestCase):
    def test_identical_disjoint_singleton(self):
        for p in [0.1,0.9,0.99]:
            self.assertAlmostEqual(rbo([1,2,3],[1,2,3],p),1)
            self.assertEqual(rbo([1,2],[3,4],p),0)
            self.assertAlmostEqual(rbo([1],[1],p),1)

    def test_known_values(self):
        self.assertAlmostEqual(rbo([1,2],[2,1],0.9),0.9)
        self.assertAlmostEqual(rbo([1,2],[1,3],0.9),0.55)
        self.assertAlmostEqual(rbo([1,2,3],[1,3,2],0.9),0.955)

    def test_top_weight_and_symmetry(self):
        original=list(range(10))
        top_swap=[1,0]+original[2:]
        bottom_swap=original[:8]+[9,8]
        self.assertLess(rbo(original,top_swap),rbo(original,bottom_swap))
        self.assertAlmostEqual(rbo(original,top_swap),rbo(top_swap,original))
        self.assertLess(rbo(original,top_swap),1)

    def test_invalid_inputs(self):
        for a,b,p in [([],[],.9),([1],[1,2],.9),([1,1],[1,2],.9),([1],[1],1),([1],[1],0),([1],[1],float('nan'))]:
            with self.assertRaises(ValueError): rbo(a,b,p)


if __name__=='__main__': unittest.main()
