import unittest
from model_independent_robustness import deletion_plan


class SharedDeletionTests(unittest.TestCase):
    def test_endpoints_and_rounding(self):
        seq=list(range(20))
        self.assertEqual(deletion_plan(seq,'early',.1,0,0,42),(list(range(2,20)),[0,1]))
        self.assertEqual(deletion_plan(seq,'recent',.1,0,0,42),(list(range(18)),[18,19]))
        self.assertEqual(len(deletion_plan([1,2],'early',.3,0,0,42)[0]),1)

    def test_random_nested_reproducible(self):
        seq=list(range(20))
        a=deletion_plan(seq,'random',.1,123,0,42)
        self.assertEqual(a,deletion_plan(seq,'random',.1,123,0,42))
        b=deletion_plan(seq,'random',.3,123,0,42)
        self.assertTrue(set(a[1])<=set(b[1]))
        self.assertEqual(len(b[1]),6)
        self.assertEqual(b[0],sorted(b[0]))
        self.assertNotEqual(b[1],deletion_plan(seq,'random',.3,123,1,42)[1])


if __name__=='__main__':unittest.main()
