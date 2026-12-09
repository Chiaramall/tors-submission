import unittest
from collections import Counter
from centroid_robustness import perturb_ranked


class RankedPerturbations(unittest.TestCase):
    def test_injection_stable_move_and_no_duplicates(self):
        seq=[10,20,30,40,50]
        result,selected,count=perturb_ranked(seq,[2,0,4,1,3],'injection',.3,'farthest')
        self.assertEqual(result,[10,30,50,20,40])
        self.assertEqual(selected,[1,3])
        self.assertEqual(count,2)
        self.assertEqual(Counter(seq),Counter(result))
        self.assertEqual(seq,[10,20,30,40,50])

    def test_injection_already_recent_can_be_noop(self):
        seq=[1,2,2,3]
        result,selected,count=perturb_ranked(seq,[0,1,2,3],'injection',.3,'farthest')
        self.assertEqual(result,seq)
        self.assertEqual(selected,[3])
        self.assertEqual(count,1)

    def test_deletion_keeps_chronology(self):
        seq=[10,20,30,40,50]
        result,positions,count=perturb_ranked(seq,[2,0,4,1,3],'delete',.3,'farthest')
        self.assertEqual(result,[10,30,50])
        self.assertEqual(positions,[3,1])
        self.assertEqual(count,2)
        self.assertEqual(seq,[10,20,30,40,50])

    def test_nearest_and_nested_deletion(self):
        seq=list(range(20)); rank=list(reversed(seq))
        a,small,_=perturb_ranked(seq,rank,'delete',.1,'nearest')
        b,large,_=perturb_ranked(seq,rank,'delete',.3,'nearest')
        self.assertTrue(set(small)<=set(large))
        self.assertEqual(a,list(range(18)))

    def test_swaps_are_local_disjoint_and_effective(self):
        seq=list(range(20))
        result,pairs,count=perturb_ranked(seq,list(range(20)),'swap',.3,'farthest')
        self.assertEqual(len(pairs),3)
        self.assertEqual(count,6)
        used=[p for pair in pairs for p in pair]
        self.assertEqual(len(used),len(set(used)))
        self.assertTrue(all(abs(a-b)==1 for a,b in pairs))
        self.assertEqual(Counter(seq),Counter(result))
        self.assertEqual(sum(a!=b for a,b in zip(seq,result)),6)
        self.assertIn(19,pairs[0])

    def test_repeated_items_and_short_sequences(self):
        result,pairs,requested=perturb_ranked([1,1,1],[0,1,2],'swap',.3,'farthest')
        self.assertEqual(pairs,[])
        self.assertEqual(requested,2)
        result,positions,_=perturb_ranked([1,1],[0,1],'delete',.3,'farthest')
        self.assertEqual(result,[1])
        self.assertEqual(positions,[1])
        self.assertEqual(perturb_ranked([1],[0],'swap',.1,'nearest'),([1],[],0))


if __name__=='__main__': unittest.main()

class InjectionDestinations(unittest.TestCase):
    def test_same_selected_block_three_destinations(self):
        seq=[10,20,30,40,50,60]
        rank=[0,2,4,5,1,3]
        expected={'injection_recent':[10,30,50,60,20,40],
                  'injection_middle':[10,30,20,40,50,60],
                  'injection_old':[20,40,10,30,50,60]}
        for kind,value in expected.items():
            result,selected,k=perturb_ranked(seq,rank,kind,.3,'farthest')
            self.assertEqual(result,value)
            self.assertEqual(selected,[1,3]);self.assertEqual(k,2)
            self.assertEqual(Counter(result),Counter(seq))

    def test_all_destinations_repeats_and_short_profiles(self):
        for seq in ([1,2],[1,1,2,3,2],[1]):
            for kind in ['injection_recent','injection_middle','injection_old']:
                result,selected,k=perturb_ranked(seq,list(range(len(seq))),kind,.3,'farthest')
                self.assertEqual(Counter(result),Counter(seq))
                self.assertEqual(len(result),len(seq))
                self.assertEqual(selected,sorted(selected))
