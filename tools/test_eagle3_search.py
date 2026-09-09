import unittest
from tools.eagle3_search import configurations,validate_config,longest_match,choose_config
from tools.summarize_eagle3_search import price
from tools.eagle3_early_stop import safe_bound


class EagleSearchTest(unittest.TestCase):
    def test_bound_rejects_cutoff_ties_and_possible_descendants(self):
        self.assertTrue(safe_bound(-4,-2,-3))
        self.assertFalse(safe_bound(-4,-2,-2))
        self.assertFalse(safe_bound(-2,-2,-3))
        self.assertFalse(safe_bound(-1,-2,-3))
    def test_rank_tree_prefix_and_padding(self):
        ids=[10,20,30,40,50]
        paths=[[0,1,3],[0,1,4],[0,2,-1]]
        self.assertEqual(longest_match(paths,ids,[99,10,20,50,60],1),([0,1,4],3))
        self.assertEqual(longest_match(paths,ids,[10,30,0],0),([0,2,-1],2))
        self.assertEqual(longest_match(paths,ids,[10],0),([0,1,3],1))

    def test_capacity_and_chain_limit(self):
        for config in configurations():validate_config(config)
        with self.assertRaises(ValueError):validate_config({'nodes':14,'depth':10,'width':1})

    def test_adaptive_uses_past_acceptance(self):
        c={'adaptive':{'low':{'nodes':8},'high':{'nodes':24},'threshold':4}}
        self.assertEqual(choose_config(c,3)['nodes'],8)
        self.assertEqual(choose_config(c,4)['nodes'],24)

    def test_costs_include_unused_expansion_and_no_final_carry(self):
        costs={'target':{'1':100,'16':160},'carry':{'1':7,'4':10},'frontier':{'1':5,'4':8}}
        records=[{'question_id':81,'category':'writing','tokens':[1,2,3,4],
            'steps':[{'nodes':16,'depth':5,'width':4,'appended':3,'carry_width':20,
                      'initial_carry':True,'candidate_pool':84},
                     {'nodes':16,'depth':5,'width':4,'appended':1,'carry_width':3,
                      'initial_carry':False,'candidate_pool':84}]}]
        r=price(records,costs)
        self.assertEqual(r['target_ms'],320)
        self.assertEqual(r['draft_frontier_ms'],80)
        self.assertEqual(r['draft_carry_ms'],9)
        self.assertEqual(r['controller_ms'],2)
        self.assertEqual(r['tokens'],4)


if __name__=='__main__':unittest.main()
