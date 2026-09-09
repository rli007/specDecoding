import random
import unittest

from tools.standard_sd_tree_search import active_tree, candidates, normalize, ranked_tokens, shape_info, simulate
from tools.standard_sd_search import simulate_turn


class TreeSearchTests(unittest.TestCase):
    def test_rank_replay_matches_every_branch(self):
        rng=random.Random(7)
        def prediction(prefix):
            first=sum((i+1)*v for i,v in enumerate(prefix))%11
            return [(first+j)%11 for j in range(8)]
        prompt=[2,5,3]
        tokens=[];ranks=[]
        for i in range(70):
            choices=prediction(prompt+tokens)
            rank=rng.choice([1,1,1,2,3,8,9])
            ranks.append(rank)
            tokens.append(choices[rank-1] if rank<=8 else (choices[0]+9)%11)
        record={'prompt_ids':prompt,'target_tokens':tokens,'target_ranks':ranks,
                'draft_top_probabilities':[[.7]]*len(tokens)}
        for candidate in list(candidates([record]))[::13]:
            for row in simulate(record,candidate['paths']):
                proposals={():[]}
                prefix=prompt+tokens[:row['offset']]
                for path in row['active']:
                    parent=proposals[path[:-1]]
                    proposals[path]=parent+[prediction(prefix+parent)[path[-1]-1]]
                actual=max((len(p) for p,seq in proposals.items()
                    if seq==tokens[row['offset']:row['offset']+len(p)]),default=0)
                self.assertEqual(row['accepted'],actual)

    def test_tree_node_capacity_not_only_depth(self):
        paths=normalize([(r,) for r in range(1,9)])
        self.assertEqual(len(active_tree(paths,125,100)),2)
        for prefix in range(1,260):
            active=active_tree(paths,prefix,100)
            if active:
                last=prefix-1+len(active)
                self.assertLess(last%128,127)
                self.assertEqual(last//128,(prefix-1)//128)

    def test_chain_equivalence(self):
        record={'prompt_ids':[0]*124,'target_tokens':[1]*140,
                'draft_argmax':[2 if i%7==0 else 1 for i in range(140)],
                'draft_confidence':[.8]*140,'target_residual_length':128,'draft_residual_length':128,
                'target_ranks':[2 if i%7==0 else 1 for i in range(140)],'draft_top_probabilities':[[.8]]*140}
        for depth in (4,8,14,32):
            tree=simulate(record,normalize([(1,)*d for d in range(1,depth+1)]))
            chain=simulate_turn(record,{'kind':'fixed','k':depth})
            self.assertEqual([(r['offset'],r['accepted']) for r in tree],[(r['offset'],r['accepted']) for r in chain])
            self.assertEqual([sum(r['frontiers']) for r in tree],[r['draft_decode_calls'] for r in chain])

    def test_internal_node_correction_and_leaf_bonus(self):
        paths=normalize([(1,),(2,),(1,1)])
        base={'prompt_ids':[0]*5,'target_tokens':[0]*5,'draft_top_probabilities':[[.8]]*5}
        internal=simulate({**base,'target_ranks':[1,8,8,8,8]},paths)[0]
        leaf=simulate({**base,'target_ranks':[2,8,8,8,8]},paths)[0]
        self.assertEqual(internal['catchup'],1)
        self.assertEqual(leaf['catchup'],2)
        self.assertEqual(shape_info(paths)['frontier_widths'],(1,))

    def test_top_rank_ties(self):
        import torch
        ids,_=ranked_tokens(torch.ones(100,dtype=torch.bfloat16),8)
        self.assertEqual(ids,list(range(8)))


if __name__=='__main__':unittest.main()
