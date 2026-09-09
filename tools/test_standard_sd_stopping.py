"""Compare stopping replay with independent autoregressive toy drafting."""
import random
import unittest

from tools.standard_sd_search import cap_budget
from tools.standard_sd_stopping import configurations, should_stop, simulate


def draft(prefix):
    value=sum((i+1)*t for i,t in enumerate(prefix))+len(prefix)
    return {'token':value%13,'confidence':.1+.1*(value%9),'margin':.25*(value%17)}


class StoppingTests(unittest.TestCase):
    def test_matches_actual_off_path_rollouts(self):
        rng=random.Random(17)
        for prompt_length in (7,119,127):
            prompt=[rng.randrange(13) for _ in range(prompt_length)]
            target=[]; true=[]
            for _ in range(150):
                stat=draft(prompt+target);true.append(stat)
                target.append(stat['token'] if rng.random()<.75 else (stat['token']+1)%13)
            r={'prompt_ids':prompt,'target_tokens':target,'draft_argmax':[s['token'] for s in true],
               'draft_confidence':[s['confidence'] for s in true],'draft_margin':[s['margin'] for s in true],
               'target_residual_length':128,'draft_residual_length':128,'off_path':{}}
            for offset,stat in enumerate(true):
                if stat['token']==target[offset]:continue
                branch=[];prefix=prompt+target[:offset]+[stat['token']]
                for _ in range(31):
                    s=draft(prefix);branch.append(s);prefix.append(s['token'])
                r['off_path'][str(offset)]=branch
            for policy in configurations()[::5]:
                offset=0;actual=[]
                while offset<len(target):
                    limit=cap_budget(policy['max_k'],len(prompt)+offset,len(target)-offset)
                    limit=max([0]+[k for k in policy['checkpoints'] if k<=limit])
                    prefix=prompt+target[:offset];stats=[]
                    for _ in range(limit):
                        stat=draft(prefix);stats.append(stat);prefix.append(stat['token'])
                        if len(stats) in policy['checkpoints'] and should_stop(policy['rule'],policy['threshold'],stats,[.8]*10):break
                    accepted=0
                    for s,t in zip(stats,target[offset:]):
                        if s['token']!=t:break
                        accepted+=1
                    actual.append((offset,len(stats),accepted));offset+=accepted+1
                replay=[(row['offset'],row['k'],row['accepted']) for row in simulate(r,policy,[.8]*10)]
                self.assertEqual(actual,replay)

    def test_wrong_branch_confidence_is_not_teacher_confidence(self):
        r={'prompt_ids':[1]*9,'target_tokens':[1]*7,'draft_argmax':[2]*7,
           'draft_confidence':[.99]*7,'draft_margin':[5.]*7,
           'off_path':{str(i):[{'token':2,'confidence':.01,'margin':0.}]*6 for i in range(7)}}
        policy={'max_k':4,'rule':'confidence','threshold':.8,'checkpoints':[1,2,3,4]}
        rows=simulate(r,policy)
        self.assertEqual(rows[0]['k'],2)
        self.assertEqual(rows[0]['accepted'],0)

    def test_no_unknown_branch_is_silently_substituted(self):
        r={'prompt_ids':[1]*9,'target_tokens':[1]*7,'draft_argmax':[2]*7,
           'draft_confidence':[.99]*7,'draft_margin':[5.]*7}
        with self.assertRaises(ValueError):
            simulate(r,{'max_k':4,'rule':'fixed','threshold':0.,'checkpoints':[4]})


if __name__=='__main__':unittest.main()
