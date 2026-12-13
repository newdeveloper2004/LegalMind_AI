import json,csv,unittest
from pathlib import Path
from action_vocab import canonical,score_decisions,metrics,VOCAB,ALIASES
class Tests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(len(ALIASES),123)
        self.assertEqual(canonical(list(ALIASES)),list(VOCAB))
        self.assertEqual(canonical(['invalidate','set_aside','invalidate']),['set_aside'])
        self.assertEqual(len(canonical(['grant_bail','refuse_bail','cancel_bail'])),3)
        self.assertNotEqual(canonical(['convict']),canonical(['preserve']))
        for bad in ([],['other'],'release',[None]):
            with self.assertRaises(ValueError): canonical(bad)
    def test_scoring(self):
        g=dict(id=1,requester='A',affected='B',formal_verdict='Dismissed',
               relief_extent='partial',operative_actions=['invalidate','remand'])
        r=score_decisions([g],[dict(g,operative_actions=['set_aside','set_aside','reconsider'],relief_extent='none')])
        self.assertEqual((r['formal_correct'],r['extent_correct'],r['exact_actions'],metrics(r)['micro_f1']),(1,0,0,.5))
        for bad in ([],[g,g],[dict(g,affected='A')]):
            with self.assertRaises(ValueError):score_decisions([g],bad)
    def test_frozen_cases(self):
        p=Path('judge-simulation/artifacts/step957-v4-audit')
        old,new=[json.loads((p/('component-'+suffix+'summary.json')).read_bytes()) for suffix in ('','v52-')]
        self.assertEqual(len(new),8)
        for run,s in old.items():
            for k,v in s.items():
                self.assertEqual(v,new[run]['by_predicate' if k=='by_action' else k])
        def rows(s):
            with (p/('component-'+s+'actions.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
        before,after=rows(''),rows('v52-')
        self.assertEqual(len(after),984)
        for x,y in zip(before,after,strict=True):
            self.assertEqual(y['action'],canonical([y['action']])[0])
            y['action']=y.pop('predicate')
            self.assertEqual(x,y)
if __name__=='__main__':unittest.main()
