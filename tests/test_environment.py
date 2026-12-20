import unittest
from collections import Counter

from credit.environment import CANDIDATES, build, execute, gold, hits, query, replay, truth
from credit.expert import originals, proposal
from credit.free_sql import unfence
from credit.seeds import EXAMPLES
from credit.tasks import ACTION_BY_STATE, prompts, task_stream


class WorldTests(unittest.TestCase):
    def test_reference_on_hand_rows(self):
        rows = [(1, 8, 1, 3, 10), (1, 8, 1, 2, 4), (2, 8, 1, 1, 5), (3, 9, 2, 50, 4)]
        shops = [(1, 4), (2, 2)]
        expected = [2, 1, 6, 3, 43, 21.5, 6, 43 / 6]
        self.assertEqual([truth(rows, shops, m, 4) for m in range(8)], expected)
        self.assertFalse(hits([1], [1]))
        self.assertFalse(hits([1, 2, None], [1, 2, 3]))

    def test_sql_and_reference_agree(self):
        for m in range(8):
            for z in range(1, 5):
                t = dict(seed=931 + 7 * m + z, m=m, z=z)
                self.assertTrue(hits(execute(t, [query(m, z)])[0], gold(t)))
        self.assertEqual(32, len(set(CANDIDATES)))
        self.assertNotEqual(build(220, 1), build(220, 2))

    def test_stopping_and_first_db_false_positive(self):
        t = dict(seed=200, m=0, z=1, target=[0, 0, 1, 2, 4, 0])
        self.assertTrue(replay(t, t['target'])['ok'])
        wrong = replay(t, [3, 0, 1, 2, 4, 0])
        self.assertTrue(wrong['single_ok'])
        self.assertFalse(wrong['sql_ok'])
        bad = replay(t, [0, 0, 1, 4, 4, 0])
        self.assertTrue(bad['sql_ok'])
        self.assertFalse(bad['route'])
        self.assertEqual(bad['actions'], [0, 0, 1, 4])

    def test_guarded_sql(self):
        queries = [
            'DROP TABLE sales', 'SELECT 1; DELETE FROM sales', 'SELECT 1, 2',
            'SELECT qty FROM sales', 'SELECT sql FROM sqlite_master', "SELECT '7'",
            'SELECT 1e500', 'SELECT NULL', 'WITH x AS (SELECT 1) DELETE FROM sales',
            'SELECT COUNT(*) FROM sales a,sales b,sales c,sales d,sales e,sales f',
        ]
        result = execute({'seed': 789}, queries + ['SELECT COUNT(*) FROM sales'])
        self.assertEqual(result[:-1], [[None] * 3] * len(queries))
        self.assertTrue(all(v > 0 for v in result[-1]))
        ticks = chr(96) * 3
        self.assertEqual(unfence(ticks + 'sql\nSELECT 1\n' + ticks), 'SELECT 1')

    def test_manual_examples(self):
        self.assertEqual(len(list(originals())), 16)
        for seed, row in zip(EXAMPLES, originals(), strict=True):
            _, m, z, path, _ = seed
            self.assertEqual(row['actions'][:2], [m, z - 1])
            self.assertEqual(row['actions'][2:], [ACTION_BY_STATE[c] for c in path])
            self.assertTrue(path.endswith('F') and path.count('F') == 1)

    def test_no_answer_injection(self):
        row = next(task_stream())
        context = list(prompts(row))
        modified = dict(row, id='new', seed=-80, target=[1] * 16, r=-8, m=-4, z=100)
        self.assertEqual(context, list(prompts(modified)))
        self.assertEqual(len(context), len(row['target']))
        self.assertEqual(proposal(row['q'], row['events'], expert=True)[2], row['target'][2:])

    def test_split_integrity(self):
        by_id, questions, counts, owners = {}, set(), Counter(), {}
        for t in task_stream():
            counts[t['split']] += 1
            self.assertNotIn(t['q'], questions)
            questions.add(t['q'])
            self.assertIn(len(t['target']), range(3, 17))
            if t['split'] == 'stress':
                self.assertEqual(by_id[t['id']], (t['seed'], t['target']))
            else:
                self.assertNotIn(t['id'], by_id)
                by_id[t['id']] = (t['seed'], t['target'])
            split = 'train' if t['split'] in ('pre', 'online') else t['split']
            for text in prompts(t):
                self.assertEqual(owners.setdefault(text, split), split)
        self.assertEqual(counts, dict(pre=8192, online=3072, dev=512, test=1536, stress=1536))


if __name__ == '__main__':
    unittest.main()
