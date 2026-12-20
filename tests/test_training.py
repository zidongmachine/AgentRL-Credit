import unittest
from collections import Counter

import torch

from credit.credit import advantages, normalize, returns, sample
from credit.policy import ActionHead, POS, score
from credit.smoke import smoke, tiny
from credit.tasks import task_stream
from credit.train import MIX, mix_index, quality_index


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.features, cls.batch = tiny()

    def test_head_identity_and_mask(self):
        model = ActionHead(self.features, 303)
        ids = self.batch.ids
        self.assertTrue(torch.equal(model(ids), self.features.base[ids]))
        self.assertEqual(sum(x.numel() for x in model.parameters()), 4 * (64 + 8))
        self.assertTrue((model.greedy(self.batch)[:, 1] < 4).all())

    def test_padding_failure_and_credit(self):
        batch = self.batch
        a = batch.target[:, None].expand(-1, 8, -1).clone()
        a[:, 0, 2] = (a[:, 0, 2] + 1) % 8
        out = score(batch, a)
        self.assertTrue(out.strict[:, 1:].all())
        self.assertFalse(out.strict[:, 0].any())
        self.assertTrue((out.active[:, 0].sum(-1) == 3).all())
        piv = torch.full((len(batch),), 2)
        reward = returns(out, batch, 'process')
        adv, count = advantages(reward, a, piv, out.active, 'branch')
        baseline, _ = advantages(reward, a, piv, out.active, 'shared')
        self.assertEqual(count, len(batch))
        self.assertTrue((adv[:, 0, 2] < baseline[:, 0, 2]).all())
        self.assertTrue((adv[:, 1, 2] > baseline[:, 1, 2]).all())
        self.assertTrue((adv[:, :, POS != 2] == baseline[:, :, POS != 2]).all())
        self.assertEqual(torch.count_nonzero(adv[~out.active]).item(), 0)
        self.assertTrue((normalize(torch.ones(9, 8)) == 0).all())

    def test_pairs(self):
        rng = torch.Generator().manual_seed(32)
        pivots = torch.arange(len(self.batch)) % 16
        logits = ActionHead(self.features, 101).logits(self.batch.ids)
        a = sample(logits, pivots, True, rng)
        same = a[:, ::2] == a[:, 1::2]
        self.assertTrue((same | (POS >= pivots[:, None])[:, None]).all())
        self.assertFalse(same.all())

    def test_budget_and_quality_matching(self):
        rows = [t for t in task_stream() if t['split'] == 'pre']
        for name in MIX:
            selected = mix_index(rows, 101, name)
            self.assertEqual(len(set(selected)), 3072)
            self.assertEqual(sum(int(rows[i]['hard']) for i in selected), 768)
        groups = quality_index(rows, 101)
        canonical = Counter((r['m'], r['z'], r['r']) for r in (rows[i] for i in groups['rule']))
        for key, group in groups.items():
            self.assertEqual(len(set(group)), 3072)
            self.assertEqual(sum(rows[i]['hard'] for i in group), 1536 if key == 'hard' else 0)
            self.assertEqual(Counter((rows[i]['m'], rows[i]['z'], rows[i]['r']) for i in group), canonical)

    def test_cpu_end_to_end(self):
        smoke()


if __name__ == '__main__':
    unittest.main()
