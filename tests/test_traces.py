"""Verify the archived on-policy trajectories with an independently scored replay."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from credit.audit import trace_check
from credit.credit import METHODS, train_rl
from credit.policy import ActionHead
from credit.smoke import tiny


class TraceTests(unittest.TestCase):
    def test_all_credit_estimators(self):
        torch.set_num_threads(2)
        features, data = tiny(48)
        seed, training = 101, {}
        with tempfile.TemporaryDirectory() as tmp, patch('credit.audit.WORK', Path(tmp)):
            for method in METHODS:
                model = ActionHead(features, seed)
                path = Path(tmp) / 'training' / str(seed) / f'{method}_traces.npz'
                stats = train_rl(model, data, seed, method, path)
                training[method] = {**stats, 'method': method}
            totals = trace_check(seed, training, data)
        self.assertEqual(totals['retained'], 48 * 8 * len(METHODS))
        self.assertGreater(totals['extras'], 0)


if __name__ == '__main__':
    unittest.main()
