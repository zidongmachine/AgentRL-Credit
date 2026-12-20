import unittest
from itertools import islice

from credit.rollout import rollout
from credit.tasks import task_stream


class ReplayTests(unittest.TestCase):
    def test_reachable_states(self):
        for task in islice(task_stream(), 32):
            decisions = iter(task['target'])
            def choose(text, options):
                return options[next(decisions)]
            self.assertTrue(rollout(task, choose)['ok'])

    def test_stop_on_first_bad_service_decision(self):
        task = next(task_stream())
        observed = []
        def choose(text, legal):
            pos = len(observed)
            observed.append(text)
            correct = task['target'][pos]
            return legal[correct if pos < 2 else (correct + 1) % 8]
        outcome = rollout(task, choose)
        self.assertEqual(len(observed), 3)
        self.assertEqual(outcome['length'], 3)
        self.assertFalse(outcome['ok'])
        self.assertTrue(outcome['sql_ok'])

    def test_invalid_reply(self):
        with self.assertRaises(ValueError):
            rollout(next(task_stream()), lambda *_: 'AB')


if __name__ == '__main__':
    unittest.main()
