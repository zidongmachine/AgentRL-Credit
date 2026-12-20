"""Step through an episode with an arbitrary policy callback.

Only one observation is passed to the policy at a time. The sequential
implementation is useful for checking the vectorized training simulator.
"""
from .environment import replay
from .tasks import prompts, task_stream


def rollout(task, decide):
    """Call decide(observation, legal_letters) until the first tool error or submit."""
    actions = []
    for pos, text in enumerate(prompts(task)):
        choices = 'ABCD' if pos == 1 else 'ABCDEFGH'
        answer = decide(text, choices)
        if not isinstance(answer, str) or len(answer) != 1 or answer not in choices:
            raise ValueError(f'Expected one letter in {choices}')
        actions.append(choices.index(answer))
        if pos >= 2 and actions[-1] != task['target'][pos]:
            break
    return replay(task, actions)


def play(item_id):
    task = next(t for t in task_stream() if t['id'] == item_id and t['split'] == 'test')

    def read(text, letters):
        print('\n' + text)
        while True:
            choice = input('> ').strip().upper()
            if choice in set(letters):
                return choice
            print('请选择一个字母', letters)

    result = rollout(task, read)
    print(result['sql'])
    print('SQLite', result['values'], 'Python', result['gold'])
    print('严格成功' if result['ok'] else '本次未通过')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--id', default='test_00000')
    play(ap.parse_args().id)
