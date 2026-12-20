"""Regenerate the result figures from the published CSVs. Standard library only."""
import csv
import math
from html import escape
from xml.etree import ElementTree

from .files import CFG, RESULT, ROOT

INK = '#123349'
SLATE = '#4B6978'
MUTED = '#D7E3E9'
TEAL = '#007F74'
BLUE = '#375BB0'
RUST = '#BE5B29'
PURPLE = '#8251A0'


class Figure:
    def __init__(self, width, height, title, description):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            '<style>text{font-family:"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}</style>',
            '<rect width="100%" height="100%" rx="16" fill="#F8FAFC"/>',
        ]

    def line(self, x1, y1, x2, y2, color=MUTED, w=1):
        self.svg.append(f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{w}"/>')

    def text(self, x, y, value, size=16, color=INK, weight=400, anchor='start'):
        self.svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-weight="{weight}" font-size="{size}px" '
                        f'fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def point(self, x, y, r, color):
        self.svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="white" stroke-width="1.4"/>')

    def bar(self, x, y, width, height, color):
        self.svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
                        f'rx="3" fill="{color}"/>')

    def save(self, name):
        content = '\n'.join(self.svg + ['</svg>'])
        ElementTree.fromstring(content)
        path = ROOT / 'figures' / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(content + '\n', encoding='utf-8')


def read_csv(name):
    with (RESULT / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def curve():
    f = Figure(1160, 712, 'Strict task accuracy as demonstrations increase',
               'Five training seeds. Paired differences use bootstrap resampling of test items.')
    f.text(38, 46, 'How much supervision does a policy need?', 29, INK, 700)
    f.text(38, 78, 'Strict success on 1,536 held-out requests, averaged over five training seeds.', 17, SLATE)
    dose = CFG['doses']
    data = {row['arm']: float(row['strict']) for row in read_csv('dose.csv') if row['split'] == 'test'}
    pairs = {row['after']: row for row in read_csv('paired.csv') if row['split'] == 'test'}
    names = [('sft', 'Initial policy', SLATE), ('grpo', 'Terminal GRPO', RUST),
             ('process', 'Process reward', PURPLE), ('branch', 'Paired branch', TEAL)]
    xs = [106 + i * 985 / (len(dose) - 1) for i in range(len(dose))]
    for i, (key, label, color) in enumerate(names):
        x = 119 + i * 252
        f.line(x, 113, x + 32, 113, color, 3)
        f.point(x + 16, 113, 5, color)
        f.text(x + 42, 119, label, 16, color, 600)
    for tick in range(0, 101, 20):
        y = 394 - 2.45 * tick
        f.line(102, y, 1097, y)
        f.text(85, y + 5, f'{tick}%', 15, SLATE, anchor='end')
    for key, _, color in names:
        values = [data[f'dose_{n}_{key}'] for n in dose]
        for j, v in enumerate(values):
            if j:
                f.line(xs[j - 1], 394 - 2.45 * values[j - 1], xs[j], 394 - 2.45 * v, color, 2.4)
            f.point(xs[j], 394 - 2.45 * v, 5.2, color)
    f.text(38, 441, 'Paired branch − initial policy', 20, INK, 650)
    f.text(1100, 441, 'Percentage points · 95% paired intervals', 15, SLATE, anchor='end')
    rows = [pairs[f'dose_{n}_branch'] for n in dose]
    lo = min(-2, *(float(r['lo']) for r in rows))
    hi = max(2, *(float(r['hi']) for r in rows))
    spacing = max(1, int(math.ceil((hi - lo) / 5)))
    lo = spacing * math.floor(lo / spacing)
    hi = spacing * math.ceil(hi / spacing)

    def scale(value):
        return 606 - 139 * (value - lo) / (hi - lo)

    for tick in range(lo, hi + 1, spacing):
        y = scale(tick)
        f.line(102, y, 1097, y, SLATE if tick == 0 else MUTED, 1.5 if tick == 0 else 1)
        f.text(85, y + 5, f'{tick:+d}' if tick else '0', 14, SLATE, anchor='end')
    for x, row, n in zip(xs, rows, dose, strict=True):
        low, high, v = (float(row[k]) for k in ('lo', 'hi', 'delta_pp'))
        color = TEAL if v >= 0 else RUST
        f.line(x, scale(low), x, scale(high), color, 2)
        for boundary in (low, high):
            f.line(x - 8, scale(boundary), x + 8, scale(boundary), color, 2)
        f.point(x, scale(v), 5.5, color)
        f.text(x, 635, f'{v:+.2f}', 15, color, 650, 'middle')
        f.text(x, 663, f'{n:,}', 17, INK, 600, 'middle')
    f.text(590, 695, 'Number of demonstrations · equally spaced experimental conditions', 15, SLATE, anchor='middle')
    f.save('dose.svg')


def quality():
    f = Figure(1160, 490, 'Strict success across supervision sources',
               'Each policy receives the same number of demonstration trajectories and supervised actions.')
    f.text(35, 44, 'Which demonstrations transfer to distracting inputs?', 28, INK, 700)
    f.text(35, 76, 'Each row uses 3,072 demonstrations and 81,792 supervised actions.', 17, SLATE)
    values = {(row['split'], row['arm']): float(row['strict']) for row in read_csv('quality.csv')}
    keys = [('rule', 'Keyword rules'), ('expert', 'Expert proposals'),
            ('verified', 'Three-DB verification'), ('hard', 'Verified + distractors')]
    for i, (split, title, color) in enumerate([('test', 'Held-out wording', BLUE),
                                               ('stress', 'Paired distractors', TEAL)]):
        x = 243 + 447 * i
        f.text(x, 120, title, 19, color, 650)
        for p in range(0, 101, 25):
            xp = x + p * 3.4
            f.line(xp, 157, xp, 427)
            f.text(xp, 148, f'{p}%', 13, SLATE, anchor='middle')
        for j, (key, label) in enumerate(keys):
            y = 178 + 70 * j
            if i == 0:
                f.text(35, y + 18, label, 17, INK, 600)
            v = values[split, 'quality_' + key]
            f.bar(x, y, v * 3.4, 25, color)
            f.text(x + v * 3.4 + 9, y + 18, f'{v:.2f}%', 15, color, 600)
    f.text(35, 463, 'SFT checkpoints · mean strict success across five seeds · 1,536 matched questions per panel', 16, SLATE)
    f.save('quality.svg')


def length():
    f = Figure(1160, 516, 'Strict success by trajectory length and feedback',
               'Three target-length buckets for each of two aligned evaluations.')
    f.text(35, 45, 'Where do tool workflows break down?', 28, INK, 700)
    f.text(35, 77, 'Target length includes both SQL decisions. Every value is a five-seed mean.', 16, SLATE)
    values = {(r['split'], r['arm'], r['bucket']): float(r['strict']) for r in read_csv('lengths.csv')}
    methods = [('sft', 'SFT'), ('grpo', 'Terminal GRPO'), ('process', 'Process reward'),
               ('shared', 'Shared prefix'), ('branch', 'Paired branch'), ('dynamic', 'Dynamic redraw')]
    buckets = [('short', '3–5 steps'), ('medium', '6–9 steps'), ('long', '10–16 steps')]
    for i, (split, title) in enumerate([('test', 'Held-out wording'), ('stress', 'Paired distractors')]):
        x = 224 + i * 459
        f.text(x, 119, title, 18, INK, 650)
        for col, (key, name) in enumerate(buckets):
            left = x + col * 141
            f.text(left + 68, 151, name, 15, SLATE, anchor='middle')
            for row, (arm, label) in enumerate(methods):
                y = 166 + row * 49
                if col == 0 and i == 0:
                    f.text(35, y + 27, label, 17, INK, 600)
                value = values[split, arm, key]
                rgb = [round(a + (b - a) * value / 100) for a, b in zip((232, 242, 246), (0, 94, 90))]
                f.bar(left, y, 135, 43, '#%02X%02X%02X' % tuple(rgb))
                f.text(left + 67, y + 28, f'{value:.2f}%', 17, '#FFFFFF' if value >= 56 else INK, 600, 'middle')
    f.text(35, 489, 'Strict success · 480 short, 384 medium and 672 long tasks per seed', 16, SLATE)
    f.save('length.svg')



def dynamic():
    f = Figure(1160, 491, 'What changes after dynamic resampling?',
               'The first and last draws come from the same policy batch. Accuracy compares separately trained policies.')
    totals = list(read_csv('dynamic.csv'))[-1]
    def percent(a, b):
        return 100 * int(totals[a]) / int(totals[b])
    f.text(35, 44, 'Does a more informative rollout batch improve the policy?', 27, INK, 700)
    f.text(35, 76, 'Five training seeds · 15,360 online groups · one redraw allowed per group', 16, SLATE)
    values = [
        ('Mixed terminal outcome', percent('mixed_before', 'groups'), percent('mixed_after', 'groups')),
        ('Variable total reward', percent('informative_before', 'groups'), percent('informative_after', 'groups')),
        ('Held-out wording', percent('test_branch', 'test_n'), percent('test_dynamic', 'test_n')),
        ('Paired distractors', percent('stress_branch', 'test_n'), percent('stress_dynamic', 'test_n')),
    ]
    for panel, title in enumerate(['Within each training batch', 'Final strict success']):
        x = 38 + panel * 555
        f.text(x, 122, title, 20, INK, 650)
        for j, name in enumerate((['First draw', 'Retained draw'] if panel == 0 else ['Paired branch', 'Dynamic redraw'])):
            f.bar(x + j * 228, 140, 17, 13, [SLATE, TEAL][j])
            f.text(x + j * 228 + 24, 152, name, 15, SLATE)
        for j in range(2):
            label, a, b = values[panel * 2 + j]
            y = 193 + j * 121
            f.text(x, y, label, 16, INK, 600)
            f.text(x + 487, y, f'{b-a:+.2f} pp', 16, TEAL if b > a else RUST, 650, 'end')
            for k, v in enumerate([a, b]):
                f.bar(x, y + 13 + k * 32, v * 4.1, 21, [SLATE, TEAL][k])
                f.text(x + v * 4.1 + 8, y + 29 + k * 32, f'{v:.2f}%', 15, INK, 600)
    f.line(35, 415, 1125, 415)
    added = percent('episodes_added', 'episodes_initial')
    count = int(totals['episodes_added'])
    actions = int(totals['actions_added'])
    f.text(35, 456, f'Additional sampling cost    +{count:,} trajectories ({added:.2f}%)    ·    +{actions:,} executed actions', 18, INK, 600)
    f.save('dynamic.svg')

if __name__ == '__main__':
    curve()
    quality()
    length()
    dynamic()

