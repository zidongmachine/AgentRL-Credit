"""Deterministic synthetic SQLite worlds plus a separate Python reference.

The tool simulates service events. Query results always come from real SQLite
execution, with a new in-memory connection per database instance.
"""
import math
import random
import re
import sqlite3
from contextlib import closing


from .tasks import EXPR

SCHEMA_SQL = '''
CREATE TABLE sales(oid INT,uid INT,sid INT,qty INT,price INT);
CREATE TABLE shops(sid INT PRIMARY KEY,zone INT);
'''
ALLOWED_FUNCTIONS = {
    'sum', 'count', 'avg', 'round', 'abs', 'coalesce', 'nullif', 'total',
    'max', 'min', 'iif', 'ifnull', 'typeof',
}


def query(m, z):
    if m not in range(8) or z not in range(1, 5):
        raise ValueError((m, z))
    return (f'SELECT {EXPR[m]} FROM sales s JOIN shops p ON s.sid=p.sid '
            f'WHERE p.zone={int(z)}')


CANDIDATES = tuple(query(m, z) for m in range(8) for z in range(1, 5))


def build(seed, k):
    """World 0 is degenerate. Worlds 1 and 2 stress multiplicities differently."""
    if k not in range(3):
        raise ValueError(k)
    rng = random.Random(seed * 17 + k)
    shops = [(i, 1 + (i - 1) % 4) for i in range(1, 9)]
    rows = []
    for sid, zone in shops:
        n = 3 if k == 0 else rng.randint(3, 9) if k == 1 else 4 + 2 * zone + rng.randrange(2)
        for order in range(n):
            oid = 100 * sid + order
            if k == 0:
                uid, lines = oid, 1
            elif k == 1:
                uid, lines = 100 * sid + order // 2, rng.randint(1, 4)
            else:
                # Shoppers may make purchases at both stores in their region.
                uid, lines = 100 * zone + order % (2 + zone), rng.randint(2, 5)
            for _ in range(lines):
                qty = 1 if k == 0 else rng.randint(1, 8 if k == 1 else 19)
                rows.append((oid, uid, sid, qty, rng.randint(5, 250)))
    return rows, shops


def truth(rows, shops, m, z):
    """Independent, direct arithmetic. No SQL strings or query-engine results."""
    store_ids = {sid for sid, zone in shops if zone == z}
    orders, people = set(), set()
    units = amount = lines = 0
    for oid, uid, sid, qty, price in rows:
        if sid in store_ids:
            orders.add(oid)
            people.add(uid)
            units += qty
            amount += price * qty
            lines += 1
    if min(len(orders), len(people), units) == 0:
        raise ValueError('Expected a non-empty region with positive units')
    return (len(orders), len(people), units, lines, amount, amount / len(orders),
            units / len(people), amount / units)[m]


def _authorize(op, a, b, db, src):
    if op == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_READ and a in ('sales', 'shops'):
        return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_FUNCTION and (b or '').lower() in ALLOWED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _connect(rows, shops):
    con = sqlite3.connect(':memory:')
    con.executescript(SCHEMA_SQL)
    con.executemany('INSERT INTO sales VALUES(?,?,?,?,?)', rows)
    con.executemany('INSERT INTO shops VALUES(?,?)', shops)
    con.execute('PRAGMA query_only=ON')
    con.execute('PRAGMA trusted_schema=OFF')
    con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
    con.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 4096)
    con.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 40)
    con.setlimit(sqlite3.SQLITE_LIMIT_VDBE_OP, 5000)
    con.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 4)
    con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    con.set_authorizer(_authorize)
    return con


def _scalar(con, sql):
    # Only single SELECT/CTE statements and one finite number are acceptable.
    if not isinstance(sql, str) or not re.match(r'(?is)^\s*(select|with)\b', sql):
        return None
    budget = 400

    def stop():
        nonlocal budget
        budget -= 1
        return int(budget < 0)

    con.set_progress_handler(stop, 1000)
    try:
        rows = con.execute(sql).fetchmany(2)
        if len(rows) == 1 and len(rows[0]) == 1:
            value = rows[0][0]
            if isinstance(value, (int, float)) and math.isfinite(value):
                return value
    except (sqlite3.Error, TypeError, ValueError, MemoryError, OverflowError):
        return None
    return None


def execute(t, sqls):
    statements = list(sqls)
    values = [[] for _ in statements]
    for k in range(3):
        with closing(_connect(*build(t['seed'], k))) as con:
            for seq, sql in zip(values, statements, strict=True):
                seq.append(_scalar(con, sql))
    return values


def gold(t):
    return [truth(*build(t['seed'], i), t['m'], t['z']) for i in range(3)]


def hit(x, y):
    return x is not None and y is not None and abs(x - y) < 1e-6


def hits(actual, expected):
    return len(actual) == len(expected) == 3 and all(hit(a, b) for a, b in zip(actual, expected))


def verify_item(t):
    expected = gold(t)
    values = execute(t, CANDIDATES)
    wins = [i for i, vals in enumerate(values) if hits(vals, expected)]
    single = [i for i, vals in enumerate(values) if hit(vals[0], expected[0])]
    if t['m'] * 4 + t['z'] - 1 not in wins:
        raise AssertionError(t['id'])
    return dict(id=t['id'], values=values, gold=expected, wins=wins, first=single)


def replay(t, actions):
    """Execute a policy's action prefix anew and return the observed trajectory."""
    if len(actions) < 2:
        raise ValueError('SQL requires two actions')
    sql = query(actions[0], actions[1] + 1)
    vals, = execute(t, [sql])
    expected = gold(t)
    target = t['target']
    active = list(actions[:2])
    for act, correct in zip(actions[2:], target[2:]):
        active.append(act)
        if act != correct:
            break
    route = active[2:] == target[2:]
    sql_ok = hits(vals, expected)
    return dict(actions=active, length=len(active), sql=sql, values=vals, gold=expected,
                sql_ok=sql_ok, single_ok=hit(vals[0], expected[0]), route=route, ok=route and sql_ok)

