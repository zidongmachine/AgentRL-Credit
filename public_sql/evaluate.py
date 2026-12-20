"""Free text-to-SQL diagnostic. Uses the original, locally mounted Spider and BIRD dev sets."""
import argparse, collections,hashlib,csv,re,sys,time,sqlite3,gc,json,itertools
from functools import lru_cache
from contextlib import closing
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from offline_gpu import Engine,savejson,enqueue,fingerprint
W=HERE.parent/'work/public_sql'
W.mkdir(parents=True,exist_ok=True)
SYS=('You are a SQLite query writer. Return a single SELECT, with exactly the requested columns in the requested order. '
     'Output SQL only, no explanation, no markdown. Quote unusual table and column names with double quotes. '
     'Check distinctness, grouping keys, units, ties, and integer division before answering.')
def read(p):return json.loads(p.read_text('utf8'))
def allow(op,a,b,db,trig):
    if op in (sqlite3.SQLITE_SELECT,sqlite3.SQLITE_RECURSIVE):return sqlite3.SQLITE_OK
    if op==sqlite3.SQLITE_READ and db in ('main',None) and not (a or '').lower().startswith(('sqlite_','pragma_')):return sqlite3.SQLITE_OK
    if op==sqlite3.SQLITE_FUNCTION and (b or '').lower() not in {'load_extension','writefile','readfile','fts3_tokenizer','randomblob','zeroblob'}:return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY
def connect(path):
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True,timeout=10)
    db.text_factory=lambda b:b.decode('utf8','ignore')
    db.execute('pragma query_only=ON')
    db.execute('pragma trusted_schema=OFF')
    return db
@lru_cache(None)
def schema(path):
    with closing(connect(path)) as db:
        res=[]
        for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
            label='"'+name.replace('"','""')+'"'
            keys=[f"{r[3]} -> {r[2]}.{r[4]}" for r in db.execute(f'pragma foreign_key_list({label})')]
            cols=[r[1]+(' PK' if r[5] else '') for r in db.execute(f'pragma table_info({label})')]
            res.append(label+'('+', '.join(cols+keys)+')')
        return '\n'.join(res)
def taskset(data):
    for name,n in [('spider',1034),('bird',1534)]:
        entries=read(data/name/'dev.json')
        assert len(entries)==n
        for i,x in enumerate(entries):
            folder=x['db_id']
            assert Path(folder).name==folder
            path=data/name/folder/(folder+'.sqlite')
            assert path.is_file()
            yield dict(id=f'{name}-{i}',dataset=name,idx=i,db=folder,path=path,q=x['question'],evidence=x.get('evidence',''),
                       gold=x.get('SQL',x.get('query')))
def prompt(t):
    suffix='\nEvidence: '+t['evidence'] if t['evidence'] else ''
    return 'Schema with primary and foreign keys:\n'+schema(t['path'])+'\nQuestion: '+t['q']+suffix+'\nReturn one SQLite SELECT:'
def clean(raw):
    raw=raw.strip()
    raw=re.sub(r'^```(?:sql|sqlite)?\s*','',raw,flags=re.I)
    raw=re.sub(r'\s*```\s*$','',raw).strip()
    return raw
def query(conn,sql,timeout):
    conn.execute('pragma query_only=ON')
    conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED,0)
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,4*1024*1024)
    conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH,30000)
    conn.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH,128)
    conn.set_authorizer(allow)
    end=time.monotonic()+timeout
    conn.set_progress_handler(lambda:int(time.monotonic()>end),5000)
    cur=conn.execute(sql)
    if cur.description is None:raise ValueError('select required')
    rows=cur.fetchmany(400001)
    if len(rows)>400000:raise ValueError('row limit')
    return rows
def evaluate(t,sql):
    with closing(connect(t['path'])) as db:
        try:actual=query(db,sql,16)
        except (sqlite3.Error,ValueError,OverflowError) as e:
            return 'timeout' if 'interrupted' in str(e) else 'invalid'
    with closing(connect(t['path'])) as db:
        try:target=query(db,t['gold'],40)
        except (sqlite3.Error,ValueError,OverflowError):
            if t['dataset']!='bird' or t['db'] not in ('codebase_community','card_games'):return 'reference'
            with closing(sqlite3.connect(':memory:')) as cp,closing(connect(t['path'])) as origin:
                origin.backup(cp)
                cp.text_factory=lambda b:b.decode('utf8','ignore')
                indices={'codebase_community':['users(Reputation)','posts(OwnerUserId)'],'card_games':['legalities(status,format,uuid)']}
                for j,item in enumerate(indices[t['db']]):cp.execute(f'create index if not exists ref_{j} on {item}')
                try:target=query(cp,t['gold'],150)
                except (sqlite3.Error,ValueError,OverflowError):return 'reference'
    ok=set(actual)==set(target) if t['dataset']=='bird' else (actual==target if 'order by' in t['gold'].lower() else collections.Counter(actual)==collections.Counter(target))
    return 'match' if ok else 'different'
def get(args,tasks,revision=None):
    path='first' if revision is None else 'repair'
    todo=[]
    for i in range(0,len(tasks),96):
        group=tasks[i:i+96]
        d=W/path/str(i//96);d.mkdir(exist_ok=True,parents=True)
        texts=[prompt(t) for t in group]
        if revision is not None:
            texts=[p+'\nPrevious attempt:\n'+revision[t['id']]+'\nThe previous query failed during execution. Use only the provided columns and a simpler join plan. Return a corrected SELECT.' for t,p in zip(group,texts)]
        if (d/'prompts.json').exists():assert read(d/'prompts.json')==texts
        else:savejson(d/'prompts.json',texts)
        if not (d/'cache.json').exists():
            if args.queue:
                if not (d/'job.json').exists():
                    savejson(d/'job.json',Path(enqueue(d,'big','generate',SYS,160,priority=14 if i<96 or path=='repair' else 20)).name)
            else:
                if not hasattr(args,'runner'):args.runner=Engine(args.model)
                args.runner.process(d,'generate',SYS,160)
        todo.append((d,group))
    print('prepared',path,len(tasks),len(todo),flush=True)
    def one(pair):
        t,raw=pair
        sql=clean(raw)
        f=W/path/(t['id']+'.json')
        if f.exists():
            row=read(f);assert row['sql']==sql;return row
        state=evaluate(t,sql)
        result=dict(id=t['id'],dataset=t['dataset'],database=t['db'],sql=sql,state=state)
        savejson(f,result)
        return result
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for d,group in todo:
            while not (d/'cache.json').exists():
                if (d/'error.txt').exists():raise RuntimeError(str(d))
                time.sleep(5)
            assert fingerprint(d/'prompts.json')==read(d/'cache.json')['prompt_sha256']
            val=read(d/'answers.json')
            assert len(group)==len(val)
            rows.extend(pool.map(one,zip(group,val)))
            print(path,len(rows),collections.Counter(r['state'] for r in rows),flush=True)
    return rows
def summary(rows):
    assert len({r['id'] for r in rows})==len(rows)==2568
    out={}
    for name,n in [('spider',1034),('bird',1534)]:
        x=[r for r in rows if r['dataset']==name]
        assert len(x)==n
        out[name]={'n':n,'first':dict(collections.Counter(r['first'] for r in x)),
                    'selected':dict(collections.Counter(r['selected'] for r in x))}
    print(out);return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path);p.add_argument('--queue',action='store_true');p.add_argument('--model')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    if args.verify:
        with open(HERE/'execution.csv',encoding='utf8') as f:assert summary(list(csv.DictReader(f)))==read(HERE/'summary.json')
        return
    tasks=list(taskset(args.data))
    first=get(args,tasks)
    need={r['id']:r['sql'] for r in first if r['state'] in ('timeout','invalid')}
    second=get(args,[t for t in tasks if t['id'] in need],need)
    repaired={r['id']:r['state'] for r in second}
    rows=[dict(id=t['id'],dataset=t['dataset'],database=t['database'],first=t['state'],selected=repaired.get(t['id'],t['state'])) for t in first]
    with open(HERE/'execution.csv','w',encoding='utf8',newline='') as f:
        doc=csv.DictWriter(f,fieldnames=list(rows[0]));doc.writeheader();doc.writerows(rows)
    savejson(HERE/'summary.json',summary(rows))
if __name__=='__main__':main()
