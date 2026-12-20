"""Match all 64 expert traces to a procedural set. Cross question and observation sources."""
from teach64 import *
import time,collections,gzip
import torch,numpy as np
from credit.train import Features,ActionHead,Batch,evaluate,supervise,train_rl,verified
from credit.files import CFG
FILES=[W/'cache.json',P/'work/main/cache.json']
def run():
    torch.set_num_threads(2)
    base=Features.from_cache()
    state=torch.from_numpy(np.load(W/'states.npy'))
    head=torch.from_numpy(np.load(W/'head.npy'))
    assert np.array_equal(head.numpy(),np.load(P/'work/main/head.npy'))
    feats=Features(torch.cat([base.x,state]),torch.cat([base.base,state@head.T]))
    ids={s:len(base.x)+i for i,s in enumerate(json.loads((W/'prompts.json').read_text('utf8')))}
    data=[t for t in authored()]
    bank=collections.defaultdict(list)
    for row in verified('pre'):
        if not row['hard']:bank[tuple(row['target'])].append(row)
    test=Batch.pack(list(verified('test')))
    online=Batch.pack(list(verified('online')))
    rng=random.Random(1226)
    matched=[rng.choice(bank[tuple(t['target'])]) for t in data]
    assert len({t['id'] for t in matched})==len(data)==64
    savejson(HERE/'matched.json',[{'authored':a['id'],'procedural':b['id']} for a,b in zip(data,matched)])
    out={};stats={}
    results={}
    for seed in CFG['seeds']:
        dst=W/str(seed)
        dst.mkdir(exist_ok=True)
        for cond,q,o in [('procedural',False,False),('question',True,False),('events',False,True),('both',True,True)]:
            rows=[]
            for r,t in zip(matched,data):
                new=[ids[p] for p in prompts(t)]
                assert r['target']==t['target']
                features=(new[:2] if q else r['ids'][:2])+(new[2:] if o else r['ids'][2:])
                rows.append(dict(r,ids=features))
            model=ActionHead(feats,seed)
            train=supervise(model,Batch.pack(rows),seed)
            stats.setdefault(cond,{}).update(train_actions=train['actions'],updates=train['updates'])
            for stage in ['sft','grpo']:
                if stage=='grpo':
                    log=train_rl(model,online,seed,'grpo',dst/(cond+'.npz'))
                    assert len(log['logs'])==384
                model.save(dst/f'{cond}_{stage}.pt')
                met,_,sc=evaluate(model,test)
                results.setdefault(cond,{}).setdefault(stage,[]).append(met)
                out.setdefault(cond+'_'+stage,[]).append(sc.strict.flatten().numpy())
        print(seed,{k:v[-1].sum() for k,v in out.items()},flush=True)
    assert len({v['train_actions'] for v in stats.values()})==1
    tab={}
    for k,v in out.items():
        diff=np.mean(v,0)-np.mean(out['procedural_'+k.split('_')[-1]],0)
        rng=np.random.default_rng(202612)
        samples=np.concatenate([rng.choice(diff,(100,len(diff))).mean(1) for _ in range(20)])
        tab[k]=dict(pct=float(np.mean(v)*100),seeds=np.sum(v,1).tolist(),
                    paired_pp=[float(diff.mean()*100),*np.percentile(100*samples,[2.5,97.5]).tolist()])
    np.savez_compressed(HERE/'hits.npz',**{k:np.array(v) for k,v in out.items()})
    savejson(HERE/'outcome.json',dict(n=len(test),online=len(online),stats=stats,table=tab,detail=results))
    print(tab)
def verify():
    meta=json.loads((HERE/'outcome.json').read_text('utf8'))
    with np.load(HERE/'hits.npz') as match:
        for k,z in meta['table'].items():
            assert match[k].shape==(5,1536) and match[k].sum(1).tolist()==z['seeds']
            assert np.isclose(match[k].mean()*100,z['pct'])
    direct=json.loads((HERE/'examples.json').read_text('utf8'))
    for t,x in zip(authored(),direct,strict=True):
        got=replay(t,x['actions'])
        assert got['ok'] and got['sql']==x['sql'] and x['truth']==got['gold'] and x['events']==t['events']
    print('64 teacher demonstrations and 8 conditions verified.')
if __name__=='__main__':
    if '--verify' not in sys.argv:
        if '--wait' in sys.argv:
            while not all(p.is_file() for p in FILES):
                if (W/'error.txt').exists():raise RuntimeError('Teacher feature encoding')
                time.sleep(15)
        run()
    verify()
