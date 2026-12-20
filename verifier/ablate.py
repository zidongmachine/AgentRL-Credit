"""Change the SQL acceptance rule during online training, then evaluate with all three databases."""
import argparse,sys,csv
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from credit.files import CFG,WORK,load,dump
from credit.train import ActionHead,Batch,Features,evaluate,train_rl,verified
SEEDS=CFG['seeds']
STARTS={'few':'dose_64_','fixed':''}
METHODS=['grpo','process']
SPLITS=['test','stress']
def observed(path,online):
    with np.load(path) as z:
        order=z['index']
        a=z['actions'].astype('int64')
        assert sorted(order.tolist())==list(range(len(online))) and a.shape==(3072,8,16)
        assert (a[:,:,:2]>=0).all()
        code=a[:,:,0]*4+a[:,:,1]
        i=order[:,None]
        first=online.first.numpy()[i,code]
        all_db=online.wins.numpy()[i,code]
        route=((a[:,:,2:]==online.target.numpy()[i,2:])|~online.valid.numpy()[i,2:]).all(-1)
        assert np.array_equal(z['strict'],first&route)
        assert np.all(~all_db|first)
        return np.stack([first,all_db,first&route,all_db&route],axis=-1)[np.argsort(order)]
def train():
    torch.set_num_threads(2)
    feats=Features.from_cache()
    eval_sets={s:Batch.pack(list(verified(s))) for s in SPLITS}
    online=Batch.pack(list(verified('online')))
    single=replace(online,wins=online.first)
    out=WORK/'verifier'
    counts={};hits={}
    for seed in SEEDS:
        folder=WORK/'training'/str(seed)
        for start,prefix in STARTS.items():
            for method in METHODS:
                base=start+'_'+method
                model=ActionHead(feats,seed)
                model.restore(folder/(prefix+'sft.pt'))
                path=out/str(seed)/(base+'.npz')
                stats=train_rl(model,single,seed,method,path)
                assert stats['updates']==384
                model.save(path.with_suffix('.pt'))
                counts.setdefault(base,[]).append(observed(path,online))
                for kind in ('one','three'):
                    if kind=='three':
                        model.restore(folder/(prefix+method+'.pt'))
                    for split,data in eval_sets.items():
                        met,_,sc=evaluate(model,data)
                        if kind=='three':
                            ref=load(folder/('dose_64.json' if prefix else 'fixed.json'))
                            assert met==ref[split][prefix+method]
                        key='_'.join([base,split,kind])
                        hits.setdefault(key,[]).append(torch.stack([sc.strict,sc.sql,sc.route],-1).squeeze(1).numpy())
                print(seed,start,method)
    np.savez_compressed(HERE/'rewards.npz',**counts)
    np.savez_compressed(HERE/'hits.npz',**hits)
def summarize():
    rows={}
    with np.load(HERE/'rewards.npz') as r,np.load(HERE/'hits.npz') as z:
        for start in STARTS:
            for method in METHODS:
                key=start+'_'+method
                values=r[key]
                assert values.dtype==bool and values.shape==(5,3072,8,4)
                f,t,s,u=values.reshape(-1,4).sum(0).tolist()
                assert (values[...,1]<=values[...,0]).all() and (values[...,3]<=values[...,2]).all()
                row=dict(first_sql=f,triple_sql=t,first_strict=s,triple_strict=u,sampled=values.size//4)
                for split in SPLITS:
                    a,b=(z[key+'_'+split+'_'+q] for q in ['one','three'])
                    assert a.shape==b.shape==(5,1536,3)
                    for e in [a,b]:
                        assert np.array_equal(e[:,:,0],e[:,:,1]&e[:,:,2])
                    d=b[:,:,0].mean(0)-a[:,:,0].mean(0)
                    rng=np.random.default_rng(7391)
                    sims=np.concatenate([rng.choice(d,(100,len(d))).mean(1) for _ in range(50)])
                    row[split]=dict(one=a.sum(1).tolist(),three=b.sum(1).tolist(),
                        first_pct=100*a[:,:,0].mean().item(),triple_pct=100*b[:,:,0].mean().item(),
                        paired_pp=[100*d.mean().item(),*np.percentile(sims*100,[2.5,97.5]).tolist()])
                rows[key]=row
    return rows
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify',action='store_true')
    if cli.parse_args().verify:
        assert summarize()==load(HERE/'summary.json')
        print('Reproduced all four SQL reward comparisons.')
    else:
        train()
        report=summarize()
        dump(HERE/'summary.json',report,pretty=True)
        for k,r in report.items():print(k,r['first_strict'],r['triple_strict'],r['test']['paired_pp'],r['stress']['paired_pp'])
