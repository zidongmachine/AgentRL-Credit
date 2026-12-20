"""Sensitivity of the 64-example terminal GRPO run to the choice of SQL worlds."""
from ablate import *
from itertools import combinations
def masks():
    records=list(verified('online'))
    x=np.array([r['values'] for r in records])
    y=np.array([r['gold'] for r in records])
    hit=np.abs(x-y[:,None,:])<1e-6
    assert hit.shape==(3072,32,3)
    checks={''.join('ABC'[k] for k in pair):hit[:,:,pair].all(-1)
            for n in range(1,4) for pair in combinations(range(3),n)}
    pick=np.random.default_rng(3179).permutation(np.repeat(np.arange(3),1024))
    checks['random']=hit[np.arange(len(records)),:,pick]
    batch=Batch.pack(records)
    assert np.array_equal(batch.first.numpy(),checks['A']) and np.array_equal(batch.wins.numpy(),checks['ABC'])
    return batch,checks
def train_more():
    torch.set_num_threads(2)
    online,checks=masks()
    feats=Features.from_cache()
    splits={s:Batch.pack(list(verified(s))) for s in SPLITS}
    scores={};meta={}
    with np.load(HERE/'hits.npz') as z:
        for k,v in [('A','one'),('ABC','three')]:
            scores[k]=np.stack([z['few_grpo_'+s+'_'+v][:,:,0] for s in SPLITS])
    for key,mask in checks.items():
        if key in scores:continue
        batch=replace(online,wins=torch.from_numpy(mask))
        hits=[]
        for seed in SEEDS:
            model=ActionHead(feats,seed)
            model.restore(WORK/f'training/{seed}/dose_64_sft.pt')
            path=WORK/f'verifier/{seed}/world_{key}.npz'
            log=train_rl(model,batch,seed,'grpo',path)
            assert log['updates']==384 and log['retained']==24576
            model.save(path.with_suffix('.pt'))
            hits.append(np.stack([evaluate(model,data)[2].strict.flatten().numpy() for data in splits.values()]))
        scores[key]=np.stack(hits,axis=1)
        print(key,scores[key].mean((1,2)))
    np.savez_compressed(HERE/'worlds.npz',**scores,**{'mask_'+k:v for k,v in checks.items()})
def check():
    report={}
    with np.load(HERE/'worlds.npz') as z:
        assert np.array_equal(z['mask_A']&z['mask_B']&z['mask_C'],z['mask_ABC'])
        for k in ['AB','BC','AC']:
            assert np.array_equal(z['mask_'+k],z['mask_'+k[0]]&z['mask_'+k[1]])
        for key in ['A','B','C','random','AB','AC','BC','ABC']:
            mask=z['mask_'+key]
            y=z[key]
            assert y.shape==(2,5,1536) and mask.shape==(3072,32)
            assert (~z['mask_ABC']|mask).all()
            report[key]=dict(ambiguous=int((mask.sum(1)>1).sum()),matched=int(mask.sum()),
                             test=100*y[0].mean().item(),stress=100*y[1].mean().item(),seeds=y.sum(2).tolist())
    return report
if __name__=='__main__':
    if '--verify' in sys.argv:
        assert check()==load(HERE/'worlds.json')
        print('All SQL world sensitivity results reproduced.')
    else:
        train_more()
        report=check()
        dump(HERE/'worlds.json',report,pretty=True)
        for k,v in report.items():print(k,v['ambiguous'],round(v['test'],2),round(v['stress'],2))
