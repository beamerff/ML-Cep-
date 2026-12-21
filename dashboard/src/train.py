import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import wfdb, numpy as np, pandas as pd, joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix,average_precision_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from time import perf_counter as clock
from scipy.stats import wilcoxon

base=Path(__file__).resolve().parents[1]
root=base/'data'
import json,hashlib,platform,sys
from importlib.metadata import version
def check_files():
    manifest=json.loads((base/'src/hashes.json').read_text())
    for name,h in manifest.items():
        path=root/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=h:
            raise ValueError(f"Restore dataset with src/download.py: {name}")

def features(rec,mode="clean",history=8,start=9):
    path=str(root/rec)
    r=wfdb.read_record(path,layout='uniform').to_legacy_record()
    a=wfdb.read_annotations(path,annotator='atr')
    x=r.p_signal[:,r.sig_name.index('MLII')]
    if r.fs!=360 or not np.isfinite(x).all(): raise ValueError(rec)
    rng=np.random.default_rng(8000+int(rec))
    if mode=='noise': x=x+rng.normal(0,.05,len(x))
    mask=np.isin(a.symbol,list('NLRBAaJSVErFejnQ/ f'.replace(' ','')))
    t=a.sample[mask]
    labels=np.array(a.symbol)[mask]
    if len(t)<start+history+1 or np.any(np.diff(t)<=0): raise ValueError(rec)
    if mode=='jitter':
        t=t+np.clip(rng.integers(-5,6,len(t)),np.minimum(0,36-t),np.maximum(0,len(x)-54-t))
    rr=np.diff(t)/360
    i=np.where((np.arange(len(t))>=start)&(t+54<=len(x))&(t>=36))[0]
    if mode=='jitter':
        # Preserve the clean eligibility mask, including incomplete trailing beats.
        orig=a.sample[mask]
        i=np.where((np.arange(len(orig))>=start)&(orig+54<=len(x))&(orig>=36))[0]
    w=x[t[i,None]+np.arange(-36,54)]
    w-=np.median(w,axis=1)[:,None]
    bins=w.reshape(-1,10,9).mean(2)
    shape=np.column_stack([bins,w.min(1),w.max(1),w.std(1),abs(np.diff(w)).mean(1)])
    j=np.arange(history,len(i))
    hist=j[:,None]-np.arange(1,history+1)
    d=abs(bins[j]-np.median(bins[hist],1))
    interval=rr[i-1]
    ratio=interval[j]/np.median(interval[hist],1)
    return np.column_stack([shape[j],interval[j],d.mean(1),d.max(1),ratio,abs(ratio-1)]),labels[i[j]],a.sample[mask][i[j]],np.sum(labels[:start+history]=="V"),len(labels),np.sum(t+54>len(x))

records=sorted(n[:3] for n in json.loads((base/'src/hashes.json').read_text()) if n.endswith('.atr') and int(n[:3]) not in (102,104,107,217))
assert len(records)==44
def dataset(**kwargs):
    parts=[features(k,**kwargs) for k in records]
    rec=np.repeat(records,[len(p[1]) for p in parts])
    samples=np.concatenate([p[2] for p in parts])
    X=np.vstack([p[0] for p in parts])
    symbols=np.concatenate([p[1] for p in parts])
    y=np.isin(symbols,['V','E','r']).astype(int)
    g=np.repeat([201 if k=='202' else int(k) for k in records],[len(p[1]) for p in parts])
    return X,symbols,y,g,rec,samples,parts

if __package__:
    from .config import settings, depths
else:
    from config import settings, depths

def main(config):
    base_seed=config['seed']
    penalty=config['penalty']
    history=config['history']
    candidates=depths(config['depth'])
    check_files()
    print('Extracting 19 features per beat',flush=True)
    for folder in ['models','results']: Path(folder).mkdir(exist_ok=True)
    X,symbols,y,g,rec,samples,parts=dataset(history=history)
    print('eligible before exclusion',sum(p[4] for p in parts),'warmup V',sum(p[3] for p in parts),'trailing',sum(p[5] for p in parts))
    shifts={}
    for mode in ['noise','jitter']:
        print('Preparing',mode,flush=True)
        alt=dataset(mode=mode,history=history)
        if not np.array_equal(samples,alt[5]): raise ValueError(mode)
        shifts[mode]=alt[0]
    search=[]; scores=[]; controls=[]; perturb=[]; permutations=[]
    print(pd.Series(symbols).value_counts(),X.shape,flush=True)
    splits=[]
    importance=[]
    rows=[]
    pred=[]
    for fold,(dev,test) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=base_seed).split(X,y,g)):
        a,b=next(StratifiedGroupKFold(4,shuffle=True,random_state=base_seed+31+fold).split(X[dev],y[dev],g[dev]))
        train,val=dev[a],dev[b]
        assert not set(g[train])&set(g[val]) and not set(g[dev])&set(g[test])
        for role,indices in [('train',train),('validation',val),('test',test)]:
            for patient,count in zip(*np.unique(g[indices],return_counts=True)):
                splits.append([fold,role,patient,count])
        rng=np.random.default_rng(fold)
        noisy=X[test]+rng.normal(size=X[test].shape)*X[train].std(0)*.2
        for name in ['Stump','Gaussian','Logistic','Forest','Shape','Timing','Joint']:
            for mf,seed in ([('sqrt',base_seed),(3,base_seed),(4,base_seed),(4,base_seed+29),(4,base_seed+49)] if name in ['Forest','Shape','Timing','Joint'] else [('sqrt',base_seed)]):
                print(f'Fold {fold+1}/5 | {name} | features {mf}, seed {seed}',flush=True)
                cols=list(range(15))
                if name in ['Shape','Joint']: cols.extend([15,16])
                if name in ['Timing','Joint']: cols.extend([17,18])
                best=np.inf
                for k in range(2):
                    model={'Stump':DecisionTreeClassifier(max_depth=1,min_samples_leaf=[50,500][k],random_state=base_seed),
                           'Gaussian':GaussianNB(var_smoothing=[1e-6,.01][k]),
                           'Logistic':make_pipeline(StandardScaler(),LogisticRegression(alpha=[100.,1.][k],max_iter=500))}.get(name,RandomForestClassifier(n_estimators=config['trees'],max_depth=candidates[k],min_samples_leaf=15,max_features=mf,random_state=seed))
                    start=clock()
                    model.fit(X[train][:,cols],y[train])
                    elapsed=clock()-start
                    s=model.predict_proba(X[val][:,cols])[:,1]
                    for h in np.arange(1,101)/100:
                        loss=np.sum(np.where(y[val],penalty*(s<h),s>=h))
                        fn=int(np.sum((s<h)&(y[val]==1)))
                        search.append([fold,name,mf,seed,k,h,fn,loss-penalty*fn,loss])
                        if loss<best:
                            best,m,threshold,fit,choice=loss,model,h,elapsed,k
                if mf!='sqrt':
                    flags=m.predict_proba(X[test][:,cols])[:,1]>=threshold
                    tn,fp,fn,tp=confusion_matrix(y[test],flags,labels=[0,1]).ravel()
                    controls.append([fold,name,mf,seed,choice,threshold,tn,fp,fn,tp,(penalty*fn+fp)*1000/len(test)])
                    continue
                file=Path(f'models/{name}{fold}.joblib')
                joblib.dump((m,cols,threshold),file,compress=3)
                z=X[test][:,cols]
                start=clock()
                score=m.predict_proba(z)[:,1]
                latency=(clock()-start)*1e6/len(test)
                def metrics(s):
                    tn,fp,fn,tp=confusion_matrix(y[test],s>=threshold,labels=[0,1]).ravel()
                    return [tp/max(tp+fp,1),tp/(tp+fn),2*tp/(2*tp+fp+fn),average_precision_score(y[test],s),(penalty*fn+fp)*1000/len(test),tn,fp,fn,tp]
                scores.append(pd.DataFrame(dict(model=name,record=rec[test],sample=samples[test],fold=fold,truth=y[test],score=score,flag=(score>=threshold).astype(int))))
                stress=metrics(m.predict_proba(noisy[:,cols])[:,1])
                rows.append([name,fold,choice,threshold,*metrics(score),stress[4],stress[2],fit,file.stat().st_size/1024,latency])
                with open('progress.csv','a') as out:
                    print(*rows[-1], sep=',',file=out)
                if name=='Joint':
                    for mode,raw in shifts.items():
                        perturb.append([fold,mode,*metrics(m.predict_proba(raw[test][:,cols])[:,1])])
                    for block,idx in [('Waveform',slice(0,14)),('Raw RR',slice(14,15)),('Shape history',slice(15,17)),('Timing history',slice(17,19))]:
                        for rep in range(10):
                            shuffled=z.copy()
                            shuffled[:,idx]=z[np.random.default_rng(100+fold+5*rep).permutation(len(z)),idx]
                            alt=metrics(m.predict_proba(shuffled)[:,1])
                            permutations.append([fold,block,rep,metrics(score)[3]-alt[3],alt[4]-metrics(score)[4]])
                    pred.append(pd.DataFrame(dict(record=rec[test],sample=samples[test],group=g[test],fold=fold,symbol=symbols[test],truth=y[test],flag=(score>=threshold).astype(int),score=score)))
        print(fold,flush=True)
    df=pd.DataFrame(rows,columns='model fold choice threshold P R F1 AP cost TN FP FN TP stress noisyF fit KiB us'.split())
    pd.DataFrame(splits,columns=['fold','role','patient','beats']).to_csv('results/splits.csv',index=False)
    perm=pd.DataFrame(permutations,columns='fold block rep AP_drop cost_increase'.split())
    perm.to_csv('results/permutations.csv',index=False)
    perm.groupby(['fold','block'])[['AP_drop','cost_increase']].mean().reset_index().to_csv('results/importance.csv',index=False)
    pd.DataFrame(search,columns='fold model m seed choice threshold FN FP loss'.split()).to_csv('results/search.csv',index=False)
    pd.DataFrame(controls,columns='fold model m seed choice threshold TN FP FN TP cost'.split()).to_csv('results/controls.csv',index=False)
    pd.DataFrame(perturb,columns='fold mode P R F1 AP cost TN FP FN TP'.split()).to_csv('results/perturb.csv',index=False)
    pd.concat(scores).to_csv('results/scores.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
    df.to_csv('results/folds.csv',index=False)
    pd.concat(pred).to_csv('results/beats.csv.gz',index=False)
    c=df.pivot(index='fold',columns='model',values='cost')
    print(df.groupby('model').mean().round(3).to_string(),wilcoxon(c.Forest,c.Joint))

if __name__=='__main__':
    import tempfile
    (base/'runs').mkdir(exist_ok=True)
    os.chdir(tempfile.mkdtemp(prefix='run-',dir=base/'runs'))
    print(Path.cwd(),flush=True)
    config=settings(json.loads(sys.argv[1]) if len(sys.argv)>1 else {})
    Path('config.json').write_text(json.dumps(config,indent=2))
    main(config)
    Path('complete').touch()


