"""Refit Table 2 from frozen 64-token scalar features and grouped splits."""
import csv
import hashlib
import json
import platform
import argparse
import gzip
import importlib
import tempfile
import scipy
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
COMMON = [.1, 1., 10.]
LAYERS = {'Skywork':27, 'OLMo':5, 'Qwen':11, 'DeepSeek':28}
METHODS = [('baseline', 'majority'), ('baseline', 'length'), ('baseline', 'B')] + [(scope, feature) for scope in ('adaptive','fixed') for feature in ('F','D','F+D')]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(name, rows):
    with (OUT/name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)

def select(params, probs, labels):
    """Select using pooled inner validation rows, with one common probability threshold."""
    tol = 1e-12
    clipped = np.clip(probs, tol, 1-tol)
    loss = -np.where(labels[:, None], np.log(clipped), np.log1p(-clipped)).mean(axis=0)
    pred = probs >= 0.5
    assert labels.any() and (~labels).any()
    ba = (pred[labels].mean(axis=0) + (~pred[~labels]).mean(axis=0)) / 2
    top = np.flatnonzero(ba.max() - ba <= tol)
    tied = top[loss[top] - loss[top].min() <= tol]
    k = min(tied, key=lambda i: (params[i][1], params[i][0]))
    top_layers = sorted({params[i][0] for i in top})
    return k, ba[k], loss[k], top_layers

def score(rows):
    pairs = Counter((r['label'],r['prediction']) for r in rows)
    tp,tn,fp,fn = (pairs[i] for i in ((1,1),(0,0),(0,1),(1,0)))
    return dict(n=len(rows), correct=tp+tn, accuracy=(tp+tn)/len(rows), BA=(tp/(tp+fn)+tn/(tn+fp))/2,tp=tp,tn=tn,fp=fp,fn=fn)

def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path, help='New, non-existing output directory')
    parser.add_argument('--inputs',type=Path,help='Reconstructed input directory (verified against frozen values and predictions)')
    args=parser.parse_args()
    if not __debug__: raise RuntimeError('Do not use -O: verification must be enabled')
    if args.out is None:
        parent=PACKAGE/'outputs'/'h2-table'; parent.mkdir(parents=True,exist_ok=True)
        OUT=Path(tempfile.mkdtemp(prefix='run-',dir=parent))
    else:
        OUT=args.out.resolve(); OUT.mkdir(parents=True,exist_ok=False)
    hashes=json.loads((HERE/'input_manifest.json').read_text())['sha256']
    results=[]; cases=[]; top_by_fold={}
    for model,fixed_layer in LAYERS.items():
        fit=importlib.import_module(model.lower()+'_solver').fit_batch
        path=HERE/'inputs'/f'{model}.json.gz'; assert digest(path)==hashes[path.name]
        d=json.loads(gzip.decompress(path.read_bytes())); ids,groups,folds=d['ids'],d['groups'],d['folds']
        if args.inputs:
            newpath=args.inputs/path.name
            candidate=json.loads(gzip.decompress(newpath.read_bytes()))
            for key in ('ids','groups','labels','folds'): assert candidate[key]==d[key]
            for key in ('F','D','B'): np.testing.assert_allclose(candidate[key],d[key],rtol=0,atol=1e-10)
            hashes['reconstructed/'+path.name]=digest(newpath)
            d=candidate
        F,D,B=map(np.array,(d['F'],d['D'],d['B'])); L=B[:,0]; y=np.array(d['labels'],bool)
        assert len(ids)==len(set(ids))==len(y) and F.shape==D.shape
        splits=[]
        for f in folds:
            tr,te=f['train'],f['test']; inn=[(s['train'],s['valid']) for s in f['inner']]
            for a,b,whole in [(tr,te,list(range(len(y))))]+[(a,b,tr) for a,b in inn]:
                assert sorted(a+b)==sorted(whole) and {groups[i] for i in a}.isdisjoint(groups[i] for i in b)
            assert sorted(i for _,v in inn for i in v)==sorted(tr); splits.append((tr,te,inn))
        assert sorted(i for _,te,_ in splits for i in te)==list(range(len(y)))
        for scope,method in METHODS:
            layers=range(F.shape[1]) if scope=='adaptive' else [fixed_layer] if scope=='fixed' else [-1]
            params=[(layer,float(c)) for layer in layers for c in COMMON]
            if method!='majority':
                def columns(layer):
                    if method=='B': return B
                    if method=='length': return L[:,None]
                    return np.column_stack(([F[:,layer]] if 'F' in method else [])+([D[:,layer]] if 'D' in method else []))
                x=np.stack([columns(layer) for layer,c in params],axis=1)
                cs=np.array([c for _,c in params]); assert np.isfinite(x).all()
                @lru_cache(None)
                def fitted(train):
                    train=list(train); return fit(x[train],y[train],x,cs)[0]
            rows=[]
            for fold,(tr,te,inn) in enumerate(splits):
                if method=='majority':
                    pr=np.repeat(y[tr].mean(),len(te)); pred=(pr>.5); layer=c=t=ba=loss=''
                else:
                    pool=np.full((len(y),len(params)),np.nan)
                    for a,b in inn: pool[b]=fitted(tuple(a))[b]
                    assert np.isfinite(pool[tr]).all()
                    k,ba,loss,top_layers=select(params,pool[tr],y[tr]); layer,c=params[k]; t=0.5
                    top_by_fold[model,scope,method,fold]=json.dumps(top_layers) if scope=='adaptive' else '' 
                    pr=fitted(tuple(tr))[te,k]; pred=pr>=t
                for i,p,h in zip(te,pr,pred,strict=True):
                    r=dict(model=model,scope=scope,method=method,case_id=ids[i],group=groups[i],fold=fold,label=int(y[i]),prediction=int(h),probability=float(p),layer=layer if layer!=-1 else '',C=c,threshold=t,inner_BA=ba,inner_logloss=loss)
                    rows.append(r)
            if method!='majority': fitted.cache_clear()
            results.append(dict(model=model,scope=scope,method=method,**score(rows), logloss=float(-np.mean([np.log(np.clip(r['probability'],1e-12,1-1e-12)) if r['label'] else np.log1p(-np.clip(r['probability'],1e-12,1-1e-12)) for r in rows])))); cases+=rows
        print(model,'passed',flush=True)
    assert len(cases)==(12+9+12+141)*9 and len(results)==36
    write('table2.csv',results); write('per_case.csv',cases)
    selections=[{k:r[k] for k in ('model','scope','method','fold','layer','C','threshold','inner_BA','inner_logloss')} for r in cases if r['method']!='majority']
    unique={tuple(r[k] for k in ('model','scope','method','fold')):r for r in selections}; assert all(unique[tuple(r[k] for k in ('model','scope','method','fold'))]==r for r in selections)
    for key, row in unique.items(): row['top_BA_layers'] = top_by_fold[key]
    write('per_fold.csv',list(unique.values()))
    # Read the approved predictions only after all fits, selections and scores are complete.
    ref=list(csv.DictReader(gzip.decompress((HERE/'expected.csv.gz').read_bytes()).decode().splitlines()))
    assert len(ref)==len(cases)
    for r,expected in zip(cases,ref,strict=True):
        for key in expected:
            if key=='probability': assert abs(float(expected[key])-r[key])<1e-8
            else: assert str(r[key])==expected[key], (key,r,expected)
    lookup={(r['model'],r['scope'],r['method']):r for r in results}
    lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Method & Skywork & OLMo & Qwen & DeepSeek '+chr(92)*2]; last=None
    for scope,m in METHODS:
        if scope!=last:
            title={'baseline':'Baselines (no activations)','adaptive':'Layer selected within training folds','fixed':'Fixed layer on development questions (27 / 5 / 11 / 28)'}[scope]
            lines.extend([r'\midrule',r'\multicolumn{5}{l}{\textit{'+title+'}} '+chr(92)*2]); last=scope
        cells=[{'majority':'Majority','length':'Prompt length','B':'Prompt-only $B$'}.get(m,'$'+m+'$')]
        for model in LAYERS:
            r=lookup[model,scope,m]; cells.append(f"{r['correct']}/{r['n']} ({100*r['accuracy']:.1f}, {100*r['BA']:.1f})")
        lines.append(' & '.join(cells)+' '+chr(92)*2)
    (OUT/'main_table.tex').write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n',encoding='utf8')
    info=dict(verified_predictions=len(cases),cells=len(results),fold_selections=len(unique),candidate_C=COMMON,inputs=hashes,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,code_sha256={f.name:digest(f) for f in HERE.glob('*.py')},reference_sha256=digest(HERE/'expected.csv.gz'))
    (OUT/'audit.json').write_text(json.dumps(info,indent=2)); print('PASS:',len(cases),'predictions;',len(results),'cells;',OUT)

if __name__=='__main__': main()

