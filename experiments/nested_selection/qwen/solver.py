"""Numerical routines extracted unchanged from the archived research source."""

import numpy as np

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))

def fit_batch(x, y, valid, cs):
    """Weighted SUM log-loss + L2/(2*C); every candidate fitted independently."""
    x, y, valid = np.asarray(x,float), np.asarray(y,float), np.asarray(valid,float)
    mu, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    a = np.concatenate([np.ones((*x.shape[:2],1)), (x-mu)/scale], axis=2)
    b = np.concatenate([np.ones((*valid.shape[:2],1)), (valid-mu)/scale], axis=2)
    n, candidates, dim = a.shape
    if len(np.unique(y)) != 2:
        return np.full((len(valid),candidates), y.mean()), {'single_class':True, 'prior':float(y.mean())}
    w = np.where(y == 1, n/(2*y.sum()), n/(2*(n-y.sum())))
    penalty = np.zeros((candidates,dim)); penalty[:,1:] = 1/np.asarray(cs)[:,None]
    coef = np.zeros((candidates,dim))
    def objective(v):
        z = np.einsum('ncd,cd->nc', a, v)
        return (w[:,None]*(np.logaddexp(0,z)-y[:,None]*z)).sum(axis=0)+.5*(penalty*v*v).sum(axis=1)
    for iteration in range(150):
        p = sigmoid(np.einsum('ncd,cd->nc', a, coef))
        grad = np.einsum('ncd,nc->cd',a,w[:,None]*(p-y[:,None]))+penalty*coef
        if np.max(np.abs(grad)) < 1e-10:
            break
        hess = np.einsum('ncd,nce,nc->cde',a,a,w[:,None]*p*(1-p))
        hess += np.eye(dim)[None,:,:]*penalty[:,None,:]
        step = np.linalg.solve(hess,grad[:,:,None])[:,:,0]
        old, factor = objective(coef), np.ones(candidates)
        for _ in range(40):
            trial = coef-factor[:,None]*step
            bad = objective(trial) > old+1e-12
            if not bad.any():
                break
            factor[bad] *= .5
        else:
            raise RuntimeError('Newton line search failed')
        coef = trial
    else:
        raise RuntimeError('Newton did not converge')
    return sigmoid(np.einsum('ncd,cd->nc',b,coef)), {
        'single_class':False, 'mean':mu.tolist(), 'scale':scale.tolist(), 'coef':coef.tolist(),
        'iterations':iteration, 'gradient_max':float(np.max(np.abs(grad)))}

def feature_matrix(cfg, inputs, items=None):
    dynamic = items is not None
    included = [x for x in inputs if x['label'] is not None and
                (not dynamic or items[x['case_id']]['non_eos_tokens'] > 0)]
    require(len(included)>=4 and len({x['label'] for x in included})==2, 'Insufficient known-label common cohort')
    arrays, candidates = [], []
    methods = ['L_tokens','F_norm']+(['Delta64','F_norm+Delta64'] if dynamic else [])
    for method in methods:
        for layer in ([None] if method=='L_tokens' else cfg['blocks']):
            values=[]
            for x in included:
                p = items[x['case_id']]['norm_prompt'] if dynamic else x['static_norm']
                if method=='L_tokens': v=[np.log1p(len(x['native_token_ids'])),0.]
                elif method=='F_norm': v=[p[layer],0.]
                else:
                    d=np.log(items[x['case_id']]['norm_prefix'][layer]+1e-12)-np.log(p[layer]+1e-12)
                    v=[d,0.] if method=='Delta64' else [p[layer],d]
                values.append(v)
            for c in cfg['evaluation']['C_grid']:
                arrays.append(values); candidates.append({'method':method,'layer':layer,'C':c})
    x=np.moveaxis(np.asarray(arrays,float),0,1)
    require(np.isfinite(x).all(), 'Nonfinite features')
    return included, x, candidates

def metrics(y, p):
    y, p = np.asarray(y,int), np.asarray(p,int)
    tp, tn = int(((y==1)&(p==1)).sum()), int(((y==0)&(p==0)).sum())
    fp, fn = int(((y==0)&(p==1)).sum()), int(((y==1)&(p==0)).sum())
    require(tp+fn > 0 and tn+fp > 0, 'Balanced accuracy requires both labels')
    return {'n':len(y), 'correct':int((y==p).sum()), 'accuracy':float((y==p).mean()),
            'balanced_accuracy':.5*(tp/(tp+fn)+tn/(tn+fp)), 'tp':tp,'tn':tn,'fp':fp,'fn':fn}

def loss(y, p, eps):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, int)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))

def candidate_policies(candidates):
    policies = {}
    for j,c in enumerate(candidates):
        fixed = c['method'] if c['layer'] is None else f"{c['method']}/layer_{c['layer']:02d}"
        policies.setdefault(fixed, []).append(j)
        if c['layer'] is not None:
            policies.setdefault(c['method']+'/inner_layer_C', []).append(j)
    return policies

def select(y, p, choices, candidates):
    if len(set(y)) < 2:
        return min(choices, key=lambda j:(candidates[j]['C'], candidates[j]['layer'] or 0)), None, None
    pred = p >= .5
    ba = .5*(pred[y==1].mean(axis=0)+(~pred[y==0]).mean(axis=0))
    ll = loss(y[:,None],p,1e-12).mean(axis=0)
    best=max(ba[j] for j in choices)
    eligible=[j for j in choices if ba[j]>=best-1e-12]
    chosen=min(eligible,key=lambda j:(ll[j],candidates[j]['C'],candidates[j]['layer'] or 0))
    return chosen,float(ba[chosen]),float(ll[chosen])
