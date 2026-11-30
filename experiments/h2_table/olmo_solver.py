"""Frozen numerical routines from olmo_fixed_delta_probe.py."""
import numpy as np
from scipy.special import expit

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
