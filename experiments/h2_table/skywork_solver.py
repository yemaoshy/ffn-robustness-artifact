"""Frozen numerical routines from skywork_feature_screen.py."""
import numpy as np
from scipy.special import expit

def fit_batch(x, y, valid, cs):
    """Independent balanced L2 logistic models; x = rows x candidates x dimensions.

    Objective is weighted SUM logistic loss + ||coef||^2/(2*C).
    Intercept unpenalized; all scaling fitted on this training subset only.
    """
    x, y, valid = np.asarray(x,float), np.asarray(y,float), np.asarray(valid,float)
    mu, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    a = np.concatenate([np.ones((*x.shape[:2],1)), (x-mu)/scale], axis=2)
    b = np.concatenate([np.ones((*valid.shape[:2],1)), (valid-mu)/scale], axis=2)
    n, candidates, dim = a.shape
    if len(np.unique(y)) != 2:
        # Recorded deterministic fallback; never use held-out labels to repair a split.
        score = np.repeat(np.full((len(valid),1), y.mean()), candidates, axis=1)
        return score, {'one_class':True, 'mean':mu.tolist(), 'scale':scale.tolist()}
    w = np.where(y == 1, n/(2*y.sum()), n/(2*(n-y.sum())))
    penalty = np.zeros((candidates,dim)); penalty[:,1:] = 1/np.asarray(cs)[:,None]
    coef = np.zeros((candidates,dim))
    def objective(v):
        logits = np.einsum('ncd,cd->nc', a, v)
        return np.sum(w[:,None]*(np.logaddexp(0,logits)-y[:,None]*logits),axis=0)+.5*np.sum(penalty*v*v,axis=1)
    for iteration in range(80):
        p = expit(np.einsum('ncd,cd->nc', a, coef))
        grad = np.einsum('ncd,nc->cd',a,w[:,None]*(p-y[:,None]))+penalty*coef
        if np.max(np.abs(grad)) < 1e-9:
            break
        hess = np.einsum('ncd,nce,nc->cde',a,a,w[:,None]*p*(1-p))
        hess += np.eye(dim)[None,:,:]*penalty[:,None,:]
        step = np.linalg.solve(hess,grad[:,:,None])[:,:,0]
        old = objective(coef)
        factor = np.ones(candidates)
        for _ in range(30):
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
    return expit(np.einsum('ncd,cd->nc',b,coef)), {'one_class':False, 'mean':mu.tolist(),
        'scale':scale.tolist(), 'coef':coef.tolist(), 'iterations':iteration, 'gradient_max':float(np.max(np.abs(grad)))}
