import numpy as np
from numba import njit
from scipy.optimize import minimize

from settings import CFG

BUY, SELL = CFG["buy"], CFG["sell"]


def check(w, cap=1.):
    if (not np.isfinite(w).all() or w.min()<0 or w.max()>cap+1e-8 or
            abs(w.sum()-1)>1e-8):
        raise SystemExit(f"权重异常 min={w.min()} max={w.max()} sum={w.sum()} cap={cap}")


def ce(r, gamma=5):
    wealth = 1+np.asarray(r)
    if not np.isfinite(wealth).all() or wealth.min()<=0:
        raise SystemExit("效用定义域异常")
    return np.mean(wealth**(1-gamma))**(1/(1-gamma))-1


def drift(w, y):
    v = w*(1+y)
    v /= v.sum()
    check(v)
    return v


def trades(w, prior):
    # 前期出池股在当前向量中省略，卖出额要补回其全部漂移权重。
    diff = w-prior
    buy = np.maximum(diff,0).sum()
    sell = np.maximum(-diff,0).sum() + 1-prior.sum()
    return BUY*buy+SELL*sell, (buy+sell)/2


@njit
def shifted(v, cap):
    if not np.isfinite(cap) or cap*len(v) < 1.-1e-12:
        raise ValueError("上限不可行")
    for x in v:
        if not np.isfinite(x):
            raise ValueError("投影输入必须有限")
    m = max(1, min(len(v), int(np.ceil(1./cap-1e-12))))
    k = len(v)-m
    values = np.asarray(v, dtype=np.float64)
    return values - np.partition(values, k)[k]


@njit
def _project(v, h, cap, cost, buy_side):
    # 分位平移后，买入侧用 offset + cost 作变量，卖出侧直接用 offset。
    lo, hi = (-cap if buy_side else -cost), 0.
    tau = (lo+hi)*.5
    out = np.empty_like(v)
    for _ in range(120):
        n, total = 0, 0.
        for i in range(len(v)):
            if h is None:
                z = v[i]-tau
                moving = True
            else:
                if buy_side:
                    buy = v[i]-tau
                    sell = buy+cost
                else:
                    sell = v[i]-tau
                    buy = v[i]-(tau+cost)
                z = min(sell, max(h[i], buy))
                moving = sell<h[i] or buy>h[i]
            out[i] = max(0., min(z, cap))
            total += out[i]
            n += moving and 0<z<cap
        if abs(total-1.) < 2e-14:
            break
        if total>1:
            lo = tau
        else:
            hi = tau
        candidate = tau+(total-1)/n if n else lo
        nxt = candidate if lo<candidate<hi else (lo+hi)*.5
        if nxt==tau or nxt==lo or nxt==hi:
            break
        tau = nxt
    if abs(total-1.) >= 1e-10:
        if h is None:
            raise ValueError("单纯形投影精度不足")
        raise ValueError("成本投影精度不足")
    return out


@njit
def simplex(v, cap):
    return _project(shifted(v, cap), None, cap, 0., True)


def policy(x,b,theta,cap):
    v = b+x[:,:len(theta)]@theta/len(b)
    if cap:
        w = simplex(v,cap)
    else:
        w = v.clip(min=0)
        w /= w.sum()
    check(w,cap or 1.)
    return w


@njit
def utility_gradient(v, b, y, ends, prev, gamma, mult, cap):
    # prev[i] 指向同一股票上月的位置。全仓下买卖额相等，买入额已计入出池资金。
    w = np.empty_like(v)
    grad = np.zeros_like(v)
    obj = 0.
    last, gross = 0, 1.
    prior_scale = 1.
    for t in range(len(ends)-1):
        s,e = ends[t],ends[t+1]
        for i in range(s,e):
            if not np.isfinite(v[i]):
                return np.inf,np.zeros_like(v)
        scale = 1.
        if cap:
            w[s:e] = simplex(v[s:e],cap)
        else:
            scale = 0.
            for i in range(s,e):
                scale += max(v[i],0.)
            if scale<=1e-15 or not np.isfinite(scale):
                return np.inf,np.zeros_like(v)
            for i in range(s,e):
                w[i] = max(v[i],0.)/scale
        ret,cost,total = 0.,0.,0.
        for i in range(s,e):
            ret += w[i]*y[i]
            total += w[i]
            if mult:
                j = prev[i]
                hold = b[i] if t==0 else (w[j]*(1+y[j])/gross if j>=0 else 0.)
                cost += max(w[i]-hold,0.)
        if not np.isfinite(total):
            return np.inf,np.zeros_like(v)
        if abs(total-1)>1e-8:
            raise ValueError("权重异常")
        fee = mult*(BUY+SELL)
        wealth = 1+ret-fee*cost
        if wealth<=1e-8 or not np.isfinite(wealth):
            return np.inf,np.zeros_like(v)
        obj -= wealth**(1-gamma)/(1-gamma)
        factor = -wealth**(-gamma)
        correction = 0.
        for i in range(s,e):
            grad[i] = factor*y[i]
            if mult:
                j = prev[i]
                hold = b[i] if t==0 else (w[j]*(1+y[j])/gross if j>=0 else 0.)
                if w[i]>hold:
                    grad[i] -= factor*fee
                    if t>0 and j>=0:
                        grad[j] += factor*fee*(1+y[j])/gross
                        correction += factor*fee*hold
        if t:
            for j in range(last,s):
                grad[j] -= correction*(1+y[j])/gross
            backprop(w,grad,last,s,prior_scale,cap)
        last,gross,prior_scale = s,1+ret,scale
    backprop(w,grad,last,e,prior_scale,cap)
    return obj,grad


@njit
def backprop(w,grad,s,e,scale,cap):
    offset,n = 0.,0
    for i in range(s,e):
        if cap:
            if 0<w[i]<cap:
                offset += grad[i]
                n += 1
        else:
            offset += w[i]*grad[i]
    if cap and n:
        offset /= n
    for i in range(s,e):
        if w[i]>0 and (not cap or w[i]<cap):
            grad[i] = (grad[i]-offset)/(scale*(e-s))
        else:
            grad[i] = 0.

class Objective:
    def __init__(self, frames, k):
        self.ends = np.cumsum([0]+[len(f) for f in frames])
        self.x = np.ascontiguousarray(np.vstack([f.iloc[:,:k].to_numpy() for f in frames]))
        self.linear = self.x/np.repeat(np.diff(self.ends),np.diff(self.ends))[:,None]
        self.b = np.concatenate([f.bench.to_numpy() for f in frames])
        self.y = np.concatenate([f.y.to_numpy() for f in frames])
        self.prev = np.full(len(self.b),-1,dtype=np.int64)
        for t in range(1,len(frames)):
            loc = frames[t-1].index.get_indexer(frames[t].index)
            self.prev[self.ends[t]:self.ends[t+1]] = np.where(loc<0,-1,loc+self.ends[t-1])

    def evaluate(self,theta,gamma,lam,mult,cap):
        v = self.b+self.linear@theta
        val,g = utility_gradient(v,self.b,self.y,self.ends,self.prev,gamma,mult,cap)
        n = len(self.ends)-1
        return val/n+.5*lam*(theta@theta), self.x.T@g/n+lam*theta

    def fit(self,start,*params):
        res = minimize(self.evaluate,start,args=params,jac=True,method="L-BFGS-B",
                       options=dict(ftol=1e-12,gtol=1e-8,maxls=50,maxiter=300))
        if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
            raise SystemExit("优化结果非有限")
        return res


def covariance(r):
    # 样本协方差 S=X'X/n。通过 XX' 计算 tr(S²)，保留低秩项和对角项。
    n,p = r.shape
    cnt = np.isfinite(r).sum(axis=0)
    ok = cnt>=120
    if not ok.any():
        raise ValueError("没有满足有效交易日要求的股票")
    z = np.where(np.isfinite(r[:,ok]),r[:,ok],np.nan)
    z = np.nan_to_num(z-np.nanmean(z,axis=0))*np.sqrt(n/cnt[ok])
    m = z.shape[1]
    gram = z@z.T
    mu = gram.trace()/(n*m)
    norm = np.sum(gram**2)/n**2
    beta = (np.sum(gram.diagonal()**2)/n-norm)/(m*n)
    delta = norm/m-mu**2
    shrink = np.clip(beta/delta,0.,1.) if delta>0 else 1.
    diag = np.full(p,21*mu*shrink)
    diag[~ok] = np.median(diag[ok]+21*(1-shrink)*np.mean(z**2,axis=0))
    factor = np.zeros((n,p))
    factor[:,ok] = z*np.sqrt(21*(1-shrink)/n)
    if diag.min()<=0 or not np.isfinite(diag).all():
        raise ValueError("协方差非正定")
    return factor,diag

@njit
def prox(v, h, cap, cost):
    vs = shifted(v, cap)
    if len(h)!=len(v) or not np.isfinite(cost) or cost<0:
        raise ValueError("持仓长度或成本异常")
    total_neg_cost = 0.
    for i in range(len(v)):
        if not np.isfinite(h[i]):
            raise ValueError("持仓必须有限")
        z = min(vs[i]+cost, max(h[i], vs[i]))
        total_neg_cost += max(0., min(z, cap))
    return _project(vs, h, cap, cost, total_neg_cost<1.)


def solve_mvo(mu,cov,h,cap=1.,mult=0.,gamma=5.):
    factor,diag = cov
    fee = mult*(BUY+SELL)
    # 只在候选集上迭代，每轮重新检查全池近端梯度，加入所有违反条件的股票。
    active = np.argsort(-mu)[:max(80,int(1/cap)+1)]
    w = np.zeros_like(mu)
    w[active] = 1/len(active)
    for _ in range(30):
        f = np.ascontiguousarray(factor[:,active])
        d = diag[active]
        r,old = mu[active],h[active]
        sigma = gamma*(f.T@f+np.diag(d))
        step = 1/np.linalg.eigvalsh(sigma)[-1]
        x = w[active]
        z,t = x,1.
        for i in range(30000):
            u = prox(z+step*(r-sigma@z),old,cap,fee*step)
            if i%10==0:
                error = abs(u-prox(u+r-sigma@u,old,cap,fee)).max()
                if error<2e-9:
                    break
            tn = .5*(1+np.sqrt(1+4*t*t))
            if (z-u)@(u-x)>0:
                tn,t = 1.,1.
            z,x,t = u+(t-1)/tn*(u-x),u,tn
        w[active] = u
        check(w,cap)
        g = mu-gamma*(factor.T@(factor@w)+diag*w)
        trial = prox(w+g,h,cap,fee)
        kkt = abs(w-trial).max()
        if kkt<1e-7:
            return w,kkt
        active = np.union1d(active,np.flatnonzero(trial>0))
    raise SystemExit(f"MVO KKT 未通过 {kkt}")
