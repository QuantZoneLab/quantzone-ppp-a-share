import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "4"

import hashlib
import json
from itertools import product
from time import monotonic

import numpy as np
import pandas as pd

from ppp_core import Objective, ce, check, covariance, drift, policy, solve_mvo, trades
from settings import CACHE, CFG, FEATURES, OUT, ROOT, arguments

MONTHS = pd.period_range(CFG["first_signal"], CFG["last_signal"], freq="M")
TEST_MONTHS = pd.period_range(CFG["start"], CFG["end"], freq="M") - 1


def models(pool):
    gamma, cap = CFG["gamma"], CFG["cap"]
    yield "PPP-3", 3, gamma, False, 0.
    yield "PPP-10", 10, gamma, False, 0.
    yield "PPP-10-Cap2%", 10, gamma, False, cap
    yield "PPP-10-TC", 10, gamma, True, 0.
    if pool == "ALL_EX_MICRO":
        yield "PPP-10-TC-Cap2%", 10, gamma, True, cap
        for g in CFG["sensitivity"]:
            yield f"PPP-10-TC-g{g}", 10, g, True, 0.


def windows(dates):
    if (not pd.to_datetime(dates).to_period("M").equals(MONTHS)
            or dates[0]!=CFG["first_signal"] or dates[-1]!=CFG["last_signal"]
            or TEST_MONTHS[-1]!=MONTHS[-1] or TEST_MONTHS[0].month!=12
            or len(TEST_MONTHS)%12):
        raise ValueError("信号月份不连续或测试区间不足整年")
    for first in TEST_MONTHS[::12]:
        year = (first+1).year
        test = MONTHS.get_loc(first)
        cut = test-CFG["validation"]
        if not 0<cut<test:
            raise ValueError(year)
        yield year,cut,test


def checkpoint_dir():
    # 配置、训练代码或真实输入变动后，旧断点失效。
    signature = hashlib.sha256()
    for path in [ROOT/"config.yaml", ROOT/"ppp_core.py", ROOT/"03_train_ppp_and_mvo.py",
                 CACHE/"calendar.csv", *(CACHE/f"{p}.parquet" for p in CFG["pools"]),
                 *sorted(CACHE.glob("market_*Q?.parquet"))]:
        with path.open("rb") as f:
            signature.update(hashlib.file_digest(f,"sha256").digest())
    folder = CACHE/"checkpoints"/signature.hexdigest()
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def save_year(path, rows, grid, **weights):
    # 只在全年通过校验后原子写入，避免中断留下半年的审计记录。
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, records=json.dumps([rows,grid],allow_nan=False), **weights)
    tmp.replace(path)


def holdings(prev,frame):
    if prev is None:
        return frame.bench.to_numpy()
    return prev.reindex(frame.index,fill_value=0.).to_numpy()


def position(frame, w):
    return pd.Series(drift(w,frame.y.to_numpy()),index=frame.index)


def weights(frame, theta, cap):
    return policy(frame.iloc[:,:len(theta)].to_numpy(),frame.bench.to_numpy(),theta,cap)


def validation(frames,cut,test,theta,gamma,tc,cap):
    prev = position(frames[cut-1],weights(frames[cut-1],theta,cap)) if tc else None
    values = []
    for frame in frames[cut:test]:
        w = weights(frame,theta,cap)
        cost = 0.
        if tc:
            cost = trades(w,holdings(prev,frame))[0]
            prev = position(frame,w)
        values.append(w@frame.y.to_numpy()-cost)
    return ce(values,gamma)


def train_ppp(pool,dates,frames,targets,audit,search,folder,resume):
    for grid in (CFG["lambda"],CFG["lambda_capped"]):
        if min(grid) <= 0:
            raise ValueError("PPP 正则网格必须严格为正")
    for year,cut,test in windows(dates):
        path = folder/f"{pool}_ppp_{year}.npz"
        start,offset = len(audit),len(search)
        cached = {}
        if resume and path.exists():
            with np.load(path,allow_pickle=False) as data:
                rows,candidates = json.loads(data["records"].item())
            cached = {r["model"]:r for r in rows}
            if len(rows)!=len(cached) or set(cached)!={m[0] for m in models(pool)}:
                raise ValueError("PPP 年份缓存不完整")
            search.extend(candidates)
            print("复用 PPP",pool,year,flush=True)
        objective = {}
        for model,k,gamma,tc,cap in models(pool):
            grid = CFG["lambda_capped" if cap > 0 else "lambda"]
            multiples = CFG["multipliers"] if tc else [0]
            row = cached.get(model)
            if row is not None:
                group = [r for r in candidates if r["model"]==model]
                best = max(group,key=lambda r:r["ce"])
                if (not row["converged"] or not 0 <= row["abs_diff"] <= 1e-4
                        or np.ptp([row["zero"],row["seed17"],row["seed43"]])!=row["abs_diff"]
                        or (row["pool"],row["year"],row["gamma"])!=(pool,year,gamma)
                        or [(r["lam"],r["mult"]) for r in group]!=list(product(grid,multiples))
                        or (row["lam"],row["mult"],row["zero"],row["validation_ce"])!=
                           (best["lam"],best["mult"],best["objective"],best["ce"])):
                    raise SystemExit("缓存未通过收敛校验")
                audit.append(row)
                theta = np.array([row[key] for key in FEATURES[:k]])
                for i in range(test,test+12):
                    targets[i][model] = weights(frames[i],theta,cap)
                continue
            if k not in objective:
                objective[k] = Objective(frames[:cut],k)
            obj = objective[k]
            best = None
            for lam,mult in product(grid,multiples):
                params = gamma,lam,mult,cap
                fit = obj.fit(np.zeros(k),*params)
                score = validation(frames,cut,test,fit.x,gamma,tc,cap)
                search.append(dict(pool=pool,model=model,year=year,lam=lam,mult=mult,
                                   objective=fit.fun,success=fit.success,iterations=fit.nit,ce=score))
                if best is None or score>best[0]:
                    best = score,params,fit
            score,params,fit = best
            results = [fit]+[obj.fit(np.random.default_rng(seed).normal(0,1e-3,k),*params)
                             for seed in CFG["seeds"]]
            diff = np.ptp([r.fun for r in results])
            row = dict(pool=pool,model=model,year=year,train=cut,valid=test-cut,
                       gamma=gamma,lam=params[1],mult=params[2],validation_ce=score,
                       zero=fit.fun,seed17=results[1].fun,seed43=results[2].fun,
                       abs_diff=diff,converged=all(r.success for r in results))
            row.update(dict(zip(FEATURES[:k],fit.x)))
            audit.append(row)
            print(pool,year,model,params,"abs_diff",diff,flush=True)
            if diff>1e-4:
                raise SystemExit("三起点目标值差超限")
            if not row["converged"]:
                raise SystemExit([r.message for r in results])
            for i in range(test,test+12):
                targets[i][model] = weights(frames[i],fit.x,cap)
        if not cached:
            save_year(path,audit[start:],search[offset:])


def ridge(frames,cut,test):
    x = np.vstack([f[FEATURES].to_numpy() for f in frames[:test]])
    y = np.concatenate([f.y.clip(*f.y.quantile([.01,.99])).to_numpy() for f in frames[:test]])
    n = sum(map(len,frames[:cut]))
    center,avg = x[:n].mean(0),y[:n].mean()
    x -= center
    y -= avg
    gram = x[:n].T@x[:n]
    rhs = x[:n].T@y[:n]
    grid = {}
    for alpha in np.logspace(*CFG["ridge_logspace"]):
        beta = np.linalg.solve(gram+alpha*np.eye(len(center)),rhs)
        mse = np.mean((x[n:]@beta-y[n:])**2)
        grid[alpha] = mse,beta
    alpha = min(grid,key=lambda a:grid[a][0])
    beta = grid[alpha][1]
    return beta,avg-center@beta,alpha,{a:v[0] for a,v in grid.items()}


def daily_returns():
    prices,flags = [],[]
    for path in sorted(CACHE.glob("market_*Q?.parquet")):
        data = pd.read_parquet(path,columns=["post_close","rq_is_suspended"])
        prices.append(data.post_close.unstack())
        flags.append(data.rq_is_suspended.unstack().eq(1))
    daily = pd.concat(prices).replace([np.inf,-np.inf],np.nan)
    if list(daily.index)!=pd.read_csv(CACHE/"calendar.csv",dtype=str).date.tolist():
        raise ValueError("日行情与交易日历不一致")
    ret = daily.where(daily>0).pct_change(fill_method=None)
    return ret.where(pd.concat(flags).eq(True))


def risks(days,dates,frames):
    for d,f in zip(dates,frames,strict=True):
        end = days.index.get_loc(d)
        if end<253:
            raise ValueError(d)
        raw = days.iloc[end-252:end].reindex(columns=f.index).to_numpy()
        yield covariance(raw)


def train_mvo(pool,dates,frames,targets,days,search,errors,folder,resume):
    cap = CFG["cap"]
    tc = "MVO-LW-TC-Cap2%"
    # 同一信号的历史风险估计可供不同测试年复用。
    cov = None
    names = ["MVO-LW","MVO-LW-Cap2%",tc]
    prev_test = None
    for year,cut,test in windows(dates):
        path = folder/f"{pool}_mvo_{year}.npz"
        if resume and path.exists():
            with np.load(path,allow_pickle=False) as data:
                rows,grid = json.loads(data["records"].item())
                if (len(rows)!=test*len(CFG["multipliers"])+36 or len(grid)!=1
                        or any(r["year"]!=year or r["pool"]!=pool or not 0<=r["kkt"]<1e-7
                               for r in rows)):
                    raise ValueError("MVO 缓存未通过 KKT 校验")
                for i in range(test,test+12):
                    for name,w in zip(names,data[dates[i]],strict=True):
                        check(w,cap if name!=names[0] else 1.)
                        targets[i][name] = w
                if test+12<len(frames):
                    prev_test = position(frames[test+11],targets[test+11][tc])
            errors.extend(rows)
            search.extend(grid)
            print("复用 MVO",pool,year,flush=True)
            continue
        if cov is None:
            cov = list(risks(days,dates,frames))
        offset = len(errors)
        beta,intercept,alpha,loss = ridge(frames,cut,test)
        mu = [f[FEATURES].to_numpy()@beta+intercept for f in frames[:test+12]]
        def solve(i,prior,limit,mult,phase):
            w,resid = solve_mvo(mu[i],cov[i],prior,limit,mult,CFG["gamma"])
            errors.append(dict(pool=pool,year=year,signal=dates[i],cap=limit,mult=mult,
                               phase=phase,kkt=resid))
            return w

        # 每档倍率用训练期拟合的同一 Ridge 参数重放训练持仓，传入验证期。
        scores = {}
        for m in CFG["multipliers"]:
            prev = None
            net = []
            for i,f in enumerate(frames[:test]):
                h = holdings(prev,f)
                w = solve(i,h,cap,m,"train" if i<cut else "validation")
                if i>=cut:
                    net.append(w@f.y.to_numpy()-trades(w,h)[0])
                prev = position(f,w)
            scores[m] = ce(net,CFG["gamma"])
        mult = max(scores,key=scores.get)
        search.append(dict(pool=pool,year=year,alpha=alpha,mult=mult,
                           **{f"mse_{a}":v for a,v in loss.items()},
                           **{f"ce_{m}":v for m,v in scores.items()}))
        for i in range(test,test+12):
            f = frames[i]
            h = holdings(prev_test,f)
            targets[i]["MVO-LW"] = solve(i,h,1.,0,"test")
            targets[i]["MVO-LW-Cap2%"] = solve(i,h,cap,0,"test")
            targets[i][tc] = w = solve(i,h,cap,mult,"test")
            if i<len(frames)-1:
                prev_test = position(f,w)
        save_year(path,errors[offset:],search[-1:],
                  **{dates[i]:np.stack([targets[i][n] for n in names]) for i in range(test,test+12)})
        print(pool,year,"MVO",alpha,mult,flush=True)


def monthly(pool,dates,frames,targets,resume):
    prev,rows,output = {},[],{}
    for i,t in targets.items():
        f = frames[i]
        output[dates[i]] = pd.DataFrame(t,index=f.index)
        for model,w in t.items():
            check(w,CFG["cap"] if "Cap2%" in model else 1.)
            if i==len(frames)-1:
                continue
            cost,turn = trades(w,holdings(prev.get(model),f))
            gross = w@f.y.to_numpy()
            rows.append(dict(pool=pool,model=model,signal=dates[i],end=dates[i+1],
                             gross=gross,net=gross-cost,tc=cost,turnover=turn,
                             names=np.count_nonzero(w),largest=w.max(),effective=1/(w@w)))
            prev[model] = position(f,w)
    path = CACHE/f"{pool}_weights.parquet"
    table = pd.concat(output,names=["signal","ukey"])
    if not (resume and path.is_file() and table.equals(pd.read_parquet(path))):
        table.to_parquet(path)
    return pd.DataFrame(rows)


def save_csv(name, table, resume):
    path = OUT/f"{name}.csv"
    if resume and path.is_file():
        old = pd.read_csv(path, dtype={"signal":str, "end":str}, float_precision="round_trip")
        # 有效持股数的向量点积可能因内存对齐产生末位舍入差异。
        if table.equals(old):
            return
        if (name=="monthly" and old.columns.equals(table.columns)
                and old.drop(columns="effective").equals(table.drop(columns="effective"))
                and np.allclose(old.effective, table.effective, rtol=1e-15, atol=0)):
            return
    table.to_csv(path,index=False)


def report(data,resume):
    rows = []
    for pool,g in data.groupby("pool",sort=False):
        base = g[g.model=="VW_Bench"].set_index("end").net
        for model,s in g.groupby("model",sort=False):
            r = s.set_index("end").net
            if len(r)!=len(TEST_MONTHS)-1 or not base.index.equals(r.index):
                raise ValueError(model)
            diff = r-base
            rows.append(dict(pool=pool,model=model,cagr=np.prod(1+r)**(12/len(r))-1,
                volatility=r.std()*np.sqrt(12),sharpe=r.mean()/r.std()*np.sqrt(12),
                ir=diff.mean()/diff.std()*np.sqrt(12) if diff.std() else None,
                ce=(1+ce(r,CFG["gamma"]))**12-1,turnover=s.turnover.mean(),
                names=s.names.mean(),largest=s.largest.max(),effective=s.effective.mean()))
    save_csv("metrics_a",pd.DataFrame(rows),resume)


def main():
    args = arguments("03")
    start = monotonic()
    audit,grid = [],[]
    folder = checkpoint_dir()
    errors,mvo,all_months = [],[],[]
    days = daily_returns()
    for pool in CFG["pools"]:
        panel = pd.read_parquet(CACHE/f"{pool}.parquet")
        dates = list(panel.index.unique(level=0))
        frames = [panel.loc[d] for d in dates]
        first = MONTHS.get_loc(TEST_MONTHS[0])
        targets = {i:{"VW_Bench":f.bench.to_numpy()} for i,f in enumerate(frames) if i>=first}
        train_ppp(pool,dates,frames,targets,audit,grid,folder,args.resume)
        train_mvo(pool,dates,frames,targets,days,mvo,errors,folder,args.resume)
        all_months.append(monthly(pool,dates,frames,targets,args.resume))
    for name,rows in [("convergence_audit",audit),("ppp_grid",grid),("mvo_grid",mvo),("kkt",errors)]:
        save_csv(name,pd.DataFrame(rows),args.resume)
    data = pd.concat(all_months,ignore_index=True)
    save_csv("monthly",data,args.resume)
    report(data,args.resume)
    theta = pd.DataFrame(audit).groupby(["pool","model"])[FEATURES].mean()
    save_csv("theta_mean",theta.reset_index(),args.resume)
    print("训练秒数",monotonic()-start)


if __name__=="__main__":
    main()
