import numpy as np
import pandas as pd

from settings import CACHE, CFG, OUT, FEATURES, arguments


def signals():
    calendar = pd.read_csv(CACHE / "calendar.csv", dtype=str).date
    history, volume = pd.DataFrame(), pd.DataFrame()
    age = pd.Series(dtype=float)
    for quarter, days in calendar.groupby(pd.to_datetime(calendar).dt.to_period("Q")):
        market = pd.read_parquet(CACHE / f"market_{quarter}.parquet").replace([np.inf,-np.inf],np.nan)
        post, close, amount, normal = [market[k].unstack() for k in CFG["market"]]
        if list(post.index) != days.tolist():
            raise ValueError(quarter)
        post = post.where(post > 0)
        for _, current in post.groupby(post.index.str[:6]):
            d = current.index[-1]
            history = pd.concat([history,current]).tail(253)
            volume = pd.concat([volume,amount.loc[current.index]]).tail(20)
            age = age.add(current.count(),fill_value=0)
            if not CFG["first_signal"] <= d <= CFG["last_signal"]:
                continue
            if len(history) != 253:
                raise ValueError(d)
            raw = pd.read_parquet(CACHE / f"f_{d}.parquet").loc[d].reindex(current.columns)
            raw = raw.replace([np.inf,-np.inf],np.nan)
            cap = raw[CFG["features"]["me"]]
            floating = raw[CFG["float_cap"]]
            avg = volume.mean(skipna=False).reindex(current.columns)
            traded = normal.loc[current.index].eq(1) & close.loc[current.index].gt(0)
            eligible = (traded.loc[d] & current.loc[d].notna() & age.reindex(current.columns).ge(180)
                        & cap.gt(0) & floating.gt(0) & avg.notna())
            valid = (eligible & cap.gt(cap[eligible].quantile(CFG["size_cut"]))
                     & avg.gt(avg[eligible].quantile(CFG["amount_cut"])))
            ids = valid[valid].index.sort_values()
            size = floating.loc[ids]
            top = size.sort_values(ascending=False, kind="stable").head(CFG["top"]).index
            h = history[ids]
            raw["mom_12m_1m"] = h.iloc[-22]/h.iloc[0]-1
            raw["mom_1m"] = h.iloc[-1]/h.iloc[-22]-1
            raw["vol_3m"] = h.iloc[-64:].pct_change(fill_method=None).iloc[1:].std(skipna=False,ddof=1)
            x = raw.loc[ids,list(CFG["features"].values())].set_axis(FEATURES,axis=1)
            for name in ["me","turn_20","vol_3m","amihud"]:
                value = x[name].where(x[name]>0)
                x[name] = np.log(value if name=="me" else value.clip(lower=1e-12))
            yield d, x.replace([np.inf,-np.inf],np.nan), size, top, current, current.where(traded)


def build():
    for_pool = {k:{} for k in CFG["pools"]}
    coverage, counts = {}, {}
    corr = {k:[] for k in for_pool}
    ranks = {k:[] for k in for_pool}
    previous = None
    for d, x, size, top, prices, traded in signals():
        for pool, ids in zip(for_pool,[x.index,top],strict=True):
            frame = x.loc[ids]
            coverage[pool,d] = frame.notna().mean()
            ranks[pool].append(frame.corr(method="spearman"))
            clipped = frame.clip(frame.quantile(.01),frame.quantile(.99),axis=1)
            std = clipped.std(ddof=0)
            if not std.gt(0).all():
                raise ValueError((pool,d,std))
            z = ((clipped-clipped.mean())/std).fillna(0.)
            if not np.isfinite(z).all().all() or z.mean().abs().max() >= 1e-6:
                raise ValueError((pool,d))
            corr[pool].append(z.corr())
            z["bench"] = size.loc[ids]/size.loc[ids].sum()
            if (not np.isfinite(z.bench).all() or z.bench.min()<=0 or abs(z.bench.sum()-1)>1e-8):
                raise SystemExit(f"基准权重异常 {pool} {d}")
            if previous:
                last = for_pool[pool][previous]
                end = prices.loc[d].reindex(last.index)
                recent = traded.ffill().iloc[-1].reindex(last.index)
                last["y"] = end.fillna(recent).fillna(base.loc[last.index])/base.loc[last.index]-1
                if not np.isfinite(last.y).all():
                    raise SystemExit((pool,previous))
                counts[pool,previous] = [len(last),d,end.isna().mean(),(end.isna() & recent.isna()).mean()]
            for_pool[pool][d] = z
        previous,base = d,prices.loc[d]
    for pool, frames in for_pool.items():
        if len(frames)!=len(pd.period_range(CFG["first_signal"],CFG["last_signal"],freq="M")) or previous!=CFG["last_signal"]:
            raise ValueError(pool)
        counts[pool,previous] = [len(frames[previous]),None,None,None]
        panel = pd.concat(frames,names=["signal","ukey"])
        panel.to_parquet(CACHE / f"{pool}.parquet")
        for name, data in [("pearson",corr),("spearman",ranks)]:
            matrix = np.mean(data[pool],axis=0)
            pd.DataFrame(matrix,index=FEATURES,columns=FEATURES).to_csv(OUT/f"{pool}_{name}.csv")
            print(pool,len(panel)/len(frames),name,np.max(np.abs(np.triu(matrix,1))))
    for file, df in [("coverage",pd.DataFrame(coverage).T),
                     ("labels",pd.DataFrame.from_dict(counts,orient="index",
                         columns=["n","end","missing","no_price_all_month"]))]:
        df.index = pd.MultiIndex.from_tuples(df.index,names=["pool","signal"])
        df.sort_index().to_csv(OUT/f"{file}.csv")


if __name__=="__main__":
    arguments("02")
    build()
