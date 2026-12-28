import json

import numpy as np
import pandas as pd

from ppp_core import check
from settings import CACHE, CFG, FEATURES, OUT, arguments, connect

START, END = CFG["start"], CFG["end"]
PERIODS = pd.period_range(START,END,freq="M")


def backtest(prepare=False):
    qz = connect()
    if prepare:
        qz.prepare_backtest_data()
    try:
        bt = qz.load_backtest_data()
    except FileNotFoundError as exc:
        raise SystemExit("缺少本地撮合包，请先运行 qz.prepare_backtest_data()，"
                         "或使用 python 04_backtest_and_report.py --prepare-backtest-data") from exc
    prices = bt.data["close_price"].loc[START:END]
    days = prices.index
    calendar = pd.read_csv(CACHE/"calendar.csv", dtype=str).date
    if not days.equals(pd.Index(calendar[calendar.between(START, END)])):
        raise ValueError("撮合包和交易日历不一致")
    month_ends = calendar.groupby(calendar.str[:6]).last()
    expected = pd.Index(month_ends.loc[(PERIODS-1).strftime("%Y%m")])
    for pool in CFG["pools"]:
        targets = pd.read_parquet(CACHE/f"{pool}_weights.parquet")
        if targets.isna().any().any() or targets.index.has_duplicates:
            raise SystemExit("月末目标缺失或重复")
        signals = targets.index.unique(0)
        if not signals.equals(expected) or signals[-1]!=CFG["last_signal"]:
            raise ValueError("信号月份不连续")
        sig_s = pd.Series(signals,index=signals)
        mapped = sig_s.reindex(days.union(signals)).sort_index().ffill().reindex(days)
        assert mapped.notna().all() and (mapped.values<=days.values).all()
        assert signals[1:].isin(days).all() and all(mapped.loc[s]==s for s in signals if s in days)
        executions = days[1:][mapped.iloc[:-1].ne(mapped.shift().iloc[:-1]).to_numpy()]
        assert executions[1:].equals(days[~days.str[:6].duplicated()][1:])
        print(pool,"信号数",len(signals),"首期",signals[0],days[0],executions[0],
              "其余次月首日执行",len(executions)-1,flush=True)
        if len(targets.index.unique(1).difference(prices.columns)):
            raise ValueError("本地撮合包缺股")
        daily = pd.DataFrame(index=days[1:])
        for model in targets:
            monthly = targets[model].unstack(fill_value=0.).reindex(signals)
            for w in monthly.to_numpy():
                check(w, CFG["cap"] if "Cap2%" in model else 1.)
            strategy = monthly.reindex(mapped.values).set_axis(days)
            for mode in ("net", "free"):
                key = model+"_"+mode
                paid = mode == "net"
                result = qz.backtest_strategy(
                    strategy, bt, START, END, output_dir=OUT, plot_filename=key,
                    total_money=CFG["money"], sizing_mode="current_equity",
                    fee=CFG["buy"] if paid else 0.,
                    rule_fee=CFG["sell"]-CFG["buy"] if paid else 0.,
                    benchmark="000300", plot=None)
                r = result.daily_return
                if not r.index.equals(days[1:]) or not np.isfinite(r).all() or r.min() <= -1:
                    raise SystemExit(f"{pool} {key} 收益日期或数值异常")
                daily[key] = r
                print(pool, key, len(r), (1+r).prod(), flush=True)
            daily.to_csv(OUT/f"{pool}_daily.csv", index_label="date")


def stats(r, base, years):
    nav = (1+r).cumprod()
    rel = nav/(1+base).cumprod()
    active = r-base
    return dict(total=nav.iloc[-1]-1, cagr=nav.iloc[-1]**(1/years)-1,
                drawdown=(nav/nav.cummax().clip(lower=1)-1).min(),
                excess=rel.iloc[-1]-1, excess_cagr=rel.iloc[-1]**(1/years)-1,
                excess_dd=(rel/rel.cummax().clip(lower=1)-1).min(),
                sharpe=r.mean()/r.std()*np.sqrt(252),
                ir=active.mean()/active.std()*np.sqrt(252) if active.std() else None)


def summarize(pool, daily, year=None):
    years = (pd.Timestamp(END)-pd.Timestamp(START)).days/365.25 if year is None else 1.
    for col in daily:
        if not col.endswith("_net"):
            continue
        model = col[:-4]
        net, free = [stats(daily[model+"_"+mode], daily["VW_Bench_"+mode], years)
                     for mode in ("net", "free")]
        yield dict(pool=pool, model=model, **net, **{"free_"+k:v for k,v in free.items()},
                   drag_pp=100*(free["total"]-net["total"]),
                   annual_drag_pp=100*(free["cagr"]-net["cagr"]))


def report(sync_docs=False):
    from figures import charts
    rows, annual = [], []
    a = pd.read_csv(OUT/"metrics_a.csv")
    for pool in CFG["pools"]:
        daily = pd.read_csv(OUT/f"{pool}_daily.csv", index_col=0, float_precision="round_trip")
        daily.index = daily.index.astype(str)
        expected = {m+"_"+mode for m in a.loc[a.pool==pool,"model"] for mode in ("net","free")}
        if set(daily)!=expected or not np.isfinite(daily).all().all():
            raise ValueError(pool)
        rows.extend(summarize(pool, daily))
        for year, group in daily.groupby(daily.index.str[:4]):
            annual.extend(dict(year=year, **r) for r in summarize(pool, group, year))
        nav = (1+daily).cumprod()
        nav.loc[START] = 1.
        nav.sort_index().to_csv(OUT/f"{pool}_nav.csv", index_label="date")
    b = pd.DataFrame(rows)
    b.to_csv(OUT/"metrics_b.csv", index=False)
    pd.DataFrame(annual).to_csv(OUT/"annual_b.csv", index=False)
    theta = pd.read_csv(OUT/"theta_mean.csv")
    audit = pd.read_csv(OUT/"convergence_audit.csv")
    audit["norm"] = np.linalg.norm(audit[FEATURES].fillna(0),axis=1)
    names = ["PPP-10-TC",*(f"PPP-10-TC-g{g}" for g in CFG["sensitivity"])]
    sensitivity = audit[(audit.pool==CFG["pools"][0]) & audit.model.isin(names)]
    scaling = sensitivity.groupby("gamma").norm.agg(["mean","max"]).reset_index()
    metrics = dict(start=START, end=END, first_return=daily.index[0], days=len(daily),
                   complete_months=len(PERIODS)-1, monthly=a.to_dict("records"),
                   max_theta_norm=audit.norm.max(), gamma_norm=scaling.to_dict("records"),
                   sdk=rows, theta=theta.to_dict("records"))
    # 基准相对自身的 IR 和三因子模型未使用的系数没有定义。
    for table in ("monthly","sdk","theta"):
        for row in metrics[table]:
            for key, value in row.items():
                if pd.isna(value):
                    row[key] = None
    (OUT/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n")
    charts(a, b, sync_docs)


if __name__ == "__main__":
    args = arguments("04")
    if not args.report_only:
        backtest(args.prepare_backtest_data)
    report(args.sync_docs)
