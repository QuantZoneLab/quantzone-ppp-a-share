from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cjk_plot_helper import configure_cjk_font, save_figure_verified
from demo_data import sample
from ppp_core import Objective, ce, check, covariance, drift, policy, solve_mvo, trades
from settings import CFG, FEATURES, WORK


def run():
    train = import_module("03_train_ppp_and_mvo")
    frames, daily = sample()
    cut, test = 24, 36
    gamma, limit = CFG["gamma"], CFG["demo_cap"]
    obj = Objective(frames[:cut], len(FEATURES))
    candidates = []
    for lam in CFG["lambda_capped"]:
        fit = obj.fit(np.zeros(len(FEATURES)), gamma, lam, 0, limit)
        if not fit.success:
            raise SystemExit(fit.message)
        score = train.validation(frames, cut, test, fit.x, gamma, False, limit)
        candidates.append((score, lam, fit))
    _, lam, fit = max(candidates, key=lambda c:c[0])
    fits = [fit]+[obj.fit(np.random.default_rng(seed).normal(0, .001, len(FEATURES)),
                          gamma, lam, 0, limit) for seed in CFG["seeds"]]
    diff = np.ptp([r.fun for r in fits])
    if diff>1e-4 or not all(r.success for r in fits):
        raise SystemExit(f"演示三起点收敛失败 {diff}")
    beta, intercept, alpha, _ = train.ridge(frames, cut, test)
    prev, rows, residuals = {}, [], []
    for i in range(test,len(frames)):
        frame = frames[i]
        x = frame[FEATURES].to_numpy()
        b, y = frame.bench.to_numpy(), frame.y.to_numpy()
        end = (14+i)*21-1
        cov = covariance(daily[end-252:end])
        mvo, err = solve_mvo(x@beta+intercept, cov, b, limit, 0, gamma)
        residuals.append(err)
        row = {}
        for name,w in [("VW_Bench",b), (f"PPP-10-Cap{limit:.0%}",policy(x,b,fit.x,limit)),
                       (f"MVO-LW-Cap{limit:.0%}",mvo)]:
            check(w,1. if name=="VW_Bench" else limit)
            row[name] = w@y-trades(w,prev.get(name,b))[0]
            prev[name] = drift(w,y)
        rows.append(row)
    net = pd.DataFrame(rows)
    nav = (1+pd.concat([net.iloc[:1]*0,net],ignore_index=True)).cumprod()
    metrics = pd.DataFrame({"年收益":nav.iloc[-1]-1,
                            "年化 CE":net.apply(lambda r:(1+ce(r,gamma))**12-1),
                            "夏普":net.mean()/net.std()*np.sqrt(12)})
    print(f"合成面板 120 × 48 | λ={lam} | α={alpha:.6g} | 三起点差={diff:.3g} | 最大 KKT={max(residuals):.3g}")
    print(metrics.to_string())
    font = configure_cjk_font()
    fig, ax = plt.subplots(figsize=(10,5),dpi=150)
    fig.subplots_adjust(top=.78, bottom=.16)
    for col,color in zip(nav, ["#68869e","#086bc3","#cf6438"], strict=True):
        ax.plot(nav[col], label=col, color=color, lw=2)
    ax.set(facecolor="#f0f8ff", xlabel="样本外月份", ylabel="扣费净值")
    fig.suptitle("合成样本  /  12 个月样本外表现",y=.975)
    fig.legend(loc="upper center",bbox_to_anchor=(.5,.92),ncol=3,frameon=False)
    dest = WORK/"demo"
    print(save_figure_verified(fig,dest/"demo.png",font,dpi=150))
    metrics.to_csv(dest/"metrics.csv")
    plt.close(fig)
