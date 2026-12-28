import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter, MaxNLocator

from cjk_plot_helper import configure_cjk_font, save_figure_verified
from settings import CFG, FEATURES, OUT, ROOT

MAIN, TOP = CFG["pools"]
BLUE, TEAL, ORANGE = "#1064b3", "#098981", "#cc602d"
INK, BG = "#14385c", "#eef7ff"
PAIR = ["PPP-10-Cap2%", "PPP-10-TC-Cap2%", "MVO-LW-Cap2%", "MVO-LW-TC-Cap2%"]


def canvas(title, note, size):
    font = configure_cjk_font()
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "axes.spines.bottom":False,
                         "axes.titlecolor":INK, "axes.titlepad":12, "text.color":INK,
                         "xtick.color":INK, "ytick.color":INK, "axes.labelcolor":INK,
                         "xtick.major.size":0, "ytick.major.size":0, "font.size":10,
                         "axes.axisbelow":True, "grid.color":"#d9e9f6"})
    fig = plt.figure(figsize=size, dpi=300, facecolor=BG)
    fig.text(.045,.955,title,fontsize=20,va="top",weight="bold")
    fig.text(.045,.89,note,fontsize=11,va="top",color="#486987")
    return fig, font


def save(fig, font, filename):
    print(save_figure_verified(fig, OUT/"images"/filename, font, dpi=300))
    plt.close(fig)
    return filename


def paths():
    data = pd.read_csv(OUT/f"{MAIN}_nav.csv", index_col=0)
    data.index = pd.to_datetime(data.index.astype(str))
    fig, font = canvas("01    全 A 剔微盘与低流动性   /   扣费净值与相对表现",
                       f"{data.index[0]:%Y.%m.%d} — {data.index[-1]:%Y.%m.%d}     口径 B · 月末更新目标，次日撮合，基准按同池流通市值加权。", (14,9))
    ax, rel = fig.subplots(2,1,sharex=True,gridspec_kw={"height_ratios":[1.35,1]})
    fig.subplots_adjust(left=.085,right=.96,top=.745,bottom=.08,hspace=.32)
    models = [PAIR[1], PAIR[0], "PPP-3", PAIR[3], PAIR[2], "VW_Bench"]
    for model, color in zip(models,[BLUE,TEAL,"#7854ab",ORANGE,"#ca921f","#596f85"],strict=True):
        nav = data[model+"_net"]
        kw = dict(color=color,lw=1.65 if model in PAIR[1::2] else 1.1)
        ax.plot(nav,label=model,**kw)
        if model != "VW_Bench":
            rel.plot(nav/data.VW_Bench_net-1,**kw)
    fig.legend(loc="upper center",bbox_to_anchor=(.5,.846),ncol=6,frameon=False,columnspacing=1.6)
    for axis, title in [(ax,"组合净值 · 起点为 1"),(rel,"累计超额 · 组合净值 / 基准净值 − 1")]:
        axis.set_title(title,loc="left")
        axis.grid()
        axis.margins(x=.015)
    rel.axhline(0,color="#819eb7",lw=.9)
    rel.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    rel.xaxis.set_major_locator(mdates.YearLocator())
    rel.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return save(fig,font,"fig1_ppp_vs_mvo_nav.png")


def costs(a,b):
    fig, font = canvas("02    成本惩罚、换手与风险厌恶",
                       "主池 · 四个柱状图比较单股上限 2% 策略，右下两曲线比较无上限 PPP-10-TC 不同训练 γ 表现。评价 CE 统一取 γ = 5。", (16,9))
    axes = fig.subplots(2,3)
    fig.subplots_adjust(left=.125,right=.96,top=.78,bottom=.09,wspace=.69,hspace=.52)
    a,b = a.loc[MAIN],b.loc[MAIN]
    items = [(a.turnover*100,"A   月均单边换手率（%）"),
             (b.drag_pp,"B   累计费率拖累（百分点）"),
             (b.sharpe,"B   扣费夏普"),
             (a.ce*100,"A   扣费年化 CE（%）")]
    for ax,(values,title) in zip(axes.flat,items):
        ax.barh(PAIR,values.loc[PAIR],height=.55,color=["#78b7ec",BLUE,"#efae86",ORANGE])
        ax.invert_yaxis()
        ax.tick_params(axis="y",labelsize=9,pad=6)
        ax.axvline(0,color=INK,lw=.65)
        ax.set_title(title,loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x")
    gammas = sorted([CFG["gamma"],*CFG["sensitivity"]])
    names = ["PPP-10-TC" if g==CFG["gamma"] else f"PPP-10-TC-g{g}" for g in gammas]
    for ax,(values,title) in zip(axes[1,1:],[(a.ce*100,"A   年化 CE（%）"),(b.sharpe,"B   扣费夏普")]):
        ax.plot(gammas,values.loc[names],lw=2.5,marker="o",color=TEAL)
        ax.set_xticks(gammas,[f"γ = {g}" for g in gammas])
        ax.set_title(title+"与训练风险厌恶系数",loc="left")
        ax.grid()
        ax.margins(.12,.2)
    return save(fig,font,"fig2_turnover_and_frontier.png")


def stability(b):
    fig, font = canvas("03    哪些特征持续得到高配？",
                       "左侧为主池 PPP-10-TC 逐年系数与均值，蓝色为正，橙色为负。右侧按各自同池基准计算口径 B 扣费超额。", (17,8))
    audit = pd.read_csv(OUT/"convergence_audit.csv")
    theta = audit[(audit.pool==MAIN)&(audit.model=="PPP-10-TC")].set_index("year")[FEATURES].T
    theta["均值"] = theta.mean(axis=1)
    ax = fig.add_axes([.075,.125,.47,.625])
    cmap = LinearSegmentedColormap.from_list("tilts",["#f6ad81","white","#82bfea"])
    bound = np.abs(theta.values).max()
    ax.imshow(theta,aspect="auto",cmap=cmap,vmin=-bound,vmax=bound)
    ax.set_xticks(range(theta.shape[1]),theta.columns,fontsize=9)
    ax.set_yticks(range(len(theta)),theta.index)
    ax.set_title("标准化特征的线性倾斜系数 θ",loc="left")
    ax.axvline(theta.shape[1]-1.5,color=INK,lw=1)
    for (i,j),v in np.ndenumerate(theta.values):
        ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=9,weight="bold" if j==theta.shape[1]-1 else "normal")
    names = ["PPP-3","PPP-10","PPP-10-Cap2%","PPP-10-TC","MVO-LW",*PAIR[2:]]
    pos = np.arange(len(names))
    for j,(key,title) in enumerate([("excess_cagr","年化超额"),("ir","信息比率")]):
        ax = fig.add_axes([.66+.175*j,.125,.142,.625])
        for pool,offset,color,label in [(MAIN,-.18,BLUE,"主池"),(TOP,.18,ORANGE,"TOP800")]:
            ax.barh(pos+offset,b.loc[pool].loc[names,key],height=.32,color=color,label=label if j==0 else None)
        ax.set_yticks(pos,names if not j else [""]*len(names),fontsize=9)
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(title,loc="left")
        ax.axvline(0,color=INK,lw=.75)
        if not j:
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    legend = fig.legend(loc="lower right",bbox_to_anchor=(.975,.005),ncol=2,frameon=False)
    assert [t.get_text() for t in legend.get_texts()]==["主池","TOP800"]
    return save(fig,font,"fig3_theta_and_top800.png")


def charts(a,b,sync_docs=False):
    a,b = (df.set_index(["pool","model"]) for df in (a,b))
    files = [paths(),costs(a,b),stability(b)]
    if sync_docs:
        dest = ROOT/"docs"/"images"
        dest.mkdir(parents=True,exist_ok=True)
        for filename in files:
            shutil.copyfile(OUT/"images"/filename,dest/filename)
