import numpy as np
import pandas as pd

from settings import FEATURES


def sample():
    # 独立生成匿名面板，日收益仅用来构建截至信号日前的风险估计。
    rng = np.random.default_rng(2009)
    n = 120
    x = np.zeros((n, len(FEATURES)))
    premium = np.linspace(-.003, .003, len(FEATURES))
    returns = []
    frames = []
    for month in range(62):
        market = rng.normal(.0002, .008, (21, 1))
        daily = market + rng.normal(0, .017, (21, n)) + (x@premium)/21
        returns.extend(daily)
        if month < 13:
            continue
        if frames:
            frames[-1]["y"] = (1+daily).prod(axis=0)-1
        if month == 61:
            break
        x = .6*x + rng.normal(0, .8, x.shape)
        x = (x-x.mean(0))/x.std(0)
        frame = pd.DataFrame(x, columns=FEATURES)
        cap = np.exp(.6*x[:,0])
        frame["bench"] = cap/cap.sum()
        frames.append(frame)
    return frames, np.asarray(returns)
