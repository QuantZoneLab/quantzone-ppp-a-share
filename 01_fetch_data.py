import json
import shutil
from datetime import datetime, timezone
from itertools import groupby
from time import sleep

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from settings import CACHE, CFG, OUT, PAID, arguments, connect

LIMIT = 50_000_000
LOG = OUT / "sdk_parity_check.json"


def inputs(days):
    months = days[~days.str[:6].duplicated(keep="last") &
                  days.between(CFG["first_signal"], CFG["last_signal"])]
    if (not days.is_unique or not days.is_monotonic_increasing or
            (days.iloc[0], days.iloc[-1]) != (CFG["history"], CFG["end"]) or
            not pd.to_datetime(months).dt.to_period("M").tolist() ==
            pd.period_range(CFG["first_signal"], CFG["last_signal"], freq="M").tolist()
            or (months.iloc[0],months.iloc[-1])!=(CFG["first_signal"],CFG["last_signal"])):
        raise ValueError("日历不完整")
    for d in months:
        yield f"f_{d}", [d], PAID
    for q, rows in days.groupby(pd.to_datetime(days).dt.to_period("Q")):
        yield f"market_{q}", rows.tolist(), CFG["market"]
    for year, rows in days.groupby(days.str[:4]):
        yield f"index_{year}", rows.tolist(), CFG["indices"]


def extract(src, key, days, fields):
    path = CACHE / (key + ".parquet")
    if key.startswith("market"):
        shutil.copyfile(src / path.name, path)
        return
    if key.startswith("index"):
        data = pd.read_parquet(src / "index.parquet").loc[days, fields]
    else:
        frames = []
        for part in sorted(src.glob(key + "_*.parquet")):
            names = pq.ParquetFile(part).schema.names
            wanted = [k for k in fields if k in names]
            if wanted:
                frames.append(pd.read_parquet(part, columns=wanted))
        data = pd.concat(frames, axis=1)[fields]
    data.to_parquet(path)


def request(call, *args, **kwargs):
    import httpx
    from quantzone.exceptions import NetworkError, QuantError

    for attempt in range(6):
        try:
            return call(*args, **kwargs)
        except (NetworkError, QuantError, httpx.HTTPError, TimeoutError, ConnectionError) as exc:
            status = getattr(exc,"status_code",None) or getattr(getattr(exc,"response",None),"status_code",None)
            retry = (status==429 or 500<=status<600) if status is not None else isinstance(
                exc,(NetworkError,httpx.TransportError,TimeoutError,ConnectionError))
            if not retry or attempt==5:
                raise
            sleep(2**attempt)


def online(qz, key, days, fields):
    dates = dict(start_date=days[0], end_date=days[-1])
    index = key.startswith("index")
    if index:
        df = request(qz.get_index_daily, fields, fields=["close"], **dates)
    else:
        df = request(qz.get_factors, factor=fields, **dates)
    df["date"] = pd.to_datetime(df.date.astype(str)).dt.strftime("%Y%m%d")
    if index:
        return df.pivot(index="date", columns="ukey", values="close")[fields]
    by_factor = df.groupby("factor").date.agg(set)
    for field in fields:
        actual = by_factor.get(field, set())
        if actual != set(days):
            raise ValueError((key, field, sorted(set(days)^actual)))
    df["ukey"] = df.ukey.astype(str).str[:6].str.zfill(6)
    return df.pivot(index=["date", "ukey"], columns="factor", values="value")[fields]


def download(qz, key, days, fields):
    path = CACHE / (key+".parquet")
    if path.exists():
        data = pd.read_parquet(path,columns=fields)
        if data.index.get_level_values("date").unique().tolist()==days:
            return data
    if key.startswith("market_") and "Q" in key:
        # 每月成功即写盘，再合并为原有的季度格式。
        data = pd.concat([download(qz,"market_"+month,list(group),fields)
                          for month,group in groupby(days,key=lambda d:d[:6])])
    else:
        data = online(qz,key,days,fields)
    if data.index.get_level_values("date").unique().tolist()!=days:
        raise ValueError(f"{key} 日期不完整")
    tmp = path.with_suffix(".part")
    data.to_parquet(tmp)
    tmp.replace(path)
    return data


def compare(local, remote):
    # 不同分包可能省略全空行，按日期和股票的并集核查所有字段。
    local, remote = local.align(remote, join="outer")
    result = {}
    for col in local:
        a, b = (x[col].to_numpy(dtype=float) for x in (local, remote))
        mask = np.isnan(a) != np.isnan(b)
        valid = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a[valid] - b[valid]).max(initial=0.)
        result[col] = dict(cells=len(a), finite=int(valid.sum()), max_abs_diff=float(diff),
                           nan_mismatch=int(mask.sum()), inf=int((np.isinf(a)|np.isinf(b)).sum()))
        if mask.any() or diff > 1e-12 or result[col]["inf"] or not valid.any():
            return result, False
    return result, True


def quota(qz):
    return {k:int(v) for k,v in request(qz.get_quota).items() if k.endswith("_bytes")}


def verify(jobs):
    if LOG.exists():
        raise SystemExit("已有抽检记录，请先核查记录与配额，避免重复消耗")
    factors = [key for key,_,_ in jobs if key.startswith("f_")][-2:]
    month = (pd.Period(CFG["last_signal"],freq="M")-2).strftime("%Y%m")
    samples = {**{key:3_000_000 for key in factors},
               "market_"+month:10_000_000, "index_"+CFG["end"][:4]:1_000_000}
    selected = []
    for key, days, fields in jobs:
        if key in samples:
            selected.append((key,key,days,fields))
        if key.startswith("market_"):
            subset = [d for d in days if d.startswith(month)]
            if subset:
                selected.append(("market_"+month,key,subset,fields))
    if len(selected) != len(samples):
        raise ValueError("缺少抽检日期")
    qz = connect()
    before = quota(qz)
    audit = dict(time=datetime.now(timezone.utc).isoformat(), before=before, used_bytes=0,
                 passed=False, samples={})

    def save():
        LOG.write_text(json.dumps(audit, indent=2, allow_nan=False))

    save()
    prior = before
    for key, source, days, fields in selected:
        remaining = min(LIMIT-audit["used_bytes"], prior["available_bytes"])
        if remaining < samples[key]:
            raise SystemExit("剩余额度不足，停止抽检")
        local = pd.read_parquet(CACHE / (source+".parquet"))[fields]
        if key != source:
            local = local.loc[local.index.get_level_values("date").isin(days)]
        try:
            remote = online(qz, key, days, fields)
        finally:
            after = quota(qz)
            delta = prior["available_bytes"] - after["available_bytes"]
            audit["used_bytes"] += max(0,delta)
            audit["after"] = prior = after
            row = audit["samples"][key] = dict(delta_bytes=delta, after=after, days=len(days))
            save()
            if audit["used_bytes"] > LIMIT or delta < 0:
                raise SystemExit("配额超限或发生重置")
        row["fields"], passed = compare(local, remote)
        save()
        print(key, delta, passed, flush=True)
        if not passed:
            raise SystemExit("SDK 一致性检查失败 " + key)
    audit["passed"] = True
    save()


def main():
    args = arguments("01")
    calendar = CACHE / "calendar.csv"
    if args.download_full:
        if args.from_local_cache or args.verify_sdk:
            raise SystemExit("全量在线下载必须独立执行，会消耗全量配额")
        qz = connect()
        dates = request(qz.get_trading_dates, CFG["history"], CFG["end"])
        pd.Series(pd.to_datetime(dates).strftime("%Y%m%d"), name="date").to_csv(calendar,index=False)
    elif args.from_local_cache:
        if args.from_local_cache.resolve() == CACHE:
            raise ValueError("输入和输出目录不能相同")
        shutil.copyfile(args.from_local_cache / calendar.name, calendar)
    jobs = list(inputs(pd.read_csv(calendar,dtype=str).date))
    for key, days, fields in jobs:
        path = CACHE / (key+".parquet")
        if args.from_local_cache:
            extract(args.from_local_cache, key, days, fields)
        elif args.download_full:
            download(qz,key,days,fields)
        if not path.exists():
            raise FileNotFoundError(path)
    print("本地文件数", len(jobs), flush=True)
    if args.verify_sdk:
        verify(jobs)


if __name__ == "__main__":
    main()
