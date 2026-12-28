import argparse
import logging
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
WORK = Path(os.getenv("PPP_WORK", ROOT / "work")).resolve()
CACHE, OUT = WORK / "cache", WORK / "results"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf8"))
FEATURES = list(CFG["features"])
PAID = [x for x in CFG["features"].values() if x.startswith("feat_")] + [CFG["float_cap"]]


def connect():
    for key, value in list(os.environ.items()):
        if key.lower() in ("http_proxy","https_proxy","all_proxy") and value.lower().startswith("socks"):
            del os.environ[key]
    import quantzone as qz
    from quantzone.logger import logger
    logger.setLevel(logging.WARNING)
    try:
        qz.init(os.environ["QUANT_ACCESS_KEY"], os.environ["QUANT_SIGN_SECRET"],
                base_url="https://api.quantzonetech.com")
    except Exception as e:
        raise SystemExit(f"SDK 初始化失败 {type(e).__name__} HTTP {getattr(e,'status_code',None)}") from None
    return qz


def arguments(step):
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    if step == "04":
        parser.add_argument("--report-only", action="store_true")
    if step in ("03","all"):
        parser.add_argument("--resume", action="store_true")
    if step in ("04","all"):
        parser.add_argument("--prepare-backtest-data", action="store_true")
        parser.add_argument("--sync-docs", action="store_true")
    if step in ("all", "01"):
        parser.add_argument("--from-local-cache", type=Path)
        parser.add_argument("--verify-sdk", action="store_true")
        parser.add_argument("--download-full", action="store_true")
    if step == "all":
        parser.add_argument("--step", choices=["01","02","03","04"])
    args = parser.parse_args()
    if args.demo:
        from demo import run
        run()
        raise SystemExit(0)
    for folder in (CACHE, OUT):
        folder.mkdir(parents=True, exist_ok=True)
    return args
