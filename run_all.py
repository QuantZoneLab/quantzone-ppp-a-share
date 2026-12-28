import os
import subprocess
import sys

from settings import ROOT, arguments


def main():
    args = arguments("all")
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
    for step in ([args.step] if args.step else ["01","02","03","04"]):
        cmd = [sys.executable, "-u", str(next(ROOT.glob(step+"_*.py")))]
        if step=="01":
            if args.from_local_cache:
                cmd.extend(["--from-local-cache",str(args.from_local_cache)])
            if args.verify_sdk:
                cmd.append("--verify-sdk")
            if args.download_full:
                cmd.append("--download-full")
        if step=="03" and args.resume:
            cmd.append("--resume")
        if step=="04":
            if args.prepare_backtest_data:
                cmd.append("--prepare-backtest-data")
            if args.sync_docs:
                cmd.append("--sync-docs")
        subprocess.run(cmd,check=True,env=env)


if __name__ == "__main__":
    main()
