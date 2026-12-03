#!/usr/bin/env python3
"""把 GitHub Actions 抓到的股吧数据拉到本地。

CI 工作日 20:10（北京）抓当天股吧，推到 guba-data 分支；这里按日期取文件，
放进 data/parquet/guba/。fetch 看到这个文件就会跳过本地抓取。
拿不到就原样退出（后面 fetch 会自己抓），**不阻断每日流程**。

用法：
    python tools/pull_guba.py                # 今天
    python tools/pull_guba.py --date 20261202
    python tools/pull_guba.py --force        # 本地已有也覆盖
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import time
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from src.config import DATA_DIR                          # noqa: E402

GUBA_DIR = DATA_DIR / "parquet" / "guba"
PROXY = os.environ.get("GUBA_PROXY", "http://127.0.0.1:7890")

# 到 github 的直连经常抖（HTTP2 framing / 直接连不上），push 已经踩过这坑，
# fetch 一样：直连不行就换 HTTP/1.1，再不行走本机代理。
_GIT_FALLBACKS = (
    [],
    ["-c", "http.version=HTTP/1.1"],
    ["-c", "http.version=HTTP/1.1", "-c", f"http.proxy={PROXY}"],
)


def _git(*args, stdout=None, timeout=None):
    return subprocess.run(["git", *args], cwd=HERE, stdout=stdout,
                          stderr=subprocess.PIPE, text=stdout is None,
                          timeout=timeout)


def _fetch_branch(remote: str, branch: str, timeout: int = 25):
    """直连挂住的时候 git 会自己等两三分钟，必须给每次尝试加超时。"""
    last = None
    for extra in _GIT_FALLBACKS:
        try:
            last = _git(*extra, "fetch", "--depth=1", remote, branch, timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"  （{extra or ['直连']} 超时 {timeout}s，换下一种）")
            continue
        if last.returncode == 0:
            return None
    return last


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="从 guba-data 分支拉当天股吧数据")
    ap.add_argument("--date", help="YYYYMMDD，默认北京时间今天")
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--branch", default="guba-data")
    ap.add_argument("--force", action="store_true", help="本地已有也覆盖")
    ap.add_argument("--min-bytes", type=int, default=10000,
                    help="小于这个体积认为不是有效文件")
    ap.add_argument("--wait", type=int, default=0,
                    help="文件还没出来时最多等多少秒（每 2 分钟重试一次）")
    args = ap.parse_args(argv)

    day = (args.date or (dt.datetime.utcnow() + dt.timedelta(hours=8))
           .strftime("%Y%m%d")).replace("-", "")[:8]
    GUBA_DIR.mkdir(parents=True, exist_ok=True)
    target = GUBA_DIR / f"{day}.parquet"

    if target.exists() and not args.force:
        print(f"本地已有 {target.name}（{target.stat().st_size // 1024} KB），跳过")
        return 0

    deadline = time.time() + max(args.wait, 0)
    last_message = ""
    while True:
        failed = _fetch_branch(args.remote, args.branch)
        if failed is None and _extract(day, target, args.min_bytes):
            print(f"✓ 拉到 {target.name}（{target.stat().st_size // 1024} KB）")
            return 0
        last_message = ("拉取分支失败：" + (failed.stderr or "").strip()[:160]
                        if failed is not None else
                        f"{args.branch} 分支里还没有 {day}.parquet")
        # CI 的 schedule 常晚十几分钟，等到文件出现再走，别急着退回本地抓
        if time.time() >= deadline:
            print(f"✗ {last_message}")
            return 1
        nap = min(120, max(1, int(deadline - time.time())))
        print(f"… {last_message}，{nap} 秒后重试")
        time.sleep(nap)


def _extract(day: str, target, min_bytes: int) -> bool:
    tmp = target.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        shown = _git("show", f"FETCH_HEAD:{day}.parquet", stdout=fh)
    if shown.returncode != 0 or not tmp.exists() or tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(target)
    return True


if __name__ == "__main__":
    raise SystemExit(main())
