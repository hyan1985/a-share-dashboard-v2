#!/usr/bin/env python3
"""CI 专用：只抓当天股吧，输出一个 parquet。不碰 tushare。

为什么要单独跑在 GitHub 上：东财对同一出口 IP 有风控（约 60 页就返回
「身份核实」），家里宽带和 VPS 都反复被拦；GitHub 的 runner 目前没被拦，
实测能稳定抓下几千条。所以把「容易挂的 HTTP 抓取」放到 CI，
Mac 只负责消费（tools/pull_guba.py 从 guba-data 分支取），
抓不到再退回本地自己抓——三条路互为兜底。

用法（CI 里就是这样调的）：
    python tools/fetch_guba_ci.py --out guba-out
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from src.data import guba                       # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="抓当天股吧（CI 用）")
    ap.add_argument("--date", help="YYYY-MM-DD，默认北京时间今天")
    ap.add_argument("--out", default="guba-out", help="输出目录")
    ap.add_argument("--pages", type=int, default=40)
    ap.add_argument("--delay", type=float, default=0.6)
    ap.add_argument("--min-posts", type=int, default=200,
                    help="少于这么多条就不输出（样本太小，打分没意义）")
    args = ap.parse_args(argv)

    # runner 的本地时区是 UTC，股吧按北京时间的自然日切分
    day = args.date or (dt.datetime.utcnow() + dt.timedelta(hours=8)).strftime("%Y-%m-%d")

    print(f"目标日期 {day}，出口：{guba._transports()}")
    try:
        raw = guba.fetch_posts(target_date=day, max_pages=args.pages,
                               delay=args.delay, verbose=True)
    except guba.GubaError as exc:
        raw = exc.partial
        print(f"⚠ 抓取中断：{exc}（已拿到 {len(raw)} 条，下面是残余部分）", file=sys.stderr)

    today = guba.filter_by_date(raw, day)
    if len(today) < args.min_posts:
        print(f"✗ {day} 只有 {len(today)} 条，不够 {args.min_posts} 条，这次不输出",
              file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{day.replace('-', '')}.parquet"
    today.to_parquet(path, index=False)
    print(f"✓ 写入 {path}（{len(today)} 条，{path.stat().st_size // 1024} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
