#!/usr/bin/env python3
"""补股吧历史缺口。

股吧列表页只能从「最新」一页页往回翻，所以一次抓取覆盖多天最省请求：
翻到最早的目标日期就停，再把每天的帖子分别写进
data/parquet/guba/YYYYMMDD.parquet。

用法：
    python tools/backfill_guba.py 20261123 20261124 20261126 20261127 20261130
    python tools/backfill_guba.py --last 10           # 最近 10 个交易日里缺的
    python tools/backfill_guba.py --last 10 --force   # 已有也重抓

注意：
- 家里宽带 IP 翻十几页就会被东财风控（返回「身份核实」页），
  所以默认走 VPS 出口，见 src/data/guba.py 的说明；
- 回补越久翻得越深，--pages 默认 400，一页 80 条、约 1 秒一页。
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from src.data import calendar, guba                      # noqa: E402
from src.data.fetcher import GUBA_PARTIAL_MIN_POSTS      # noqa: E402
from src.data.store import ParquetStore                  # noqa: E402
from src.config import DATA_DIR                           # noqa: E402

GUBA_TABLE = "guba"


def _compact(value: str) -> str:
    return value.replace("-", "")[:8]


def _day(compact: str) -> str:
    return f"{compact[:4]}-{compact[4:6]}-{compact[6:8]}"


def _marker(store: ParquetStore, date: str):
    """抓一半挂掉时留下的「不完整」标记，这种日期要当缺口重补。"""
    return store.dated_path(GUBA_TABLE, date).with_suffix(".partial")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="补股吧历史缺口")
    parser.add_argument("dates", nargs="*", help="YYYYMMDD 或 YYYY-MM-DD，可多个")
    parser.add_argument("--last", type=int, default=0,
                        help="自动挑最近 N 个交易日里缺失的日期")
    parser.add_argument("--pages", type=int, default=400, help="最多翻多少页")
    parser.add_argument("--delay", type=float, default=0.6, help="页间间隔秒数")
    parser.add_argument("--force", action="store_true", help="已有数据也重抓")
    parser.add_argument("--dry-run", action="store_true", help="只列出要补的日期")
    args = parser.parse_args(argv)

    store = ParquetStore(DATA_DIR)
    wanted = [_compact(d) for d in args.dates]
    if args.last:
        # 必须传 end：交易日历里有未来年份的日期，不设上限会挑到 2027 年去
        recent = calendar.recent_open_dates(store, args.last,
                                            end=calendar.today_compact())
        wanted += recent
    wanted = sorted({d for d in wanted if d})
    if not wanted:
        parser.error("没给日期：用位置参数，或 --last N")

    if not args.force:
        wanted = [d for d in wanted
                  if not store.has_dated(GUBA_TABLE, d) or _marker(store, d).exists()]
    if not wanted:
        print("这些日期都已有数据，无需回补（要重抓加 --force）")
        return 0

    print(f"要补 {len(wanted)} 天：{', '.join(wanted)}")
    if args.dry_run:
        return 0
    print(f"从最新一页往回翻，目标最早 {_day(wanted[0])}，最多 {args.pages} 页"
          f"（出口：{_transport_label()}）")

    try:
        raw = guba.fetch_posts(target_date=_day(wanted[0]),
                               max_pages=args.pages, delay=args.delay,
                               verbose=True)
        note = "完整"
    except guba.GubaError as exc:
        raw = exc.partial
        note = f"被拦（{exc}）"
        print(f"⚠ 抓取中断：{exc}；已拿到 {len(raw)} 条，下面的结果可能不全")

    if raw.empty:
        print("✗ 一条都没抓到，什么都没写")
        return 1

    written = 0
    for date in wanted:
        part = guba.filter_by_date(raw, _day(date))
        if part.empty:
            print(f"  - {date} 没抓到帖子")
            continue
        # 翻得不够深时某天可能只剩几十条（2026-12-01 就只捞到 162 条）。
        # 这种样本打分没意义，写进去反而会让看板以为"这天有数据"。
        if len(part) < GUBA_PARTIAL_MIN_POSTS:
            print(f"  - {date} 只捞到 {len(part)} 条（<{GUBA_PARTIAL_MIN_POSTS}），"
                  f"翻页不够深，不写入")
            continue
        store.write_dated(GUBA_TABLE, date, part)
        _marker(store, date).unlink(missing_ok=True)
        written += 1
        print(f"  ✓ {date} 写入 {len(part)} 条")

    print(f"完成（{note}）：{written}/{len(wanted)} 天，缓存共 {len(raw)} 条")
    return 0 if written else 1


def _transport_label() -> str:
    from src.data import guba as g

    return "、".join(name for name, _ in g._transports()) or "无"


if __name__ == "__main__":
    raise SystemExit(main())
