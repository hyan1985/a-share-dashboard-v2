#!/usr/bin/env python3
"""词库体检：把「被判中性、但字面明显带情绪」的帖子挑出来，聚成一份可逐条判断的清单。

为什么不再用 n-gram：3~6 字滑窗切出来的是「跌的时」「下跌趋」「了还亏」这种碎片，
人看不出语境，也没法直接加进词库。改成 jieba 分词 + 只留未收录的词，每条候选
附 2~3 条原文标题——判断成本从「猜」变成「看一眼」。

「建议」那一列只是按情绪字表＋反讽提示词猜的，**最终必须人逐条确认**：
自动加词会把反讽加反，这是这个项目踩过的坑（「抄底」曾被当成多头词）。

用法：
    python tools/lexicon_gap.py                 # 用本地缓存的最新股吧数据
    python tools/lexicon_gap.py --top 30 --json
    python tools/lexicon_gap.py --data data --min-count 2
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

# 「字面带情绪」的粗筛：只要帖子里有这些字，才值得看它为什么仍被判中性
EMOTION_CHARS = "惨麻哭骂坑套亏割跌崩死完蛋狗屎烂垃圾骗贪婪怕慌急天台上吊跳楼凉灭傻蠢笨"
EMOTION_RE = re.compile("[" + EMOTION_CHARS + "]" + "|！")

# 只有含这些字/词的片段才可能是情绪表达。光是高频没用——
# 「创业板」「上市公司」出现得再多也不带情绪。
HINT = re.compile(
    r"跌|破|割|套|亏|崩|死|完|凉|灭|守|顶|底|逃|接盘|空仓|跑|惨|麻|哭|骂|坑|垃圾|"
    r"骗|怕|慌|急|天台上|跳楼|新低|净流|拉|砸|抄|护|反攻|红|绿|亏钱|割肉"
)

NOISE = re.compile(
    r"明天|今天|昨天|上证|指数|大盘|科技|市场|个股|收盘|美股|茅台|银行|资金|"
    r"大家|什么|时候|一个|一天|现在|就是|还是|这个|那个|知道|可能|可以|如果"
)

# 判断「建议」用的弱信号：只用来排序和提示，不作为结论
NEG_CHARS = "惨麻哭骂坑套亏割跌崩死完蛋狗屎烂垃圾骗贪怕慌急天台上吊跳楼凉灭"
POS_CHARS = "涨红赚赢喜爽牛飞"
IRONY_CUES = re.compile(r"哈哈|呵呵|所谓|真会|真棒|厉害|稳中向好|见证历史|笑死|服了|醉了")

CJK = re.compile(r"^[\u4e00-\u9fa5]+$")
MAX_EXAMPLES = 3

# 常见虚词/中性词：它们混在「带情绪的帖子」里只是上下文，不是情绪本身，
# 不挡掉的话每月报告都会被「完成」「到底」「涨跌」刷榜。
STOPWORDS = {
    "完成", "完事", "补完", "拉完", "到底", "涨跌", "年底", "年初", "麻袋",
    "时候", "已经", "现在", "开始", "问题", "情况", "感觉",
}


def load_posts(data_dir: str):
    """读最近一天的股吧帖子。"""
    import pandas as pd

    fs = sorted(glob.glob(os.path.join(data_dir, "parquet", "guba", "*.parquet")))
    if not fs:
        return None
    return pd.read_parquet(fs[-1])


def known_phrases(lexicon: dict) -> set:
    known = set()
    for k in ("bullish_words", "bearish_words", "bullish_phrases",
              "bearish_phrases", "negation_words", "spam_keywords"):
        known |= set(lexicon.get(k) or [])
    return known


def _tokens(title: str) -> list:
    """jieba 切词，只留 2 字以上的纯汉字词。"""
    import jieba

    out = []
    for tok in jieba.cut(title):
        tok = tok.strip()
        if len(tok) >= 2 and CJK.match(tok):
            out.append(tok)
    return out


def suggest(phrase: str, examples: list, polarity: float = None) -> str:
    """猜一个归属，给人打底。

    首选「含这个词的帖子整体是偏多还是偏空」——候选词本身不在词库，
    它自己不计分，所以同帖其他词的分数就是它所在语境的真实方向。
    """
    if IRONY_CUES.search(" ".join(examples)):
        return "反讽？"
    if polarity is not None:
        if polarity <= -0.5:
            return "看空？"
        if polarity >= 0.5:
            return "看多？"
    neg = sum(1 for ch in phrase if ch in NEG_CHARS)
    pos = sum(1 for ch in phrase if ch in POS_CHARS)
    if neg > pos:
        return "看空？"
    if pos > neg:
        return "看多？"
    return "待定"


def _example_for_side(pairs: list, side: int):
    """挑一条指定方向的原文：side=1 找看多帖，-1 找看空帖。

    撞车时看「与建议相反」的那条最有信息量——它决定这个词该不该加。
    """
    for title, score in pairs:
        if score * side > 0:
            return title[:50]
    return None


def candidates(posts, lexicon: dict, top: int = 40, min_count: int = 2) -> list:
    """候选词 + 例句。按「出现在多少条不同帖子里」排序。"""
    from src.kit import text_sentiment as ts

    known = known_phrases(lexicon)
    titles = [str(t) for t in posts.get("title", [])]

    # 全量打一次分：候选词的「语境方向」靠它算
    scored = {}
    for title in titles:
        if title not in scored and not ts.is_spam(title, lexicon):
            scored[title] = ts.score_title(title, lexicon)

    counter = collections.Counter()
    examples = collections.defaultdict(list)
    for title in scored:
        if scored[title] != 0:            # 已经判出方向的不用管
            continue
        if not EMOTION_RE.search(title):
            continue
        for tok in set(_tokens(title)):
            if (tok in known or tok in STOPWORDS
                    or NOISE.search(tok) or not HINT.search(tok)):
                continue
            counter[tok] += 1
            if len(examples[tok]) < MAX_EXAMPLES:
                examples[tok].append(title)

    rows = []
    for phrase, count in counter.most_common():
        if count < min_count:
            break
        ex = examples[phrase]
        pairs = [(t, s) for t, s in scored.items() if phrase in t]
        hits = [s for _, s in pairs]
        polarity = sum(hits) / len(hits) if hits else None
        sug = suggest(phrase, ex, polarity)
        # 反向 = 含这个词、但帖子已经被判成相反方向的条数。
        # 例句只能证明「它出现在什么语境」，反向数才说明「方向是不是来自词本身」：
        # 「空仓」22% 出现在看多帖里（当踏空讲），加进去方向就反了。
        bull = sum(1 for s in hits if s > 0)
        bear = sum(1 for s in hits if s < 0)
        if sug.startswith("看空"):
            opposite, opposite_side = bull, 1
        elif sug.startswith("看多"):
            opposite, opposite_side = bear, -1
        else:
            opposite, opposite_side = None, 0
        rows.append({"phrase": phrase, "count": count,
                     "total": len(hits),
                     "bull": bull, "bear": bear,
                     "opposite": opposite, "opposite_side": opposite_side,
                     "opposite_ratio": (round(opposite / len(hits) * 100)
                                        if opposite is not None and hits else None),
                     "suggest": sug,
                     "polarity": round(polarity, 2) if hits else None,
                     "crash_example": _example_for_side(
                         pairs, opposite_side or (1 if bull <= bear else -1)),
                     "examples": ex})
        if len(rows) >= top:
            break
    return rows


def report(posts, lexicon: dict, top: int = 40, min_count: int = 2) -> dict:
    from src.kit import text_sentiment as ts

    titles = [str(t) for t in posts["title"].tolist()] if "title" in posts.columns else []
    neutral = suspicious = 0
    for t in set(titles):
        if ts.is_spam(t, lexicon):
            continue
        if ts.score_title(t, lexicon) == 0:
            neutral += 1
            if EMOTION_RE.search(t):
                suspicious += 1

    total = max(len(set(titles)), 1)
    return {
        "total_posts": len(titles),
        "unique_posts": len(set(titles)),
        "neutral_posts": neutral,
        "neutral_ratio": round(neutral / total * 100, 1),
        "suspicious_posts": suspicious,
        "suspicious_ratio": round(suspicious / max(neutral, 1) * 100, 1),
        "candidates": candidates(posts, lexicon, top, min_count),
    }


def format_markdown(r: dict) -> str:
    lines = [
        "## 词库体检",
        "",
        f"- 帖子总数：**{r['total_posts']}**（去重 {r['unique_posts']} 条）",
        f"- 判为中性：**{r['neutral_posts']}**（{r['neutral_ratio']}%）",
        f"- 其中字面带情绪：**{r['suspicious_posts']}**"
        f"（占中性帖 {r['suspicious_ratio']}%）",
        "",
    ]
    if r["suspicious_ratio"] > 40:
        lines.append("> ⚠️ 超过 40% 的中性帖字面带情绪，说明词库有盲区，建议补词。")
    else:
        lines.append("> 盲区比例正常，词库暂时够用。")

    lines += ["", "### 候选词（未收录，按出现帖数排序）", "",
              "| # | 候选 | 帖数 | 反向 | 建议 | 原文例句 |",
              "|---:|---|---:|---:|---|---|"]
    for i, c in enumerate(r["candidates"], 1):
        ex = " ／ ".join(e.replace("|", "｜")[:34] for e in c["examples"])
        if c.get("opposite_ratio") is None:
            rev = "—"
        else:
            rev = f"{c['opposite']}/{c['total']}（{c['opposite_ratio']}%）"
        lines.append(f"| {i} | `{c['phrase']}` | {c['count']} | {rev} | "
                     f"{c['suggest']} | {ex} |")

    # 撞车清单：同一个词既有看多帖又有看空帖，必看——
    # 可能是词中性（方向靠上下文），也可能是句子本身被判反了，两种处理完全不同。
    def _crash_ratio(c):
        if c["opposite_ratio"] is not None:
            return c["opposite_ratio"] / 100
        return min(c["bull"], c["bear"]) / c["total"]

    crashes = [c for c in r["candidates"] if c["total"] >= 5 and _crash_ratio(c) >= 0.15]
    if crashes:
        lines += ["", "### 反向撞车（同一个词两边都有，必看）", ""]
        for c in crashes:
            eg = c.get("crash_example")
            tail = f" —— 反向例：{eg}" if eg else ""
            lines.append(f"- `{c['phrase']}`：多 {c['bull']} / 空 {c['bear']}{tail}")
        lines += ["", "> 撞车要么是「词中性、方向靠上下文」（别加词），要么是"
                      "「句子被判反了」（那就该加，加词正好能修）。根区别在反向那几条长什么样。", ]

    lines += [
        "", "### 怎么处理", "",
        "「建议」是按情绪字表＋反讽提示词猜的，**只作参考，必须逐条看例句确认**。",
        "",
        "**「反向」才是关键**：含这个词、但帖子已经被判成相反方向的条数。"
        "例句只能证明它出现在什么语境；反向比例高，说明方向来自上下文、不来自词本身，"
        "加进词库会把好帖打到反面（「空仓」就是这样——它常在说别人踏空，其实看多）。",
        "",
        "- 反向 ≤10%：可以加",
        "- 反向 10~20%：慎重，最好只加语义本身带方向的词",
        "- 反向 >20%：别急着加，先看反向那几条是真判反了还是词本身中性",
        "",
        "1. 明显看空/恐慌 → `bearish_words`（词）或 `bearish_phrases`（短语）",
        "2. 明显看多/兴奋 → `bullish_words` / `bullish_phrases`（「赚麻了」这类也算这里）",
        "3. 反讽/阴阳怪气 → `bearish_regex`（写成「看多词 + 阴阳词」的组合）",
        "4. 中性名词 → 不用管",
        "",
        "改完跑 `python -m src.cli run` 看情绪分有没有变化。",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="词库体检：候选词 + 原文例句")
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    posts = load_posts(args.data)
    if posts is None or posts.empty:
        print("没有股吧数据，先跑 python -m src.cli fetch", file=sys.stderr)
        return 1
    from src.kit import text_sentiment as ts

    lexicon = ts.load_lexicon()
    r = report(posts, lexicon, args.top, args.min_count)
    print(json.dumps(r, ensure_ascii=False, indent=2) if args.json
          else format_markdown(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
