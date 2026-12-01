"""词库体检报告的测试：候选要是完整的词，而且得带原文例句。"""
from __future__ import annotations

import importlib.util
import os
import unittest

import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_tool():
    path = os.path.join(HERE, "tools", "lexicon_gap.py")
    spec = importlib.util.spec_from_file_location("lexicon_gap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gap = _load_tool()

LEX = {  # 空词库：让所有帖子都判中性，专心测候选提取
    "bullish_words": [], "bearish_words": [],
    "bullish_phrases": [], "bearish_phrases": [],
    "negation_words": [], "spam_keywords": [],
}


def frame(titles, clicks=None):
    return pd.DataFrame({"title": titles,
                         "clicks": clicks or [1] * len(titles)})


class CandidatesTest(unittest.TestCase):
    def test_candidate_is_a_word_not_a_fragment(self):
        posts = frame(["套住了吧", "进来就套住", "套住了", "明天继续"])
        rows = gap.candidates(posts, LEX, top=10, min_count=2)
        phrases = [r["phrase"] for r in rows]
        self.assertIn("套住", phrases)
        # 老实现是 3~6 字滑窗，会切出「套住了」这种碎片
        self.assertNotIn("套住了", phrases)

    def test_examples_attached(self):
        posts = frame(["套住了吧", "进来就套住", "套住了"])
        rows = {r["phrase"]: r for r in gap.candidates(posts, LEX, top=10, min_count=2)}
        self.assertGreaterEqual(len(rows["套住"]["examples"]), 2)
        self.assertTrue(all("套住" in e for e in rows["套住"]["examples"]))

    def test_min_count_filters_rare_words(self):
        posts = frame(["套住了", "今天天气不错"])
        rows = gap.candidates(posts, LEX, top=10, min_count=2)
        self.assertEqual(rows, [])

    def test_known_words_are_skipped(self):
        lex = dict(LEX, bearish_words=["套住"])
        posts = frame(["套住了吧", "进来就套住", "套住了"])
        phrases = [r["phrase"] for r in gap.candidates(posts, lex, top=10, min_count=2)]
        self.assertNotIn("套住", phrases)

    def test_report_keeps_counts(self):
        posts = frame(["套住了吧", "进来就套住", "套住了", "今天天气不错"])
        r = gap.report(posts, LEX, top=10, min_count=2)
        self.assertEqual(r["total_posts"], 4)
        self.assertEqual(r["neutral_posts"], 4)
        self.assertIn("候选词", gap.format_markdown(r))


if __name__ == "__main__":
    unittest.main()
