"""股吧文本情绪：词典打分的边界与聚合测试。"""
from __future__ import annotations

import unittest

import pandas as pd

from src.kit import text_sentiment as ts

LEX = {
    "bullish_words": ["涨停", "起飞", "抄底"],
    "bearish_words": ["跌停", "暴跌", "割肉"],
    "bullish_phrases": ["关灯吃面"],
    "bearish_phrases": ["牛回速归"],
    "negation_words": ["不", "没", "别"],
    "spam_keywords": ["配资", "加群"],
}


class ScoreTitleTest(unittest.TestCase):
    def test_bullish(self):
        self.assertGreater(ts.score_title("明天要涨停了", LEX), 0)

    def test_bearish(self):
        self.assertLess(ts.score_title("又是一根暴跌", LEX), 0)

    def test_neutral(self):
        self.assertEqual(ts.score_title("今天天气不错", LEX), 0)

    def test_negation_flips_bullish_word(self):
        """「不涨停」应该算看空，而不是看多。"""
        self.assertLess(ts.score_title("这股不涨停", LEX), 0)

    def test_negation_flips_bearish_word(self):
        """「不会跌停」应该算看多。"""
        self.assertGreater(ts.score_title("不会跌停", LEX), 0)

    def test_bearish_phrase_takes_precedence(self):
        # 「牛回速归」是空头短语，不应被拆成单词
        self.assertLess(ts.score_title("牛回速归", LEX), 0)

    def test_bullish_phrase_is_removed_before_words(self):
        # 「关灯吃面」本身是看空梗，词典里设为多头短语仅用于验证短语优先
        score = ts.score_title("关灯吃面", LEX)
        self.assertEqual(score, 1)

    def test_empty_title(self):
        self.assertEqual(ts.score_title("", LEX), 0)


class SpamTest(unittest.TestCase):
    def test_detects_spam(self):
        self.assertTrue(ts.is_spam("加群带你炒股", LEX))
        self.assertFalse(ts.is_spam("今天亏麻了", LEX))


class AnalyzeTest(unittest.TestCase):
    def make(self, titles):
        return pd.DataFrame({"title": titles, "publish_date": "2026-10-19"})

    def test_aggregate_sentiment(self):
        posts = self.make(["涨停", "起飞", "抄底", "暴跌"])
        result = ts.analyze(posts, LEX)
        self.assertEqual(result["bull_posts"], 3)
        self.assertEqual(result["bear_posts"], 1)
        self.assertGreater(result["sentiment"], 0)
        self.assertGreater(result["score"], 50)

    def test_spam_excluded(self):
        posts = self.make(["涨停", "加群领牛股", "配资找我"])
        result = ts.analyze(posts, LEX)
        self.assertEqual(result["spam_posts"], 2)
        self.assertEqual(result["scored"], 1)

    def test_all_neutral_yields_zero(self):
        posts = self.make(["今天天气不错", "随便说说"])
        result = ts.analyze(posts, LEX)
        self.assertEqual(result["sentiment"], 0.0)
        self.assertEqual(result["score"], 50.0)

    def test_empty_input(self):
        result = ts.analyze(pd.DataFrame(), LEX)
        self.assertIsNone(result["sentiment"])
        self.assertEqual(result["posts"], 0)

    def test_sentiment_bounds(self):
        only_bull = ts.analyze(self.make(["涨停", "起飞"]), LEX)
        self.assertAlmostEqual(only_bull["sentiment"], 1.0)
        self.assertAlmostEqual(only_bull["score"], 100.0)


class RealLexiconTest(unittest.TestCase):
    """直接测 config/lexicon.yaml：这几个坑都踩过，别再加回去。

    2026-12-01 复盘 3415 条真实帖子时发现，反讽这一层有三处方向判反，
    全在词库里而不在代码里，所以测试得盯住真词库。
    """

    @classmethod
    def setUpClass(cls):
        cls.lex = ts.load_lexicon()

    def test_niu_hui_su_gui_is_irony(self):
        """「牛回速归」是反讽梗；同时挂进 bullish_phrases 会让正则永远失效。"""
        self.assertLess(ts.score_title("牛回速归", self.lex), 0)
        self.assertLess(ts.score_title("老乡们牛回速归", self.lex), 0)

    def test_zhuan_ma_le_is_bullish(self):
        """「赚麻了/赢麻了」是赚钱了，别被 `麻了` 抓成自嘲割肉。"""
        self.assertGreater(ts.score_title("这两天赢麻了", self.lex), 0)

    def test_literal_man_niu_not_irony(self):
        """裸的「慢牛」是政策词，正经讨论不能按反讽扣分。"""
        self.assertGreaterEqual(ts.score_title("调整结束，慢牛继续", self.lex), 0)
        # 但带嘲讽语境的仍旧算空
        self.assertLess(ts.score_title("这哪里是慢牛？", self.lex), 0)
        self.assertLess(ts.score_title("说好的慢牛呢", self.lex), 0)

    def test_semantic_batch_two(self):
        """2026-12-01 语义复核加的一批：情绪/状态/动作词，别被误删。"""
        for title in ("进来了就套住", "解套遥遥无期", "又亏了", "有点害怕",
                      "明天发套", "开始套人", "市场恐慌", "又是老套路",
                      "跌破支撑"):
            self.assertLess(ts.score_title(title, self.lex), 0, title)
        self.assertGreater(ts.score_title("超跌反弹", self.lex), 0)
        # 「不跌破」靠否定词翻转，不能算成空
        self.assertGreater(ts.score_title("不跌破3592就是看多", self.lex), 0)


if __name__ == "__main__":
    unittest.main()
