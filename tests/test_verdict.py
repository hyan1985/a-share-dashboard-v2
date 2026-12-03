"""总览结论句的测试：它要回答「最该防什么」，不是给操作指令。"""
from __future__ import annotations

import unittest

from src.render.build import _verdict


def ctx(risk=29.0, pct=50.0, breakdown=-5.8, breakout=0.9, broken=0.25,
        ladder=6, ups=85, label="温和上涨"):
    return {
        "regime": {"label": label, "tone": "warm"},
        "sentiment": {"score": 68.0, "percentile": pct},
        "risk": {"total": risk, "level": "中性",
                 "dimensions": [{"id": "concentration", "label": "资金集中度",
                                 "score": 7.5, "available": True}]},
        "levels": {"breakout": {"price": 3700.79, "distance_pct": breakout},
                   "breakdown": {"price": 3455.04, "distance_pct": breakdown}},
        "limit": {"broken_ratio": broken, "ladder": ladder, "up": ups},
    }


class VerdictTest(unittest.TestCase):
    def test_no_empty_advice(self):
        """不再出现「按计划执行」这种既不是预测也不是风险的空话。"""
        main, tone, why = _verdict(ctx(), 3667.76)
        self.assertNotIn("按计划执行", main)
        self.assertTrue(main)
        self.assertTrue(why)

    def test_high_risk_dominates(self):
        main, tone, _ = _verdict(ctx(risk=78), 3667.76)
        self.assertIn("下跌风险偏高", main)
        self.assertEqual(tone, "warn")

    def test_low_risk_is_warm(self):
        main, tone, _ = _verdict(ctx(risk=12, pct=50, breakout=5.0), 3667.76)
        self.assertIn("下跌风险偏低", main)
        self.assertEqual(tone, "warm")

    def test_near_breakdown_takes_priority(self):
        """离破位位只剩 1% 时，这句话必须先说破位，而不是讲上方压力。"""
        main, tone, _ = _verdict(ctx(risk=20, pct=60, breakdown=-1.0), 3667.76)
        self.assertIn("即将破位", main)
        self.assertNotIn("距破位位", main)   # 「距破位位只剩 x%」读着别扭，别写回去
        self.assertEqual(tone, "warn")

    def test_overheated_flags_chasing(self):
        main, _, _ = _verdict(ctx(risk=20, pct=92, breakout=5.0), 3667.76)
        self.assertIn("追高", main)

    def test_cold_sentiment_flags_falling_knife(self):
        main, tone, _ = _verdict(ctx(risk=20, pct=8, breakout=5.0), 3667.76)
        self.assertIn("接刀", main)
        self.assertEqual(tone, "cold")

    def test_why_line_has_evidence(self):
        _, _, why = _verdict(ctx(), 3667.76)
        for token in ("大跌风险", "情绪", "破位位", "炸板率"):
            self.assertIn(token, why)

    def test_missing_fields_do_not_crash(self):
        main, _, why = _verdict({}, 0)
        self.assertTrue(main)
        self.assertTrue(why)


if __name__ == "__main__":
    unittest.main()
