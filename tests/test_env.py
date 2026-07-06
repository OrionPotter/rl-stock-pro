from __future__ import annotations

import unittest

import pandas as pd

from rl_stock_pro.env import StockTradingEnv, TradeAction


def build_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "open": [10.0, 10.2, 10.4, 10.6, 10.8],
            "high": [10.4, 10.5, 10.8, 11.0, 11.2],
            "low": [9.8, 10.0, 10.1, 10.4, 10.6],
            "close": [10.0, 10.3, 10.5, 10.7, 10.9],
            "volume": [1000, 1000, 1000, 1000, 1000],
            "amount": [10_000, 10_300, 10_500, 10_700, 10_900],
            "pctChg": [0.0, 10.0, 0.5, -10.0, 0.8],
            "turn": [1.0, 1.0, 1.0, 1.0, 1.0],
            "peTTM": [10.0, 10.0, 10.0, 10.0, 10.0],
            "pbMRQ": [1.0, 1.0, 1.0, 1.0, 1.0],
            "psTTM": [1.0, 1.0, 1.0, 1.0, 1.0],
            "pcfNcfTTM": [1.0, 1.0, 1.0, 1.0, 1.0],
            "isST": [0.0, 0.0, 0.0, 0.0, 0.0],
            "tradestatus": [1.0, 1.0, 1.0, 1.0, 1.0],
            "close_return": [0.0, 0.01, 0.01, 0.01, 0.01],
            "intraday_return": [0.0, 0.01, 0.01, 0.01, 0.01],
            "high_low_spread": [0.01, 0.01, 0.01, 0.01, 0.01],
            "pct_chg": [0.0, 0.1, 0.005, -0.1, 0.008],
            "turn_scaled": [0.01, 0.01, 0.01, 0.01, 0.01],
            "volume_change": [0.0, 0.0, 0.0, 0.0, 0.0],
            "amount_change": [0.0, 0.0, 0.0, 0.0, 0.0],
            "ma_5_gap": [0.0, 0.0, 0.0, 0.0, 0.0],
            "ma_10_gap": [0.0, 0.0, 0.0, 0.0, 0.0],
            "pe_scaled": [0.1, 0.1, 0.1, 0.1, 0.1],
            "pb_scaled": [0.1, 0.1, 0.1, 0.1, 0.1],
            "ps_scaled": [0.1, 0.1, 0.1, 0.1, 0.1],
            "pcf_scaled": [0.1, 0.1, 0.1, 0.1, 0.1],
            "is_st": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )


class TradingConstraintTests(unittest.TestCase):
    def test_buy_respects_min_trade_lot(self) -> None:
        env = StockTradingEnv(
            build_frame(),
            window_size=2,
            initial_cash=10_000.0,
            trading_fee=0.001,
            position_step=0.5,
            min_trade_shares=100,
            slippage=0.0,
            stamp_duty=0.001,
            data_prepared=True,
        )
        env.reset()
        env.current_step = 2
        _, _, _, _, info = env.step(TradeAction.BUY)

        self.assertEqual(info["execution_status"], "filled_buy")
        self.assertEqual(info["executed_shares"] % 100, 0)
        self.assertGreater(info["executed_shares"], 0)

    def test_limit_down_blocks_sell(self) -> None:
        env = StockTradingEnv(
            build_frame(),
            window_size=2,
            initial_cash=10_000.0,
            trading_fee=0.001,
            position_step=1.0,
            min_trade_shares=100,
            slippage=0.0,
            stamp_duty=0.001,
            data_prepared=True,
        )
        env.reset()
        env.current_step = 3
        env.shares = 500
        env.cash = 0.0

        _, _, _, _, info = env.step(TradeAction.SELL)
        self.assertEqual(info["execution_status"], "blocked_limit_down")
        self.assertEqual(info["executed_shares"], 0)


if __name__ == "__main__":
    unittest.main()
