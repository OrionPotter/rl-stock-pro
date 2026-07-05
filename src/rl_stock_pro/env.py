from __future__ import annotations

from enum import IntEnum

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


FEATURE_COLUMNS = [
    "close_return",
    "intraday_return",
    "high_low_spread",
    "pct_chg",
    "turn_scaled",
    "volume_change",
    "amount_change",
    "ma_5_gap",
    "ma_10_gap",
    "pe_scaled",
    "pb_scaled",
    "ps_scaled",
    "pcf_scaled",
    "is_st",
    "tradestatus",
]


class TradeAction(IntEnum):
    SELL = 0
    HOLD = 1
    BUY = 2


def prepare_market_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = df.copy()

    close = feature_df["close"].astype(float)
    open_price = feature_df["open"].astype(float)
    high = feature_df["high"].astype(float)
    low = feature_df["low"].astype(float)

    feature_df["close_return"] = close.pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-0.2, 0.2)
    feature_df["intraday_return"] = ((close - open_price) / open_price).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-0.2, 0.2)
    feature_df["high_low_spread"] = ((high - low) / open_price).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(0.0, 0.5)
    feature_df["pct_chg"] = (feature_df["pctChg"].astype(float) / 100.0).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-0.2, 0.2)
    feature_df["turn_scaled"] = (feature_df["turn"].astype(float) / 100.0).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(0.0, 1.0)

    volume_log = np.log1p(feature_df["volume"].clip(lower=0.0).astype(float))
    amount_log = np.log1p(feature_df["amount"].clip(lower=0.0).astype(float))
    feature_df["volume_change"] = volume_log.diff().replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-3.0, 3.0)
    feature_df["amount_change"] = amount_log.diff().replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-3.0, 3.0)

    ma_5 = close.rolling(5, min_periods=1).mean()
    ma_10 = close.rolling(10, min_periods=1).mean()
    feature_df["ma_5_gap"] = (close / ma_5 - 1.0).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-0.2, 0.2)
    feature_df["ma_10_gap"] = (close / ma_10 - 1.0).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-0.3, 0.3)

    feature_df["pe_scaled"] = (feature_df["peTTM"].fillna(0.0).astype(float) / 100.0).clip(-5.0, 5.0)
    feature_df["pb_scaled"] = (feature_df["pbMRQ"].fillna(0.0).astype(float) / 20.0).clip(-5.0, 5.0)
    feature_df["ps_scaled"] = (feature_df["psTTM"].fillna(0.0).astype(float) / 20.0).clip(-5.0, 5.0)
    feature_df["pcf_scaled"] = (feature_df["pcfNcfTTM"].fillna(0.0).astype(float) / 50.0).clip(-5.0, 5.0)
    feature_df["is_st"] = feature_df["isST"].fillna(0.0).astype(float).clip(0.0, 1.0)
    feature_df["tradestatus"] = feature_df["tradestatus"].fillna(0.0).astype(float).clip(0.0, 1.0)

    feature_df = feature_df.reset_index(drop=True)
    return feature_df


class StockTradingEnv(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        window_size: int = 10,
        initial_cash: float = 10000.0,
        trading_fee: float = 0.001,
        data_prepared: bool = False,
    ) -> None:
        super().__init__()

        self.df = df.reset_index(drop=True) if data_prepared else prepare_market_dataframe(df)
        self.window_size = window_size
        self.initial_cash = initial_cash
        self.trading_fee = trading_fee
        self.features = self.df[FEATURE_COLUMNS].astype(np.float32).to_numpy()
        self.close_prices = self.df["close"].astype(np.float32).to_numpy()
        self.dates = self.df["date"].to_numpy()

        if len(self.df) <= self.window_size:
            raise ValueError(f"Dataset needs more than {self.window_size} rows, got {len(self.df)}")

        feature_size = len(FEATURE_COLUMNS) * self.window_size + 3
        self.action_space = spaces.Discrete(len(TradeAction))
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(feature_size,), dtype=np.float32)

        self.current_step = 0
        self.cash = 0.0
        self.shares = 0.0
        self.last_action = TradeAction.HOLD

    def _net_worth(self, price: float) -> float:
        return float(self.cash + self.shares * price)

    def _get_observation(self) -> np.ndarray:
        start_index = self.current_step - self.window_size + 1
        window = self.features[start_index : self.current_step + 1]
        current_price = float(self.close_prices[self.current_step])
        account_state = np.array(
            [
                self.cash / self.initial_cash,
                (self.shares * current_price) / self.initial_cash,
                float(self.last_action) / 2.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([window.flatten(), account_state]).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.current_step = self.window_size - 1
        self.cash = self.initial_cash
        self.shares = 0.0
        self.last_action = TradeAction.HOLD
        return self._get_observation(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        trade_action = TradeAction(int(action))
        current_price = float(self.close_prices[self.current_step])
        previous_equity = self._net_worth(current_price)

        if trade_action == TradeAction.BUY and self.cash > 0.0:
            gross_cash = self.cash
            fee = gross_cash * self.trading_fee
            shares_bought = max((gross_cash - fee) / current_price, 0.0)
            self.cash = 0.0
            self.shares += shares_bought
        elif trade_action == TradeAction.SELL and self.shares > 0.0:
            gross_value = self.shares * current_price
            fee = gross_value * self.trading_fee
            self.cash += gross_value - fee
            self.shares = 0.0

        self.last_action = trade_action
        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1
        truncated = False

        next_price = float(self.close_prices[self.current_step])
        current_equity = self._net_worth(next_price)
        reward = (current_equity - previous_equity) / self.initial_cash

        observation = self._get_observation()
        info = {
            "date": str(pd.Timestamp(self.dates[self.current_step]).date()),
            "price": next_price,
            "action": trade_action.name.lower(),
            "cash": self.cash,
            "shares": self.shares,
            "equity": current_equity,
        }
        return observation, float(reward), terminated, truncated, info

    def build_latest_observation(
        self,
        cash: float | None = None,
        shares: float = 0.0,
    ) -> np.ndarray:
        self.current_step = len(self.df) - 1
        self.cash = self.initial_cash if cash is None else cash
        self.shares = shares
        self.last_action = TradeAction.HOLD
        return self._get_observation()
