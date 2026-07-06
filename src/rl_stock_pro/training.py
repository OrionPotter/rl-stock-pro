from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_stock_pro.data import ARTIFACTS_DIR, RUNS_DIR, load_dataset, model_dir_for_symbol, sanitize_symbol
from rl_stock_pro.env import StockTradingEnv, TradeAction, prepare_market_dataframe

SIGNALS_DIR = ARTIFACTS_DIR / "signals"
BATCHES_DIR = ARTIFACTS_DIR / "batches"


@dataclass(slots=True)
class TrainConfig:
    symbol: str
    train_path: str
    validation_path: str
    test_path: str
    total_timesteps: int = 30_000
    parallel_runs: int = 5
    window_size: int = 10
    initial_cash: float = 10_000.0
    trading_fee: float = 0.001
    position_step: float = 0.25
    min_trade_shares: int = 100
    slippage: float = 0.0005
    stamp_duty: float = 0.001
    buy_limit_pct: float = 0.098
    sell_limit_pct: float = -0.098
    learning_rate: float = 3e-4
    n_steps: int = 512
    batch_size: int = 256
    gamma: float = 0.99
    seed: int = 42
    device: str = "cpu"
    artifact_namespace: str | None = None


@dataclass(slots=True)
class RunResult:
    run_index: int
    seed: int
    model_path: str
    validation_metrics_path: str
    validation_trace_path: str
    test_metrics_path: str
    test_trace_path: str
    validation_score: float
    validation_total_return_pct: float
    validation_excess_return_pct: float
    validation_sharpe_ratio: float
    validation_max_drawdown_pct: float
    test_total_return_pct: float
    test_excess_return_pct: float
    test_sharpe_ratio: float
    test_max_drawdown_pct: float


@dataclass(slots=True)
class WalkForwardConfig:
    symbol: str
    dataset_path: str
    train_size: int
    test_size: int
    step_size: int
    total_timesteps: int = 30_000
    parallel_runs: int = 5
    window_size: int = 10
    initial_cash: float = 10_000.0
    trading_fee: float = 0.001
    position_step: float = 0.25
    min_trade_shares: int = 100
    slippage: float = 0.0005
    stamp_duty: float = 0.001
    buy_limit_pct: float = 0.098
    sell_limit_pct: float = -0.098
    learning_rate: float = 3e-4
    n_steps: int = 512
    batch_size: int = 256
    gamma: float = 0.99
    seed: int = 42
    device: str = "cpu"


TRADING_DAYS_PER_YEAR = 252


def _validate_train_config(config: TrainConfig) -> None:
    if config.parallel_runs < 1:
        raise ValueError("--parallel-runs must be at least 1.")
    if config.total_timesteps < 1:
        raise ValueError("--timesteps must be at least 1.")
    if config.window_size < 2:
        raise ValueError("--window-size must be at least 2.")
    if config.initial_cash <= 0:
        raise ValueError("--initial-cash must be positive.")
    if not 0 <= config.trading_fee < 1:
        raise ValueError("--trading-fee must be in [0, 1).")
    if not 0 < config.position_step <= 1:
        raise ValueError("--position-step must be in (0, 1].")
    if config.min_trade_shares < 1:
        raise ValueError("--min-trade-shares must be at least 1.")
    if config.slippage < 0:
        raise ValueError("--slippage must be non-negative.")
    if config.stamp_duty < 0:
        raise ValueError("--stamp-duty must be non-negative.")
    if config.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive.")
    if config.n_steps < 2:
        raise ValueError("--n-steps must be at least 2.")
    if config.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")


def _validate_walk_forward_config(config: WalkForwardConfig) -> None:
    if config.train_size < 2:
        raise ValueError("--train-size must be at least 2.")
    if config.test_size < 2:
        raise ValueError("--test-size must be at least 2.")
    if config.step_size < 1:
        raise ValueError("--step-size must be at least 1.")
    _validate_train_config(
        TrainConfig(
            symbol=config.symbol,
            train_path=config.dataset_path,
            validation_path=config.dataset_path,
            test_path=config.dataset_path,
            total_timesteps=config.total_timesteps,
            parallel_runs=config.parallel_runs,
            window_size=config.window_size,
            initial_cash=config.initial_cash,
            trading_fee=config.trading_fee,
            position_step=config.position_step,
            min_trade_shares=config.min_trade_shares,
            slippage=config.slippage,
            stamp_duty=config.stamp_duty,
            buy_limit_pct=config.buy_limit_pct,
            sell_limit_pct=config.sell_limit_pct,
            learning_rate=config.learning_rate,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            gamma=config.gamma,
            seed=config.seed,
            device=config.device,
        )
    )
    if config.train_size <= config.window_size:
        raise ValueError("--train-size must be larger than --window-size.")
    if config.test_size <= config.window_size:
        raise ValueError("--test-size must be larger than --window-size.")


def _make_env(
    df: pd.DataFrame,
    window_size: int,
    initial_cash: float,
    trading_fee: float,
    position_step: float,
    min_trade_shares: int,
    slippage: float,
    stamp_duty: float,
    buy_limit_pct: float,
    sell_limit_pct: float,
):
    def factory():
        return Monitor(
            StockTradingEnv(
                df,
                window_size=window_size,
                initial_cash=initial_cash,
                trading_fee=trading_fee,
                position_step=position_step,
                min_trade_shares=min_trade_shares,
                slippage=slippage,
                stamp_duty=stamp_duty,
                buy_limit_pct=buy_limit_pct,
                sell_limit_pct=sell_limit_pct,
                data_prepared=True,
            )
        )

    return factory


def _build_trace_dataframe(trace: list[dict[str, Any]]) -> pd.DataFrame:
    if not trace:
        return pd.DataFrame(
            columns=[
                "date",
                "action",
                "price",
                "cash",
                "shares",
                "equity",
                "reward",
                "position_pct",
                "execution_status",
                "executed_shares",
                "fee_paid",
            ]
        )
    trace_df = pd.DataFrame(trace)
    trace_df["date"] = pd.to_datetime(trace_df["date"])
    return trace_df


def _safe_float(value: Any) -> float:
    if pd.isna(value):
        return 0.0
    return float(value)


def _compute_max_drawdown(equity_curve: pd.Series) -> float:
    running_peak = equity_curve.cummax()
    drawdown = equity_curve / running_peak - 1.0
    return _safe_float(drawdown.min()) if not drawdown.empty else 0.0


def _compute_performance_metrics(trace: list[dict[str, Any]], initial_cash: float) -> dict[str, Any]:
    trace_df = _build_trace_dataframe(trace)
    if trace_df.empty:
        return {
            "steps": 0,
            "final_equity": initial_cash,
            "total_return_pct": 0.0,
            "annualized_return_pct": 0.0,
            "annualized_volatility_pct": 0.0,
            "avg_daily_return_pct": 0.0,
            "win_rate_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "num_trades": 0,
            "action_counts": {action.name.lower(): 0 for action in TradeAction},
        }

    equity_curve = trace_df["equity"].astype(float)
    daily_returns = equity_curve.pct_change().replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
    steps = len(trace_df)
    final_equity = _safe_float(equity_curve.iloc[-1])
    total_return = final_equity / initial_cash - 1.0
    annualized_return = (final_equity / initial_cash) ** (TRADING_DAYS_PER_YEAR / steps) - 1.0 if steps > 0 else 0.0
    volatility = _safe_float(daily_returns.std(ddof=0)) * (TRADING_DAYS_PER_YEAR**0.5)
    avg_daily_return = _safe_float(daily_returns.mean())
    win_rate = _safe_float((daily_returns > 0).mean())
    sharpe_ratio = _safe_float(daily_returns.mean()) / _safe_float(daily_returns.std(ddof=0)) * (TRADING_DAYS_PER_YEAR**0.5) if _safe_float(daily_returns.std(ddof=0)) > 0 else 0.0
    max_drawdown = _compute_max_drawdown(equity_curve)

    action_counter = Counter(str(action) for action in trace_df["action"])
    action_counts = {action.name.lower(): int(action_counter.get(action.name.lower(), 0)) for action in TradeAction}
    num_trades = action_counts["buy"] + action_counts["sell"]

    return {
        "steps": steps,
        "final_equity": final_equity,
        "total_return_pct": total_return * 100.0,
        "annualized_return_pct": annualized_return * 100.0,
        "annualized_volatility_pct": volatility * 100.0,
        "avg_daily_return_pct": avg_daily_return * 100.0,
        "win_rate_pct": win_rate * 100.0,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown_pct": max_drawdown * 100.0,
        "num_trades": num_trades,
        "action_counts": action_counts,
    }


def _build_buy_and_hold_trace(df: pd.DataFrame, window_size: int, initial_cash: float, trading_fee: float) -> list[dict[str, Any]]:
    if len(df) <= window_size:
        raise ValueError(f"Dataset needs more than {window_size} rows, got {len(df)}")

    entry_index = window_size - 1
    entry_price = float(df.iloc[entry_index]["close"])
    fee = initial_cash * trading_fee
    shares = max((initial_cash - fee) / entry_price, 0.0)
    trace: list[dict[str, Any]] = []

    for row_index in range(entry_index + 1, len(df)):
        row = df.iloc[row_index]
        price = float(row["close"])
        equity = shares * price
        trace.append(
            {
                "date": str(pd.Timestamp(row["date"]).date()),
                "action": "buy" if row_index == entry_index + 1 else "hold",
                "price": price,
                "cash": 0.0,
                "shares": shares,
                "equity": equity,
                "reward": 0.0 if not trace else (equity - trace[-1]["equity"]) / initial_cash,
            }
        )
    return trace


def _build_benchmark_metrics(df: pd.DataFrame, window_size: int, initial_cash: float, trading_fee: float) -> dict[str, Any]:
    benchmark_trace = _build_buy_and_hold_trace(df, window_size, initial_cash, trading_fee)
    benchmark_metrics = _compute_performance_metrics(benchmark_trace, initial_cash)
    return {
        "strategy": "buy_and_hold",
        **benchmark_metrics,
    }


def _attach_benchmark(metrics: dict[str, Any], benchmark_metrics: dict[str, Any]) -> dict[str, Any]:
    combined = dict(metrics)
    combined["benchmark"] = benchmark_metrics
    combined["excess_return_pct"] = combined["total_return_pct"] - benchmark_metrics["total_return_pct"]
    combined["excess_annualized_return_pct"] = combined["annualized_return_pct"] - benchmark_metrics["annualized_return_pct"]
    return combined


def _score_selection_metrics(metrics: dict[str, Any]) -> float:
    return (
        float(metrics["excess_return_pct"])
        + 2.0 * float(metrics["sharpe_ratio"])
        + 0.1 * float(metrics["win_rate_pct"])
        + 0.05 * float(metrics["annualized_return_pct"])
        - 0.1 * abs(float(metrics["max_drawdown_pct"]))
    )


def _selection_key(result: RunResult) -> tuple[float, float, float, float]:
    return (
        result.validation_score,
        result.validation_excess_return_pct,
        result.validation_sharpe_ratio,
        result.validation_total_return_pct,
    )


def _build_run_root(symbol: str, artifact_namespace: str | None) -> Path:
    base_name = sanitize_symbol(symbol)
    if artifact_namespace:
        return ARTIFACTS_DIR / artifact_namespace / base_name
    return RUNS_DIR / base_name


def _build_model_root(symbol: str, artifact_namespace: str | None) -> Path:
    if artifact_namespace:
        return ARTIFACTS_DIR / artifact_namespace / sanitize_symbol(symbol) / "model"
    return model_dir_for_symbol(symbol)


def evaluate_model(
    model: PPO,
    df: pd.DataFrame,
    window_size: int,
    initial_cash: float,
    trading_fee: float,
    position_step: float,
    min_trade_shares: int,
    slippage: float,
    stamp_duty: float,
    buy_limit_pct: float,
    sell_limit_pct: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env = StockTradingEnv(
        df,
        window_size=window_size,
        initial_cash=initial_cash,
        trading_fee=trading_fee,
        position_step=position_step,
        min_trade_shares=min_trade_shares,
        slippage=slippage,
        stamp_duty=stamp_duty,
        buy_limit_pct=buy_limit_pct,
        sell_limit_pct=sell_limit_pct,
        data_prepared=True,
    )
    observation, _ = env.reset()

    total_reward = 0.0
    trace: list[dict[str, Any]] = []

    while True:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        trace.append(
            {
                "date": info["date"],
                "action": info["action"],
                "price": info["price"],
                "cash": info["cash"],
                "shares": info["shares"],
                "equity": info["equity"],
                "reward": reward,
                "position_pct": info["position_pct"],
                "execution_status": info["execution_status"],
                "executed_shares": info["executed_shares"],
                "fee_paid": info["fee_paid"],
            }
        )
        if terminated or truncated:
            break

    metrics = _compute_performance_metrics(trace, initial_cash)
    metrics["total_reward"] = total_reward
    metrics = _attach_benchmark(
        metrics,
        _build_benchmark_metrics(df, window_size=window_size, initial_cash=initial_cash, trading_fee=trading_fee),
    )
    return metrics, trace


def _train_single_run(
    config: TrainConfig,
    run_index: int,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> RunResult:
    torch.set_num_threads(1)
    seed = config.seed + run_index

    run_dir = _build_run_root(config.symbol, config.artifact_namespace) / f"run_{run_index:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)

    env = DummyVecEnv(
        [
            _make_env(
                train_df,
                window_size=config.window_size,
                initial_cash=config.initial_cash,
                trading_fee=config.trading_fee,
                position_step=config.position_step,
                min_trade_shares=config.min_trade_shares,
                slippage=config.slippage,
                stamp_duty=config.stamp_duty,
                buy_limit_pct=config.buy_limit_pct,
                sell_limit_pct=config.sell_limit_pct,
            )
        ]
    )

    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        gamma=config.gamma,
        seed=seed,
        device=config.device,
        policy_kwargs={"net_arch": [128, 128]},
    )
    model.learn(total_timesteps=config.total_timesteps, progress_bar=False)

    validation_metrics, validation_trace = evaluate_model(
        model,
        validation_df,
        window_size=config.window_size,
        initial_cash=config.initial_cash,
        trading_fee=config.trading_fee,
        position_step=config.position_step,
        min_trade_shares=config.min_trade_shares,
        slippage=config.slippage,
        stamp_duty=config.stamp_duty,
        buy_limit_pct=config.buy_limit_pct,
        sell_limit_pct=config.sell_limit_pct,
    )
    test_metrics, test_trace = evaluate_model(
        model,
        test_df,
        window_size=config.window_size,
        initial_cash=config.initial_cash,
        trading_fee=config.trading_fee,
        position_step=config.position_step,
        min_trade_shares=config.min_trade_shares,
        slippage=config.slippage,
        stamp_duty=config.stamp_duty,
        buy_limit_pct=config.buy_limit_pct,
        sell_limit_pct=config.sell_limit_pct,
    )

    model_path = run_dir / "model"
    validation_trace_path = run_dir / "validation_trace.csv"
    validation_metrics_path = run_dir / "validation_metrics.json"
    test_trace_path = run_dir / "test_trace.csv"
    test_metrics_path = run_dir / "test_metrics.json"
    model.save(model_path)
    pd.DataFrame(validation_trace).to_csv(validation_trace_path, index=False)
    pd.DataFrame(test_trace).to_csv(test_trace_path, index=False)

    validation_metrics_payload = {
        "symbol": config.symbol,
        "run_index": run_index,
        "seed": seed,
        "train_path": config.train_path,
        "validation_path": config.validation_path,
        "selection_score": _score_selection_metrics(validation_metrics),
        **validation_metrics,
    }
    test_metrics_payload = {
        "symbol": config.symbol,
        "run_index": run_index,
        "seed": seed,
        "train_path": config.train_path,
        "validation_path": config.validation_path,
        "test_path": config.test_path,
        **test_metrics,
    }
    validation_metrics_path.write_text(
        json.dumps(validation_metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    test_metrics_path.write_text(
        json.dumps(test_metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return RunResult(
        run_index=run_index,
        seed=seed,
        model_path=str(model_path.with_suffix(".zip")),
        validation_metrics_path=str(validation_metrics_path),
        validation_trace_path=str(validation_trace_path),
        test_metrics_path=str(test_metrics_path),
        test_trace_path=str(test_trace_path),
        validation_score=float(_score_selection_metrics(validation_metrics)),
        validation_total_return_pct=float(validation_metrics["total_return_pct"]),
        validation_excess_return_pct=float(validation_metrics["excess_return_pct"]),
        validation_sharpe_ratio=float(validation_metrics["sharpe_ratio"]),
        validation_max_drawdown_pct=float(validation_metrics["max_drawdown_pct"]),
        test_total_return_pct=float(test_metrics["total_return_pct"]),
        test_excess_return_pct=float(test_metrics["excess_return_pct"]),
        test_sharpe_ratio=float(test_metrics["sharpe_ratio"]),
        test_max_drawdown_pct=float(test_metrics["max_drawdown_pct"]),
    )


def _train_parallel_on_data(
    config: TrainConfig,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    _validate_train_config(config)

    model_root = _build_model_root(config.symbol, config.artifact_namespace)
    model_root.mkdir(parents=True, exist_ok=True)
    max_workers = min(config.parallel_runs, os.cpu_count() or 1)

    results: list[RunResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_train_single_run, config, run_index, train_df, validation_df, test_df): run_index
            for run_index in range(config.parallel_runs)
        }
        for future in as_completed(futures):
            results.append(future.result())

    if not results:
        raise RuntimeError("No training runs completed.")

    best_run = max(results, key=_selection_key)
    best_model_path = model_root / "best_model.zip"
    best_validation_metrics_path = model_root / "best_validation_metrics.json"
    best_validation_trace_path = model_root / "best_validation_trace.csv"
    best_test_metrics_path = model_root / "best_test_metrics.json"
    best_test_trace_path = model_root / "best_test_trace.csv"
    summary_path = model_root / "training_summary.json"

    shutil.copy2(best_run.model_path, best_model_path)
    shutil.copy2(best_run.validation_metrics_path, best_validation_metrics_path)
    shutil.copy2(best_run.validation_trace_path, best_validation_trace_path)
    shutil.copy2(best_run.test_metrics_path, best_test_metrics_path)
    shutil.copy2(best_run.test_trace_path, best_test_trace_path)

    best_validation_metrics = json.loads(best_validation_metrics_path.read_text(encoding="utf-8"))
    best_test_metrics = json.loads(best_test_metrics_path.read_text(encoding="utf-8"))

    summary = {
        "symbol": config.symbol,
        "best_run_index": best_run.run_index,
        "best_model_path": str(best_model_path),
        "selection_policy": "best validation score, test set held out for final evaluation only",
        "best_validation_metrics_path": str(best_validation_metrics_path),
        "best_validation_trace_path": str(best_validation_trace_path),
        "best_test_metrics_path": str(best_test_metrics_path),
        "best_test_trace_path": str(best_test_trace_path),
        "best_validation_metrics": best_validation_metrics,
        "best_test_metrics": best_test_metrics,
        "config": asdict(config),
        "runs": [asdict(result) for result in sorted(results, key=lambda item: item.run_index)],
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def train_parallel(config: TrainConfig) -> dict[str, Any]:
    train_df = prepare_market_dataframe(load_dataset(Path(config.train_path)))
    validation_df = prepare_market_dataframe(load_dataset(Path(config.validation_path)))
    test_df = prepare_market_dataframe(load_dataset(Path(config.test_path)))
    return _train_parallel_on_data(config, train_df, validation_df, test_df)


def load_training_summary(symbol: str) -> dict[str, Any]:
    summary_path = model_dir_for_symbol(symbol) / "training_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Training summary not found: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def backtest_model(
    symbol: str,
    model_path: Path,
    dataset_path: Path,
    window_size: int,
    initial_cash: float,
    trading_fee: float,
    position_step: float,
    min_trade_shares: int,
    slippage: float,
    stamp_duty: float,
    buy_limit_pct: float,
    sell_limit_pct: float,
    trace_output_path: Path | None = None,
) -> dict[str, Any]:
    df = prepare_market_dataframe(load_dataset(dataset_path))
    model = PPO.load(model_path, device="cpu")
    metrics, trace = evaluate_model(
        model,
        df,
        window_size=window_size,
        initial_cash=initial_cash,
        trading_fee=trading_fee,
        position_step=position_step,
        min_trade_shares=min_trade_shares,
        slippage=slippage,
        stamp_duty=stamp_duty,
        buy_limit_pct=buy_limit_pct,
        sell_limit_pct=sell_limit_pct,
    )

    if trace_output_path is not None:
        trace_output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(trace).to_csv(trace_output_path, index=False)

    return {
        "symbol": symbol,
        "model_path": str(model_path),
        "dataset_path": str(dataset_path),
        "window_size": window_size,
        "initial_cash": initial_cash,
        "trading_fee": trading_fee,
        "position_step": position_step,
        "min_trade_shares": min_trade_shares,
        "slippage": slippage,
        "stamp_duty": stamp_duty,
        "metrics": metrics,
        "trace_path": str(trace_output_path) if trace_output_path is not None else None,
    }


def _iter_walk_forward_folds(df: pd.DataFrame, train_size: int, test_size: int, step_size: int) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    folds: list[tuple[int, pd.DataFrame, pd.DataFrame]] = []
    fold_index = 0
    max_start = len(df) - train_size - test_size
    for start_index in range(0, max_start + 1, step_size):
        train_df = df.iloc[start_index : start_index + train_size].reset_index(drop=True)
        test_df = df.iloc[start_index + train_size : start_index + train_size + test_size].reset_index(drop=True)
        folds.append((fold_index, train_df, test_df))
        fold_index += 1
    return folds


def _summarize_walk_forward_folds(folds: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = [
        "total_return_pct",
        "annualized_return_pct",
        "annualized_volatility_pct",
        "sharpe_ratio",
        "max_drawdown_pct",
        "excess_return_pct",
        "excess_annualized_return_pct",
        "num_trades",
    ]
    summary: dict[str, Any] = {"num_folds": len(folds)}
    if not folds:
        for key in metric_keys:
            summary[f"avg_{key}"] = 0.0
        return summary

    for key in metric_keys:
        values = [float(fold["metrics"][key]) for fold in folds]
        summary[f"avg_{key}"] = sum(values) / len(values)

    outperform_count = sum(1 for fold in folds if float(fold["metrics"]["excess_return_pct"]) > 0)
    summary["outperform_ratio"] = outperform_count / len(folds)
    return summary


def _split_train_validation_fold(
    train_df: pd.DataFrame,
    window_size: int,
    validation_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    minimum_validation_rows = window_size + 1
    validation_rows = max(minimum_validation_rows, int(len(train_df) * validation_ratio))
    validation_rows = min(validation_rows, len(train_df) - minimum_validation_rows)
    if validation_rows < minimum_validation_rows:
        raise ValueError("Walk-forward train window is too small to create a validation split.")
    return (
        train_df.iloc[:-validation_rows].reset_index(drop=True),
        train_df.iloc[-validation_rows:].reset_index(drop=True),
    )


def walk_forward_train(config: WalkForwardConfig) -> dict[str, Any]:
    _validate_walk_forward_config(config)
    raw_df = load_dataset(Path(config.dataset_path))
    folds = _iter_walk_forward_folds(raw_df, config.train_size, config.test_size, config.step_size)
    if not folds:
        raise ValueError("No valid walk-forward folds could be generated from the dataset and window sizes.")

    symbol_root = ARTIFACTS_DIR / "walk_forward" / sanitize_symbol(config.symbol)
    symbol_root.mkdir(parents=True, exist_ok=True)

    fold_summaries: list[dict[str, Any]] = []
    for fold_index, train_df, test_df in folds:
        fit_train_df, validation_df = _split_train_validation_fold(train_df, window_size=config.window_size)
        train_range = {
            "start": str(pd.Timestamp(fit_train_df.iloc[0]["date"]).date()),
            "end": str(pd.Timestamp(fit_train_df.iloc[-1]["date"]).date()),
        }
        validation_range = {
            "start": str(pd.Timestamp(validation_df.iloc[0]["date"]).date()),
            "end": str(pd.Timestamp(validation_df.iloc[-1]["date"]).date()),
        }
        test_range = {
            "start": str(pd.Timestamp(test_df.iloc[0]["date"]).date()),
            "end": str(pd.Timestamp(test_df.iloc[-1]["date"]).date()),
        }
        fold_config = TrainConfig(
            symbol=config.symbol,
            train_path=f"{config.dataset_path}#fold_train_{fold_index:02d}",
            validation_path=f"{config.dataset_path}#fold_validation_{fold_index:02d}",
            test_path=f"{config.dataset_path}#fold_test_{fold_index:02d}",
            total_timesteps=config.total_timesteps,
            parallel_runs=config.parallel_runs,
            window_size=config.window_size,
            initial_cash=config.initial_cash,
            trading_fee=config.trading_fee,
            position_step=config.position_step,
            min_trade_shares=config.min_trade_shares,
            slippage=config.slippage,
            stamp_duty=config.stamp_duty,
            buy_limit_pct=config.buy_limit_pct,
            sell_limit_pct=config.sell_limit_pct,
            learning_rate=config.learning_rate,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            gamma=config.gamma,
            seed=config.seed + fold_index * 1_000,
            device=config.device,
            artifact_namespace=f"walk_forward/{sanitize_symbol(config.symbol)}/fold_{fold_index:02d}",
        )
        training_summary = _train_parallel_on_data(
            fold_config,
            prepare_market_dataframe(fit_train_df),
            prepare_market_dataframe(validation_df),
            prepare_market_dataframe(test_df),
        )
        best_metrics = json.loads(Path(training_summary["best_test_metrics_path"]).read_text(encoding="utf-8"))
        fold_summaries.append(
            {
                "fold_index": fold_index,
                "train_range": train_range,
                "validation_range": validation_range,
                "test_range": test_range,
                "train_rows": len(fit_train_df),
                "validation_rows": len(validation_df),
                "test_rows": len(test_df),
                "best_run_index": training_summary["best_run_index"],
                "best_model_path": training_summary["best_model_path"],
                "best_validation_metrics_path": training_summary["best_validation_metrics_path"],
                "best_test_metrics_path": training_summary["best_test_metrics_path"],
                "best_test_trace_path": training_summary["best_test_trace_path"],
                "metrics": best_metrics,
            }
        )

    result = {
        "symbol": config.symbol,
        "dataset_path": config.dataset_path,
        "config": asdict(config),
        "summary": _summarize_walk_forward_folds(fold_summaries),
        "folds": fold_summaries,
    }
    summary_path = symbol_root / "walk_forward_summary.json"
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["summary_path"] = str(summary_path)
    return result


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_experiment_report(
    symbol: str,
    backtest_path: Path | None = None,
    walk_forward_path: Path | None = None,
) -> dict[str, Any]:
    symbol_key = sanitize_symbol(symbol)
    model_root = model_dir_for_symbol(symbol)
    training_summary = _load_json_if_exists(model_root / "training_summary.json")
    best_validation_metrics = _load_json_if_exists(model_root / "best_validation_metrics.json")
    best_test_metrics = _load_json_if_exists(model_root / "best_test_metrics.json")

    resolved_backtest_path = backtest_path or (ARTIFACTS_DIR / "backtests" / symbol_key / "latest_backtest.json")
    backtest_summary = _load_json_if_exists(resolved_backtest_path)

    resolved_walk_forward_path = walk_forward_path or (ARTIFACTS_DIR / "walk_forward" / symbol_key / "walk_forward_summary.json")
    walk_forward_summary = _load_json_if_exists(resolved_walk_forward_path)

    report = {
        "symbol": symbol,
        "training": {
            "available": training_summary is not None and best_validation_metrics is not None and best_test_metrics is not None,
            "summary_path": str(model_root / "training_summary.json"),
            "validation_metrics_path": str(model_root / "best_validation_metrics.json"),
            "test_metrics_path": str(model_root / "best_test_metrics.json"),
            "best_run_index": training_summary["best_run_index"] if training_summary else None,
            "selection_policy": training_summary["selection_policy"] if training_summary else None,
            "validation_metrics": best_validation_metrics,
            "test_metrics": best_test_metrics,
        },
        "backtest": {
            "available": backtest_summary is not None,
            "path": str(resolved_backtest_path),
            "metrics": backtest_summary["metrics"] if backtest_summary else None,
        },
        "walk_forward": {
            "available": walk_forward_summary is not None,
            "path": str(resolved_walk_forward_path),
            "summary": walk_forward_summary["summary"] if walk_forward_summary else None,
        },
    }
    return report


def format_experiment_report_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Experiment Report: {report['symbol']}", ""]

    training = report["training"]
    lines.append("## Training")
    if training["available"]:
        validation_metrics = training["validation_metrics"]
        test_metrics = training["test_metrics"]
        lines.extend(
            [
                f"- best_run_index: {training['best_run_index']}",
                f"- selection_policy: {training['selection_policy']}",
                f"- validation_excess_return_pct: {validation_metrics['excess_return_pct']:.2f}",
                f"- validation_sharpe_ratio: {validation_metrics['sharpe_ratio']:.4f}",
                f"- test_total_return_pct: {test_metrics['total_return_pct']:.2f}",
                f"- test_annualized_return_pct: {test_metrics['annualized_return_pct']:.2f}",
                f"- test_sharpe_ratio: {test_metrics['sharpe_ratio']:.4f}",
                f"- test_max_drawdown_pct: {test_metrics['max_drawdown_pct']:.2f}",
                f"- test_excess_return_pct: {test_metrics['excess_return_pct']:.2f}",
            ]
        )
    else:
        lines.append("- not available")
    lines.append("")

    backtest = report["backtest"]
    lines.append("## Backtest")
    if backtest["available"]:
        metrics = backtest["metrics"]
        lines.extend(
            [
                f"- total_return_pct: {metrics['total_return_pct']:.2f}",
                f"- annualized_return_pct: {metrics['annualized_return_pct']:.2f}",
                f"- sharpe_ratio: {metrics['sharpe_ratio']:.4f}",
                f"- max_drawdown_pct: {metrics['max_drawdown_pct']:.2f}",
                f"- excess_return_pct: {metrics['excess_return_pct']:.2f}",
            ]
        )
    else:
        lines.append("- not available")
    lines.append("")

    walk_forward = report["walk_forward"]
    lines.append("## Walk-Forward")
    if walk_forward["available"]:
        summary = walk_forward["summary"]
        lines.extend(
            [
                f"- num_folds: {summary['num_folds']}",
                f"- avg_total_return_pct: {summary['avg_total_return_pct']:.2f}",
                f"- avg_annualized_return_pct: {summary['avg_annualized_return_pct']:.2f}",
                f"- avg_sharpe_ratio: {summary['avg_sharpe_ratio']:.4f}",
                f"- avg_max_drawdown_pct: {summary['avg_max_drawdown_pct']:.2f}",
                f"- outperform_ratio: {summary['outperform_ratio']:.2%}",
            ]
        )
    else:
        lines.append("- not available")
    lines.append("")

    return "\n".join(lines)


def predict_next_action(
    symbol: str,
    model_path: Path,
    dataset_path: Path,
    current_cash: float,
    current_shares: float,
    window_size: int,
    initial_cash: float,
    trading_fee: float,
    position_step: float,
    min_trade_shares: int,
    slippage: float,
    stamp_duty: float,
    buy_limit_pct: float,
    sell_limit_pct: float,
) -> dict[str, Any]:
    df = prepare_market_dataframe(load_dataset(dataset_path))
    env = StockTradingEnv(
        df,
        window_size=window_size,
        initial_cash=initial_cash,
        trading_fee=trading_fee,
        position_step=position_step,
        min_trade_shares=min_trade_shares,
        slippage=slippage,
        stamp_duty=stamp_duty,
        buy_limit_pct=buy_limit_pct,
        sell_limit_pct=sell_limit_pct,
        data_prepared=True,
    )
    observation = env.build_latest_observation(cash=current_cash, shares=current_shares)

    model = PPO.load(model_path, device="cpu")
    action, _ = model.predict(observation, deterministic=True)

    obs_tensor, _ = model.policy.obs_to_tensor(observation)
    distribution = model.policy.get_distribution(obs_tensor)
    action_probs = distribution.distribution.probs.detach().cpu().numpy()[0]

    latest_row = df.iloc[-1]
    action_name = TradeAction(int(action)).name.lower()
    sorted_actions = sorted(
        (
            {
                "action": TradeAction(index).name.lower(),
                "probability": float(probability),
            }
            for index, probability in enumerate(action_probs)
        ),
        key=lambda item: item["probability"],
        reverse=True,
    )
    return {
        "symbol": symbol,
        "date": str(pd.Timestamp(latest_row["date"]).date()),
        "next_trading_day_action": action_name,
        "action_probabilities": {
            TradeAction(index).name.lower(): float(probability)
            for index, probability in enumerate(action_probs)
        },
        "confidence": sorted_actions[0]["probability"],
        "action_rank": sorted_actions,
        "execution_assumption": "Decision uses the latest completed bar and is intended for the next trading session.",
        "execution_constraints": {
            "position_step": position_step,
            "min_trade_shares": min_trade_shares,
            "slippage": slippage,
            "stamp_duty": stamp_duty,
            "buy_limit_pct": buy_limit_pct,
            "sell_limit_pct": sell_limit_pct,
        },
        "latest_close": float(latest_row["close"]),
        "current_cash": current_cash,
        "current_shares": current_shares,
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
    }


def screen_symbols(
    symbols: list[str],
    dataset_resolver: Any,
    current_cash: float = 10_000.0,
    current_shares: float = 0.0,
    output_path: Path | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for symbol in symbols:
        summary = load_training_summary(symbol)
        config = summary["config"]
        prediction = predict_next_action(
            symbol=symbol,
            model_path=model_dir_for_symbol(symbol) / "best_model.zip",
            dataset_path=dataset_resolver(symbol),
            current_cash=current_cash,
            current_shares=current_shares,
            window_size=int(config["window_size"]),
            initial_cash=float(config["initial_cash"]),
            trading_fee=float(config["trading_fee"]),
            position_step=float(config.get("position_step", 0.25)),
            min_trade_shares=int(config.get("min_trade_shares", 100)),
            slippage=float(config.get("slippage", 0.0005)),
            stamp_duty=float(config.get("stamp_duty", 0.001)),
            buy_limit_pct=float(config.get("buy_limit_pct", 0.098)),
            sell_limit_pct=float(config.get("sell_limit_pct", -0.098)),
        )
        test_metrics = summary.get("best_test_metrics") or {}
        rows.append(
            {
                "symbol": symbol,
                "date": prediction["date"],
                "next_trading_day_action": prediction["next_trading_day_action"],
                "confidence": float(prediction["confidence"]),
                "buy_probability": float(prediction["action_probabilities"]["buy"]),
                "hold_probability": float(prediction["action_probabilities"]["hold"]),
                "sell_probability": float(prediction["action_probabilities"]["sell"]),
                "test_total_return_pct": float(test_metrics.get("total_return_pct", 0.0)),
                "test_excess_return_pct": float(test_metrics.get("excess_return_pct", 0.0)),
                "test_sharpe_ratio": float(test_metrics.get("sharpe_ratio", 0.0)),
                "latest_close": float(prediction["latest_close"]),
                "dataset_path": prediction["dataset_path"],
                "model_path": prediction["model_path"],
            }
        )

    ranked_rows = sorted(
        rows,
        key=lambda row: (
            1 if row["next_trading_day_action"] == "buy" else 0,
            row["buy_probability"],
            row["test_excess_return_pct"],
            row["test_sharpe_ratio"],
        ),
        reverse=True,
    )
    for rank, row in enumerate(ranked_rows, start=1):
        row["rank"] = rank

    result = {
        "generated_at": str(pd.Timestamp.now("UTC")),
        "selection_policy": "buy actions first, then buy probability, held-out test excess return, and test sharpe ratio",
        "signals": ranked_rows,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(ranked_rows).to_csv(output_path, index=False)
        result["output_path"] = str(output_path)
    return result


def train_symbol_batch(
    configs: list[TrainConfig],
    output_path: Path | None = None,
    continue_on_error: bool = False,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for config in configs:
        try:
            summary = train_parallel(config)
            best_test_metrics = summary.get("best_test_metrics") or {}
            results.append(
                {
                    "symbol": config.symbol,
                    "best_run_index": summary.get("best_run_index"),
                    "best_model_path": summary.get("best_model_path"),
                    "best_test_total_return_pct": float(best_test_metrics.get("total_return_pct", 0.0)),
                    "best_test_excess_return_pct": float(best_test_metrics.get("excess_return_pct", 0.0)),
                    "best_test_sharpe_ratio": float(best_test_metrics.get("sharpe_ratio", 0.0)),
                    "training_summary_path": str(model_dir_for_symbol(config.symbol) / "training_summary.json"),
                }
            )
        except Exception as error:
            error_payload = {"symbol": config.symbol, "error": str(error)}
            errors.append(error_payload)
            if not continue_on_error:
                raise

    ranked_results = sorted(
        results,
        key=lambda item: (
            item["best_test_excess_return_pct"],
            item["best_test_sharpe_ratio"],
            item["best_test_total_return_pct"],
        ),
        reverse=True,
    )
    for rank, item in enumerate(ranked_results, start=1):
        item["rank"] = rank

    summary = {
        "generated_at": str(pd.Timestamp.now("UTC")),
        "num_symbols": len(configs),
        "num_completed": len(ranked_results),
        "num_failed": len(errors),
        "results": ranked_results,
        "errors": errors,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["output_path"] = str(output_path)
    return summary


def build_dashboard(symbols: list[str], output_path: Path, signals_path: Path | None = None) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    signals_rows: list[dict[str, Any]] = []
    if signals_path is not None and signals_path.exists():
        signals_rows = pd.read_csv(signals_path).to_dict(orient="records")
    signal_map = {str(row["symbol"]): row for row in signals_rows}

    cards: list[dict[str, Any]] = []
    for symbol in symbols:
        report = build_experiment_report(symbol)
        training = report["training"]
        backtest = report["backtest"]
        walk_forward = report["walk_forward"]
        signal = signal_map.get(symbol, {})
        cards.append(
            {
                "symbol": symbol,
                "signal": signal,
                "training": training,
                "backtest": backtest,
                "walk_forward": walk_forward,
            }
        )

    generated_at = str(pd.Timestamp.now("UTC"))
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RL Stock Dashboard</title>
  <style>
    :root {{
      --bg: #f3efe6;
      --panel: #fffaf0;
      --ink: #1b1f1e;
      --muted: #5d665f;
      --line: #d9d0bf;
      --buy: #0f766e;
      --hold: #9a6700;
      --sell: #b42318;
      --accent: #0f3d3e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(15,118,110,0.08), transparent 28%),
        radial-gradient(circle at top right, rgba(180,35,24,0.08), transparent 24%),
        linear-gradient(180deg, #f7f2e8 0%, var(--bg) 100%);
    }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 32px 20px 56px; }}
    .hero {{
      border: 1px solid var(--line);
      background: linear-gradient(135deg, rgba(15,61,62,0.96), rgba(38,71,52,0.92));
      color: #f8f3e7;
      border-radius: 24px;
      padding: 28px;
      box-shadow: 0 18px 40px rgba(27,31,30,0.12);
    }}
    .hero h1 {{ margin: 0 0 10px; font-size: 34px; }}
    .hero p {{ margin: 0; color: rgba(248,243,231,0.86); line-height: 1.6; }}
    .meta {{ margin-top: 14px; font-size: 13px; color: rgba(248,243,231,0.72); }}
    .grid {{
      margin-top: 24px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 18px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 22px;
      padding: 20px;
      box-shadow: 0 10px 26px rgba(27,31,30,0.06);
    }}
    .top {{
      display: flex;
      justify-content: space-between;
      align-items: start;
      gap: 12px;
      margin-bottom: 14px;
    }}
    h2 {{ margin: 0; font-size: 22px; }}
    .badge {{
      border-radius: 999px;
      padding: 6px 10px;
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: white;
    }}
    .buy {{ background: var(--buy); }}
    .hold {{ background: var(--hold); }}
    .sell {{ background: var(--sell); }}
    dl {{ margin: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 10px 14px; }}
    dt {{ color: var(--muted); font-size: 12px; }}
    dd {{ margin: 2px 0 0; font-size: 16px; font-weight: 600; }}
    .section {{ margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--line); }}
    .section h3 {{ margin: 0 0 10px; font-size: 13px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.05em; }}
    .empty {{ color: var(--muted); font-size: 14px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>RL Stock Dashboard</h1>
      <p>聚合训练、回测、walk-forward 和最新信号，方便快速判断哪些标的值得继续研究，而不是只看单次训练收益。</p>
      <div class="meta">Generated at {generated_at} | Symbols: {len(symbols)}</div>
    </section>
    <section class="grid">
      {"".join(
          f'''
      <article class="card">
        <div class="top">
          <h2>{card["symbol"]}</h2>
          <span class="badge {card["signal"].get("next_trading_day_action", "hold")}">{card["signal"].get("next_trading_day_action", "n/a")}</span>
        </div>
        <dl>
          <div><dt>Signal Confidence</dt><dd>{float(card["signal"].get("confidence", 0.0)):.2%}</dd></div>
          <div><dt>Latest Close</dt><dd>{float(card["signal"].get("latest_close", 0.0)):.2f}</dd></div>
          <div><dt>Test Return</dt><dd>{float((card["training"].get("test_metrics") or {{}}).get("total_return_pct", 0.0)):.2f}%</dd></div>
          <div><dt>Test Excess</dt><dd>{float((card["training"].get("test_metrics") or {{}}).get("excess_return_pct", 0.0)):.2f}%</dd></div>
        </dl>
        <div class="section">
          <h3>Training</h3>
          {('<dl>'
             f'<div><dt>Validation Sharpe</dt><dd>{float((card["training"].get("validation_metrics") or {{}}).get("sharpe_ratio", 0.0)):.2f}</dd></div>'
             f'<div><dt>Test Sharpe</dt><dd>{float((card["training"].get("test_metrics") or {{}}).get("sharpe_ratio", 0.0)):.2f}</dd></div>'
             f'<div><dt>Max Drawdown</dt><dd>{float((card["training"].get("test_metrics") or {{}}).get("max_drawdown_pct", 0.0)):.2f}%</dd></div>'
             f'<div><dt>Trades</dt><dd>{int((card["training"].get("test_metrics") or {{}}).get("num_trades", 0))}</dd></div>'
             '</dl>') if card["training"].get("available") else '<div class="empty">No training artifacts.</div>'}
        </div>
        <div class="section">
          <h3>Walk-Forward</h3>
          {('<dl>'
             f'<div><dt>Folds</dt><dd>{int((card["walk_forward"].get("summary") or {{}}).get("num_folds", 0))}</dd></div>'
             f'<div><dt>Avg Return</dt><dd>{float((card["walk_forward"].get("summary") or {{}}).get("avg_total_return_pct", 0.0)):.2f}%</dd></div>'
             f'<div><dt>Avg Sharpe</dt><dd>{float((card["walk_forward"].get("summary") or {{}}).get("avg_sharpe_ratio", 0.0)):.2f}</dd></div>'
             f'<div><dt>Outperform Ratio</dt><dd>{float((card["walk_forward"].get("summary") or {{}}).get("outperform_ratio", 0.0)):.2%}</dd></div>'
             '</dl>') if card["walk_forward"].get("available") else '<div class="empty">No walk-forward summary.</div>'}
        </div>
      </article>
      '''
          for card in cards
      )}
    </section>
  </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return {
        "generated_at": generated_at,
        "symbols": symbols,
        "signals_path": str(signals_path) if signals_path is not None else None,
        "output_path": str(output_path),
    }
