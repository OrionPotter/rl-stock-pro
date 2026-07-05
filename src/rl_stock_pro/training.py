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


@dataclass(slots=True)
class TrainConfig:
    symbol: str
    train_path: str
    test_path: str
    total_timesteps: int = 30_000
    parallel_runs: int = 5
    window_size: int = 10
    initial_cash: float = 10_000.0
    trading_fee: float = 0.001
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
    metrics_path: str
    trace_path: str
    total_reward: float
    final_equity: float
    total_return_pct: float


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
            test_path=config.dataset_path,
            total_timesteps=config.total_timesteps,
            parallel_runs=config.parallel_runs,
            window_size=config.window_size,
            initial_cash=config.initial_cash,
            trading_fee=config.trading_fee,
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


def _make_env(df: pd.DataFrame, window_size: int, initial_cash: float, trading_fee: float):
    def factory():
        return Monitor(
            StockTradingEnv(
                df,
                window_size=window_size,
                initial_cash=initial_cash,
                trading_fee=trading_fee,
                data_prepared=True,
            )
        )

    return factory


def _build_trace_dataframe(trace: list[dict[str, Any]]) -> pd.DataFrame:
    if not trace:
        return pd.DataFrame(columns=["date", "action", "price", "cash", "shares", "equity", "reward"])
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
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env = StockTradingEnv(
        df,
        window_size=window_size,
        initial_cash=initial_cash,
        trading_fee=trading_fee,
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


def _train_single_run(config: TrainConfig, run_index: int, train_df: pd.DataFrame, test_df: pd.DataFrame) -> RunResult:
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

    metrics, trace = evaluate_model(
        model,
        test_df,
        window_size=config.window_size,
        initial_cash=config.initial_cash,
        trading_fee=config.trading_fee,
    )

    model_path = run_dir / "model"
    trace_path = run_dir / "trace.csv"
    metrics_path = run_dir / "metrics.json"
    model.save(model_path)
    pd.DataFrame(trace).to_csv(trace_path, index=False)
    metrics_payload = {
        "symbol": config.symbol,
        "run_index": run_index,
        "seed": seed,
        "train_path": config.train_path,
        "test_path": config.test_path,
        **metrics,
    }
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return RunResult(
        run_index=run_index,
        seed=seed,
        model_path=str(model_path.with_suffix(".zip")),
        metrics_path=str(metrics_path),
        trace_path=str(trace_path),
        total_reward=float(metrics["total_reward"]),
        final_equity=float(metrics["final_equity"]),
        total_return_pct=float(metrics["total_return_pct"]),
    )


def _train_parallel_on_data(config: TrainConfig, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    _validate_train_config(config)

    model_root = _build_model_root(config.symbol, config.artifact_namespace)
    model_root.mkdir(parents=True, exist_ok=True)
    max_workers = min(config.parallel_runs, os.cpu_count() or 1)

    results: list[RunResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_train_single_run, config, run_index, train_df, test_df): run_index
            for run_index in range(config.parallel_runs)
        }
        for future in as_completed(futures):
            results.append(future.result())

    if not results:
        raise RuntimeError("No training runs completed.")

    best_run = max(results, key=lambda item: item.final_equity)
    best_model_path = model_root / "best_model.zip"
    best_metrics_path = model_root / "best_metrics.json"
    best_trace_path = model_root / "best_trace.csv"
    summary_path = model_root / "training_summary.json"

    shutil.copy2(best_run.model_path, best_model_path)
    shutil.copy2(best_run.metrics_path, best_metrics_path)
    shutil.copy2(best_run.trace_path, best_trace_path)

    summary = {
        "symbol": config.symbol,
        "best_run_index": best_run.run_index,
        "best_model_path": str(best_model_path),
        "best_metrics_path": str(best_metrics_path),
        "best_trace_path": str(best_trace_path),
        "config": asdict(config),
        "runs": [asdict(result) for result in sorted(results, key=lambda item: item.run_index)],
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def train_parallel(config: TrainConfig) -> dict[str, Any]:
    train_df = prepare_market_dataframe(load_dataset(Path(config.train_path)))
    test_df = prepare_market_dataframe(load_dataset(Path(config.test_path)))
    return _train_parallel_on_data(config, train_df, test_df)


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
        train_range = {
            "start": str(pd.Timestamp(train_df.iloc[0]["date"]).date()),
            "end": str(pd.Timestamp(train_df.iloc[-1]["date"]).date()),
        }
        test_range = {
            "start": str(pd.Timestamp(test_df.iloc[0]["date"]).date()),
            "end": str(pd.Timestamp(test_df.iloc[-1]["date"]).date()),
        }
        fold_config = TrainConfig(
            symbol=config.symbol,
            train_path=f"{config.dataset_path}#fold_train_{fold_index:02d}",
            test_path=f"{config.dataset_path}#fold_test_{fold_index:02d}",
            total_timesteps=config.total_timesteps,
            parallel_runs=config.parallel_runs,
            window_size=config.window_size,
            initial_cash=config.initial_cash,
            trading_fee=config.trading_fee,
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
            prepare_market_dataframe(train_df),
            prepare_market_dataframe(test_df),
        )
        best_metrics = json.loads(Path(training_summary["best_metrics_path"]).read_text(encoding="utf-8"))
        fold_summaries.append(
            {
                "fold_index": fold_index,
                "train_range": train_range,
                "test_range": test_range,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "best_run_index": training_summary["best_run_index"],
                "best_model_path": training_summary["best_model_path"],
                "best_metrics_path": training_summary["best_metrics_path"],
                "best_trace_path": training_summary["best_trace_path"],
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
    best_metrics = _load_json_if_exists(model_root / "best_metrics.json")

    resolved_backtest_path = backtest_path or (ARTIFACTS_DIR / "backtests" / symbol_key / "latest_backtest.json")
    backtest_summary = _load_json_if_exists(resolved_backtest_path)

    resolved_walk_forward_path = walk_forward_path or (ARTIFACTS_DIR / "walk_forward" / symbol_key / "walk_forward_summary.json")
    walk_forward_summary = _load_json_if_exists(resolved_walk_forward_path)

    report = {
        "symbol": symbol,
        "training": {
            "available": training_summary is not None and best_metrics is not None,
            "summary_path": str(model_root / "training_summary.json"),
            "metrics_path": str(model_root / "best_metrics.json"),
            "best_run_index": training_summary["best_run_index"] if training_summary else None,
            "metrics": best_metrics,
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
        metrics = training["metrics"]
        lines.extend(
            [
                f"- best_run_index: {training['best_run_index']}",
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
) -> dict[str, Any]:
    df = prepare_market_dataframe(load_dataset(dataset_path))
    env = StockTradingEnv(
        df,
        window_size=window_size,
        initial_cash=initial_cash,
        trading_fee=trading_fee,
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
    return {
        "symbol": symbol,
        "date": str(pd.Timestamp(latest_row["date"]).date()),
        "next_trading_day_action": action_name,
        "action_probabilities": {
            TradeAction(index).name.lower(): float(probability)
            for index, probability in enumerate(action_probs)
        },
        "latest_close": float(latest_row["close"]),
        "current_cash": current_cash,
        "current_shares": current_shares,
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
    }
