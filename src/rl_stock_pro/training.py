from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_stock_pro.data import RUNS_DIR, load_dataset, model_dir_for_symbol
from rl_stock_pro.env import StockTradingEnv, TradeAction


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


def _make_env(df: pd.DataFrame, window_size: int, initial_cash: float, trading_fee: float):
    def factory():
        return Monitor(StockTradingEnv(df, window_size=window_size, initial_cash=initial_cash, trading_fee=trading_fee))

    return factory


def evaluate_model(
    model: PPO,
    df: pd.DataFrame,
    window_size: int,
    initial_cash: float,
    trading_fee: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env = StockTradingEnv(df, window_size=window_size, initial_cash=initial_cash, trading_fee=trading_fee)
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

    final_equity = trace[-1]["equity"] if trace else initial_cash
    total_return_pct = ((final_equity - initial_cash) / initial_cash) * 100.0
    metrics = {
        "total_reward": total_reward,
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "steps": len(trace),
    }
    return metrics, trace


def _train_single_run(config: TrainConfig, run_index: int) -> RunResult:
    torch.set_num_threads(1)
    seed = config.seed + run_index

    train_df = load_dataset(Path(config.train_path))
    test_df = load_dataset(Path(config.test_path))

    run_dir = RUNS_DIR / config.symbol.replace(".", "_") / f"run_{run_index:02d}"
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


def train_parallel(config: TrainConfig) -> dict[str, Any]:
    model_root = model_dir_for_symbol(config.symbol)
    model_root.mkdir(parents=True, exist_ok=True)

    results: list[RunResult] = []
    with ThreadPoolExecutor(max_workers=config.parallel_runs) as executor:
        futures = {
            executor.submit(_train_single_run, config, run_index): run_index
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


def load_training_summary(symbol: str) -> dict[str, Any]:
    summary_path = model_dir_for_symbol(symbol) / "training_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Training summary not found: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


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
    df = load_dataset(dataset_path)
    env = StockTradingEnv(df, window_size=window_size, initial_cash=initial_cash, trading_fee=trading_fee)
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
