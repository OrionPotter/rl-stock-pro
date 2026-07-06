from __future__ import annotations

import argparse
import functools
import http.server
import json
import socketserver
from pathlib import Path

from rl_stock_pro.data import (
    RAW_DIR,
    TRAIN_DIR,
    DateRange,
    ensure_directories,
    fetch_and_save_symbols,
    list_symbols_from_raw_dir,
    load_dataset,
    model_dir_for_symbol,
    query_all_symbols,
    raw_path_for_symbol,
    split_symbol_dataset,
    test_path_for_symbol,
    train_path_for_symbol,
    validation_path_for_symbol,
)
from rl_stock_pro.training import (
    BATCHES_DIR,
    SIGNALS_DIR,
    TrainConfig,
    WalkForwardConfig,
    backtest_model,
    build_dashboard,
    build_experiment_report,
    format_experiment_report_markdown,
    load_training_summary,
    predict_next_action,
    screen_symbols,
    train_symbol_batch,
    train_parallel,
    walk_forward_train,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="rl-stock", description="RL stock toolkit with uv-managed project structure.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_parser = subparsers.add_parser("fetch", help="Fetch raw stock data and optionally split train/validation/test datasets.")
    fetch_parser.add_argument("--symbol", action="append", dest="symbols", help="Stock symbol, for example sh.600036.")
    fetch_parser.add_argument("--all-stocks", action="store_true", help="Fetch all A-share symbols available on a date.")
    fetch_parser.add_argument("--stock-date", default=None, help="Date used for resolving all-stock list.")
    fetch_parser.add_argument("--start-date", required=True, help="Raw fetch start date, format YYYY-MM-DD.")
    fetch_parser.add_argument("--end-date", required=True, help="Raw fetch end date, format YYYY-MM-DD.")
    fetch_parser.add_argument("--train-start-date", help="Training split start date.")
    fetch_parser.add_argument("--train-end-date", help="Training split end date.")
    fetch_parser.add_argument("--validation-start-date", help="Validation split start date.")
    fetch_parser.add_argument("--validation-end-date", help="Validation split end date.")
    fetch_parser.add_argument("--test-start-date", help="Test split start date.")
    fetch_parser.add_argument("--test-end-date", help="Test split end date.")
    fetch_parser.add_argument("--adjustflag", default="2", help="Baostock adjustflag, default 2 for forward adjusted.")

    split_parser = subparsers.add_parser("split", help="Split raw datasets into train/validation/test ranges.")
    split_parser.add_argument("--symbol", action="append", dest="symbols", help="Stock symbol. Defaults to all raw files.")
    split_parser.add_argument("--train-start-date", required=True, help="Training split start date.")
    split_parser.add_argument("--train-end-date", required=True, help="Training split end date.")
    split_parser.add_argument("--validation-start-date", required=True, help="Validation split start date.")
    split_parser.add_argument("--validation-end-date", required=True, help="Validation split end date.")
    split_parser.add_argument("--test-start-date", required=True, help="Test split start date.")
    split_parser.add_argument("--test-end-date", required=True, help="Test split end date.")

    train_parser = subparsers.add_parser("train", help="Train one stock with validation-based model selection and a held-out test set.")
    train_parser.add_argument("--symbol", required=True, help="Stock symbol, for example sh.600036.")
    train_parser.add_argument("--train-path", type=Path, help="Custom training CSV path.")
    train_parser.add_argument("--validation-path", type=Path, help="Custom validation CSV path.")
    train_parser.add_argument("--test-path", type=Path, help="Custom test CSV path.")
    train_parser.add_argument("--timesteps", type=int, default=30_000, help="Total PPO timesteps per run.")
    train_parser.add_argument("--parallel-runs", type=int, default=5, help="Parallel training workers.")
    train_parser.add_argument("--window-size", type=int, default=10, help="Observation window size.")
    train_parser.add_argument("--initial-cash", type=float, default=10_000.0, help="Initial cash balance.")
    train_parser.add_argument("--trading-fee", type=float, default=0.001, help="Trading fee ratio.")
    train_parser.add_argument("--position-step", type=float, default=0.25, help="Fraction of cash or shares adjusted per trade.")
    train_parser.add_argument("--min-trade-shares", type=int, default=100, help="Minimum trade lot size.")
    train_parser.add_argument("--slippage", type=float, default=0.0005, help="One-way slippage ratio.")
    train_parser.add_argument("--stamp-duty", type=float, default=0.001, help="Sell-side stamp duty ratio.")
    train_parser.add_argument("--buy-limit-pct", type=float, default=0.098, help="Approximate limit-up threshold that blocks buys.")
    train_parser.add_argument("--sell-limit-pct", type=float, default=-0.098, help="Approximate limit-down threshold that blocks sells.")
    train_parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate.")
    train_parser.add_argument("--n-steps", type=int, default=512, help="PPO n_steps.")
    train_parser.add_argument("--batch-size", type=int, default=256, help="PPO batch size.")
    train_parser.add_argument("--gamma", type=float, default=0.99, help="Reward discount factor.")
    train_parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    train_parser.add_argument("--device", default="cpu", help="Torch device, for example cpu or cuda.")

    train_batch_parser = subparsers.add_parser("train-batch", help="Train multiple symbols and export a ranked batch summary.")
    train_batch_parser.add_argument("--symbol", action="append", dest="symbols", help="Stock symbol. Defaults to all split datasets.")
    train_batch_parser.add_argument("--timesteps", type=int, default=30_000, help="Total PPO timesteps per run.")
    train_batch_parser.add_argument("--parallel-runs", type=int, default=5, help="Parallel training workers per symbol.")
    train_batch_parser.add_argument("--window-size", type=int, default=10, help="Observation window size.")
    train_batch_parser.add_argument("--initial-cash", type=float, default=10_000.0, help="Initial cash balance.")
    train_batch_parser.add_argument("--trading-fee", type=float, default=0.001, help="Trading fee ratio.")
    train_batch_parser.add_argument("--position-step", type=float, default=0.25, help="Fraction of cash or shares adjusted per trade.")
    train_batch_parser.add_argument("--min-trade-shares", type=int, default=100, help="Minimum trade lot size.")
    train_batch_parser.add_argument("--slippage", type=float, default=0.0005, help="One-way slippage ratio.")
    train_batch_parser.add_argument("--stamp-duty", type=float, default=0.001, help="Sell-side stamp duty ratio.")
    train_batch_parser.add_argument("--buy-limit-pct", type=float, default=0.098, help="Approximate limit-up threshold that blocks buys.")
    train_batch_parser.add_argument("--sell-limit-pct", type=float, default=-0.098, help="Approximate limit-down threshold that blocks sells.")
    train_batch_parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate.")
    train_batch_parser.add_argument("--n-steps", type=int, default=512, help="PPO n_steps.")
    train_batch_parser.add_argument("--batch-size", type=int, default=256, help="PPO batch size.")
    train_batch_parser.add_argument("--gamma", type=float, default=0.99, help="Reward discount factor.")
    train_batch_parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    train_batch_parser.add_argument("--device", default="cpu", help="Torch device, for example cpu or cuda.")
    train_batch_parser.add_argument("--continue-on-error", action="store_true", help="Keep training remaining symbols even if one fails.")
    train_batch_parser.add_argument("--output-path", type=Path, help="Optional JSON summary path. Defaults to artifacts/batches/latest_train_batch.json.")

    predict_parser = subparsers.add_parser("predict", help="Predict the next trading day action.")
    predict_parser.add_argument("--symbol", required=True, help="Stock symbol, for example sh.600036.")
    predict_parser.add_argument("--model-path", type=Path, help="Model path. Defaults to artifacts/models/<symbol>/best_model.zip.")
    predict_parser.add_argument("--dataset-path", type=Path, help="Dataset path. Defaults to test split, then raw data.")
    predict_parser.add_argument("--current-cash", type=float, default=10_000.0, help="Current cash balance.")
    predict_parser.add_argument("--current-shares", type=float, default=0.0, help="Current share holdings.")

    backtest_parser = subparsers.add_parser("backtest", help="Backtest a trained model and compare it with buy-and-hold.")
    backtest_parser.add_argument("--symbol", required=True, help="Stock symbol, for example sh.600036.")
    backtest_parser.add_argument("--model-path", type=Path, help="Model path. Defaults to artifacts/models/<symbol>/best_model.zip.")
    backtest_parser.add_argument("--dataset-path", type=Path, help="Dataset path. Defaults to test split, then raw data.")
    backtest_parser.add_argument("--trace-output-path", type=Path, help="Optional path to save backtest trace CSV.")

    walk_forward_parser = subparsers.add_parser("walk-forward", help="Run rolling walk-forward training and evaluation.")
    walk_forward_parser.add_argument("--symbol", required=True, help="Stock symbol, for example sh.600036.")
    walk_forward_parser.add_argument("--dataset-path", type=Path, help="Dataset path. Defaults to raw data for the symbol.")
    walk_forward_parser.add_argument("--train-size", type=int, required=True, help="Training window size in trading days.")
    walk_forward_parser.add_argument("--test-size", type=int, required=True, help="Test window size in trading days.")
    walk_forward_parser.add_argument("--step-size", type=int, help="Rolling step size in trading days. Defaults to test size.")
    walk_forward_parser.add_argument("--timesteps", type=int, default=30_000, help="Total PPO timesteps per run.")
    walk_forward_parser.add_argument("--parallel-runs", type=int, default=5, help="Parallel training workers.")
    walk_forward_parser.add_argument("--window-size", type=int, default=10, help="Observation window size.")
    walk_forward_parser.add_argument("--initial-cash", type=float, default=10_000.0, help="Initial cash balance.")
    walk_forward_parser.add_argument("--trading-fee", type=float, default=0.001, help="Trading fee ratio.")
    walk_forward_parser.add_argument("--position-step", type=float, default=0.25, help="Fraction of cash or shares adjusted per trade.")
    walk_forward_parser.add_argument("--min-trade-shares", type=int, default=100, help="Minimum trade lot size.")
    walk_forward_parser.add_argument("--slippage", type=float, default=0.0005, help="One-way slippage ratio.")
    walk_forward_parser.add_argument("--stamp-duty", type=float, default=0.001, help="Sell-side stamp duty ratio.")
    walk_forward_parser.add_argument("--buy-limit-pct", type=float, default=0.098, help="Approximate limit-up threshold that blocks buys.")
    walk_forward_parser.add_argument("--sell-limit-pct", type=float, default=-0.098, help="Approximate limit-down threshold that blocks sells.")
    walk_forward_parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate.")
    walk_forward_parser.add_argument("--n-steps", type=int, default=512, help="PPO n_steps.")
    walk_forward_parser.add_argument("--batch-size", type=int, default=256, help="PPO batch size.")
    walk_forward_parser.add_argument("--gamma", type=float, default=0.99, help="Reward discount factor.")
    walk_forward_parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    walk_forward_parser.add_argument("--device", default="cpu", help="Torch device, for example cpu or cuda.")

    report_parser = subparsers.add_parser("report", help="Build a unified experiment report from saved artifacts.")
    report_parser.add_argument("--symbol", required=True, help="Stock symbol, for example sh.600036.")
    report_parser.add_argument("--backtest-path", type=Path, help="Optional backtest summary JSON path.")
    report_parser.add_argument("--walk-forward-path", type=Path, help="Optional walk-forward summary JSON path.")
    report_parser.add_argument("--format", choices=["json", "markdown"], default="json", help="Report output format.")

    screen_parser = subparsers.add_parser("screen", help="Batch-score trained symbols and export a ranked signal table.")
    screen_parser.add_argument("--symbol", action="append", dest="symbols", help="Stock symbol. Defaults to all trained symbols.")
    screen_parser.add_argument("--use-test-data", action="store_true", help="Use test split instead of raw data for screening.")
    screen_parser.add_argument("--current-cash", type=float, default=10_000.0, help="Current cash balance.")
    screen_parser.add_argument("--current-shares", type=float, default=0.0, help="Current share holdings.")
    screen_parser.add_argument(
        "--output-path",
        type=Path,
        help="Optional CSV export path. Defaults to artifacts/signals/latest_signals.csv.",
    )

    dashboard_parser = subparsers.add_parser("dashboard", help="Build a static HTML dashboard from reports and latest signals.")
    dashboard_parser.add_argument("--symbol", action="append", dest="symbols", help="Stock symbol. Defaults to all trained symbols.")
    dashboard_parser.add_argument("--signals-path", type=Path, help="Optional signals CSV path. Defaults to artifacts/signals/latest_signals.csv.")
    dashboard_parser.add_argument("--output-path", type=Path, help="Optional HTML output path. Defaults to artifacts/dashboard/index.html.")

    serve_parser = subparsers.add_parser("serve-dashboard", help="Serve the dashboard directory over HTTP for local viewing.")
    serve_parser.add_argument("--directory", type=Path, help="Directory to serve. Defaults to artifacts/dashboard.")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host. Defaults to 127.0.0.1.")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port. Defaults to 8000.")

    return parser.parse_args()


def resolve_symbols(args: argparse.Namespace) -> list[str]:
    if getattr(args, "all_stocks", False):
        stock_date = args.stock_date or args.end_date
        return query_all_symbols(stock_date)
    symbols = args.symbols or []
    if not symbols:
        raise ValueError("At least one --symbol is required unless --all-stocks is used.")
    return symbols


def list_trained_symbols() -> list[str]:
    symbols: list[str] = []
    models_root = model_dir_for_symbol("placeholder").parent
    for directory in models_root.iterdir():
        if directory.is_dir() and (directory / "training_summary.json").exists():
            symbols.append(directory.name.replace("_", "."))
    return sorted(symbols)


def list_split_symbols() -> list[str]:
    return sorted(file_path.stem.replace("_", ".") for file_path in TRAIN_DIR.glob("*.csv"))


def run_fetch(args: argparse.Namespace) -> None:
    symbols = resolve_symbols(args)
    fetch_range = DateRange(start=args.start_date, end=args.end_date)
    output_paths = fetch_and_save_symbols(symbols, fetch_range=fetch_range, adjustflag=args.adjustflag)

    print(json.dumps({"fetched": [str(path) for path in output_paths]}, ensure_ascii=False, indent=2))

    if all(
        [
            args.train_start_date,
            args.train_end_date,
            args.validation_start_date,
            args.validation_end_date,
            args.test_start_date,
            args.test_end_date,
        ]
    ):
        train_range = DateRange(start=args.train_start_date, end=args.train_end_date)
        validation_range = DateRange(start=args.validation_start_date, end=args.validation_end_date)
        test_range = DateRange(start=args.test_start_date, end=args.test_end_date)
        split_summary = {}
        for symbol in symbols:
            split_paths = split_symbol_dataset(symbol, train_range, validation_range, test_range)
            split_summary[symbol] = {
                "train": str(split_paths.train),
                "validation": str(split_paths.validation),
                "test": str(split_paths.test),
            }
        print(json.dumps({"splits": split_summary}, ensure_ascii=False, indent=2))


def run_split(args: argparse.Namespace) -> None:
    symbols = args.symbols or list_symbols_from_raw_dir()
    if not symbols:
        raise ValueError(f"No raw datasets found in {RAW_DIR}")

    train_range = DateRange(start=args.train_start_date, end=args.train_end_date)
    validation_range = DateRange(start=args.validation_start_date, end=args.validation_end_date)
    test_range = DateRange(start=args.test_start_date, end=args.test_end_date)
    summary = {}
    for symbol in symbols:
        paths = split_symbol_dataset(symbol, train_range, validation_range, test_range)
        summary[symbol] = {
            "train": str(paths.train),
            "validation": str(paths.validation),
            "test": str(paths.test),
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def run_train(args: argparse.Namespace) -> None:
    train_path = args.train_path or train_path_for_symbol(args.symbol)
    validation_path = args.validation_path or validation_path_for_symbol(args.symbol)
    test_path = args.test_path or test_path_for_symbol(args.symbol)

    load_dataset(Path(train_path))
    load_dataset(Path(validation_path))
    load_dataset(Path(test_path))

    config = TrainConfig(
        symbol=args.symbol,
        train_path=str(train_path),
        validation_path=str(validation_path),
        test_path=str(test_path),
        total_timesteps=args.timesteps,
        parallel_runs=args.parallel_runs,
        window_size=args.window_size,
        initial_cash=args.initial_cash,
        trading_fee=args.trading_fee,
        position_step=args.position_step,
        min_trade_shares=args.min_trade_shares,
        slippage=args.slippage,
        stamp_duty=args.stamp_duty,
        buy_limit_pct=args.buy_limit_pct,
        sell_limit_pct=args.sell_limit_pct,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        seed=args.seed,
        device=args.device,
    )
    summary = train_parallel(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def run_train_batch(args: argparse.Namespace) -> None:
    symbols = args.symbols or list_split_symbols()
    if not symbols:
        raise ValueError(f"No split training datasets found in {TRAIN_DIR}")

    configs: list[TrainConfig] = []
    for index, symbol in enumerate(symbols):
        train_path = train_path_for_symbol(symbol)
        validation_path = validation_path_for_symbol(symbol)
        test_path = test_path_for_symbol(symbol)
        load_dataset(Path(train_path))
        load_dataset(Path(validation_path))
        load_dataset(Path(test_path))
        configs.append(
            TrainConfig(
                symbol=symbol,
                train_path=str(train_path),
                validation_path=str(validation_path),
                test_path=str(test_path),
                total_timesteps=args.timesteps,
                parallel_runs=args.parallel_runs,
                window_size=args.window_size,
                initial_cash=args.initial_cash,
                trading_fee=args.trading_fee,
                position_step=args.position_step,
                min_trade_shares=args.min_trade_shares,
                slippage=args.slippage,
                stamp_duty=args.stamp_duty,
                buy_limit_pct=args.buy_limit_pct,
                sell_limit_pct=args.sell_limit_pct,
                learning_rate=args.learning_rate,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                gamma=args.gamma,
                seed=args.seed + index * 100,
                device=args.device,
            )
        )

    output_path = args.output_path or BATCHES_DIR / "latest_train_batch.json"
    summary = train_symbol_batch(configs, output_path=output_path, continue_on_error=args.continue_on_error)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def run_predict(args: argparse.Namespace) -> None:
    summary = load_training_summary(args.symbol)
    if args.model_path:
        model_path = args.model_path
    else:
        model_path = model_dir_for_symbol(args.symbol) / "best_model.zip"

    if args.dataset_path:
        dataset_path = args.dataset_path
    else:
        dataset_path = raw_path_for_symbol(args.symbol)

    config = summary["config"]
    prediction = predict_next_action(
        symbol=args.symbol,
        model_path=model_path,
        dataset_path=dataset_path,
        current_cash=args.current_cash,
        current_shares=args.current_shares,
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
    print(json.dumps(prediction, ensure_ascii=False, indent=2))


def run_backtest(args: argparse.Namespace) -> None:
    summary = load_training_summary(args.symbol)
    config = summary["config"]
    model_path = args.model_path or model_dir_for_symbol(args.symbol) / "best_model.zip"

    if args.dataset_path:
        dataset_path = args.dataset_path
    else:
        preferred_test_path = test_path_for_symbol(args.symbol)
        dataset_path = preferred_test_path if preferred_test_path.exists() else raw_path_for_symbol(args.symbol)

    result = backtest_model(
        symbol=args.symbol,
        model_path=model_path,
        dataset_path=dataset_path,
        window_size=int(config["window_size"]),
        initial_cash=float(config["initial_cash"]),
        trading_fee=float(config["trading_fee"]),
        position_step=float(config.get("position_step", 0.25)),
        min_trade_shares=int(config.get("min_trade_shares", 100)),
        slippage=float(config.get("slippage", 0.0005)),
        stamp_duty=float(config.get("stamp_duty", 0.001)),
        buy_limit_pct=float(config.get("buy_limit_pct", 0.098)),
        sell_limit_pct=float(config.get("sell_limit_pct", -0.098)),
        trace_output_path=args.trace_output_path,
    )
    backtest_dir = model_dir_for_symbol(args.symbol).parents[1] / "backtests" / args.symbol.replace(".", "_")
    backtest_dir.mkdir(parents=True, exist_ok=True)
    latest_backtest_path = backtest_dir / "latest_backtest.json"
    latest_backtest_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def run_walk_forward(args: argparse.Namespace) -> None:
    dataset_path = args.dataset_path or raw_path_for_symbol(args.symbol)
    load_dataset(Path(dataset_path))

    config = WalkForwardConfig(
        symbol=args.symbol,
        dataset_path=str(dataset_path),
        train_size=args.train_size,
        test_size=args.test_size,
        step_size=args.step_size or args.test_size,
        total_timesteps=args.timesteps,
        parallel_runs=args.parallel_runs,
        window_size=args.window_size,
        initial_cash=args.initial_cash,
        trading_fee=args.trading_fee,
        position_step=args.position_step,
        min_trade_shares=args.min_trade_shares,
        slippage=args.slippage,
        stamp_duty=args.stamp_duty,
        buy_limit_pct=args.buy_limit_pct,
        sell_limit_pct=args.sell_limit_pct,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        seed=args.seed,
        device=args.device,
    )
    result = walk_forward_train(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def run_report(args: argparse.Namespace) -> None:
    report = build_experiment_report(
        symbol=args.symbol,
        backtest_path=args.backtest_path,
        walk_forward_path=args.walk_forward_path,
    )
    if args.format == "markdown":
        print(format_experiment_report_markdown(report))
        return
    print(json.dumps(report, ensure_ascii=False, indent=2))


def run_screen(args: argparse.Namespace) -> None:
    symbols = args.symbols or list_trained_symbols()
    if not symbols:
        raise ValueError("No trained symbols available. Train at least one model first.")

    def dataset_resolver(symbol: str) -> Path:
        if args.use_test_data:
            return test_path_for_symbol(symbol)
        return raw_path_for_symbol(symbol)

    output_path = args.output_path or SIGNALS_DIR / "latest_signals.csv"
    result = screen_symbols(
        symbols=symbols,
        dataset_resolver=dataset_resolver,
        current_cash=args.current_cash,
        current_shares=args.current_shares,
        output_path=output_path,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def run_dashboard(args: argparse.Namespace) -> None:
    symbols = args.symbols or list_trained_symbols()
    if not symbols:
        raise ValueError("No trained symbols available. Train at least one model first.")
    signals_path = args.signals_path or SIGNALS_DIR / "latest_signals.csv"
    output_path = args.output_path or SIGNALS_DIR.parent / "dashboard" / "index.html"
    result = build_dashboard(symbols=symbols, signals_path=signals_path, output_path=output_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def run_serve_dashboard(args: argparse.Namespace) -> None:
    directory = args.directory or SIGNALS_DIR.parent / "dashboard"
    if not directory.exists():
        raise ValueError(f"Dashboard directory not found: {directory}")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    with socketserver.ThreadingTCPServer((args.host, args.port), handler) as httpd:
        print(
            json.dumps(
                {
                    "directory": str(directory),
                    "url": f"http://{args.host}:{args.port}/",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    ensure_directories()
    args = parse_args()

    command_map = {
        "fetch": run_fetch,
        "split": run_split,
        "train": run_train,
        "train-batch": run_train_batch,
        "predict": run_predict,
        "backtest": run_backtest,
        "walk-forward": run_walk_forward,
        "report": run_report,
        "screen": run_screen,
        "dashboard": run_dashboard,
        "serve-dashboard": run_serve_dashboard,
    }

    try:
        command_map[args.command](args)
    except KeyboardInterrupt:
        raise SystemExit("Interrupted.")
    except Exception as error:
        raise SystemExit(f"Error: {error}")
