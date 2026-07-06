from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import rl_stock_pro.data as data_module
import rl_stock_pro.training as training_module
from rl_stock_pro.data import model_dir_for_symbol
from rl_stock_pro.training import (
    TrainConfig,
    build_dashboard,
    build_experiment_report,
    format_experiment_report_markdown,
    screen_symbols,
    train_symbol_batch,
)


class TrainingReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.symbol = "zz.000002"
        self.tempdir = tempfile.TemporaryDirectory()
        self.artifacts_root = Path(self.tempdir.name) / "artifacts"
        self.models_root = self.artifacts_root / "models"
        self.runs_root = self.artifacts_root / "runs"
        self.patchers = [
            patch.object(data_module, "ARTIFACTS_DIR", self.artifacts_root),
            patch.object(data_module, "MODEL_DIR", self.models_root),
            patch.object(data_module, "RUNS_DIR", self.runs_root),
            patch.object(training_module, "ARTIFACTS_DIR", self.artifacts_root),
            patch.object(training_module, "RUNS_DIR", self.runs_root),
            patch.object(training_module, "SIGNALS_DIR", self.artifacts_root / "signals"),
        ]
        for patcher in self.patchers:
            patcher.start()
        self.model_root = model_dir_for_symbol(self.symbol)
        self.walk_forward_root = self.artifacts_root / "walk_forward" / self.symbol.replace(".", "_")
        self.backtest_root = self.artifacts_root / "backtests" / self.symbol.replace(".", "_")
        self.model_root.mkdir(parents=True, exist_ok=True)
        self.walk_forward_root.mkdir(parents=True, exist_ok=True)
        self.backtest_root.mkdir(parents=True, exist_ok=True)

        training_summary = {
            "best_run_index": 1,
            "selection_policy": "best validation score, test set held out for final evaluation only",
        }
        validation_metrics = {"excess_return_pct": 8.0, "sharpe_ratio": 1.2}
        test_metrics = {
            "total_return_pct": 12.0,
            "annualized_return_pct": 9.5,
            "sharpe_ratio": 1.1,
            "max_drawdown_pct": -4.0,
            "excess_return_pct": 6.5,
        }
        backtest = {"metrics": test_metrics}
        walk_forward = {"summary": {"num_folds": 3, "avg_total_return_pct": 4.0, "avg_annualized_return_pct": 3.0, "avg_sharpe_ratio": 0.9, "avg_max_drawdown_pct": -5.0, "outperform_ratio": 0.67}}

        (self.model_root / "training_summary.json").write_text(json.dumps(training_summary), encoding="utf-8")
        (self.model_root / "best_validation_metrics.json").write_text(json.dumps(validation_metrics), encoding="utf-8")
        (self.model_root / "best_test_metrics.json").write_text(json.dumps(test_metrics), encoding="utf-8")
        (self.backtest_root / "latest_backtest.json").write_text(json.dumps(backtest), encoding="utf-8")
        (self.walk_forward_root / "walk_forward_summary.json").write_text(json.dumps(walk_forward), encoding="utf-8")

    def tearDown(self) -> None:
        for patcher in reversed(self.patchers):
            patcher.stop()
        self.tempdir.cleanup()

    def test_report_reads_validation_and_test_metrics(self) -> None:
        report = build_experiment_report(self.symbol)
        markdown = format_experiment_report_markdown(report)

        self.assertTrue(report["training"]["available"])
        self.assertIn("validation_metrics", report["training"])
        self.assertIn("test_metrics", report["training"])
        self.assertIn("selection_policy", markdown)
        self.assertIn("test_total_return_pct", markdown)


class ScreeningTests(unittest.TestCase):
    @patch("rl_stock_pro.training.predict_next_action")
    @patch("rl_stock_pro.training.load_training_summary")
    def test_screen_symbols_exports_ranked_csv(self, mock_load_summary, mock_predict) -> None:
        mock_load_summary.return_value = {
            "config": {"window_size": 10, "initial_cash": 10_000.0, "trading_fee": 0.001},
            "best_test_metrics": {"total_return_pct": 15.0, "excess_return_pct": 9.0, "sharpe_ratio": 1.3},
        }
        mock_predict.side_effect = [
            {
                "symbol": "sh.600001",
                "date": "2025-01-02",
                "next_trading_day_action": "buy",
                "action_probabilities": {"buy": 0.8, "hold": 0.1, "sell": 0.1},
                "confidence": 0.8,
                "latest_close": 10.0,
                "dataset_path": "raw_a.csv",
                "model_path": "model_a.zip",
            },
            {
                "symbol": "sh.600002",
                "date": "2025-01-02",
                "next_trading_day_action": "hold",
                "action_probabilities": {"buy": 0.3, "hold": 0.5, "sell": 0.2},
                "confidence": 0.5,
                "latest_close": 12.0,
                "dataset_path": "raw_b.csv",
                "model_path": "model_b.zip",
            },
        ]

        with tempfile.TemporaryDirectory() as tempdir:
            output_path = Path(tempdir) / "signals.csv"
            result = screen_symbols(
                symbols=["sh.600001", "sh.600002"],
                dataset_resolver=lambda symbol: Path(f"{symbol}.csv"),
                output_path=output_path,
            )

            self.assertEqual(result["signals"][0]["symbol"], "sh.600001")
            self.assertTrue(output_path.exists())
            exported = pd.read_csv(output_path)
            self.assertEqual(exported.iloc[0]["symbol"], "sh.600001")


class DashboardTests(unittest.TestCase):
    def test_dashboard_writes_html(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            tempdir_path = Path(tempdir)
            artifacts_root = tempdir_path / "artifacts"
            models_root = artifacts_root / "models"
            symbol = "zz.000003"
            model_root = models_root / symbol.replace(".", "_")
            model_root.mkdir(parents=True, exist_ok=True)
            (model_root / "training_summary.json").write_text(
                json.dumps({"best_run_index": 0, "selection_policy": "validation first"}),
                encoding="utf-8",
            )
            (model_root / "best_validation_metrics.json").write_text(
                json.dumps({"sharpe_ratio": 1.0, "excess_return_pct": 3.0}),
                encoding="utf-8",
            )
            (model_root / "best_test_metrics.json").write_text(
                json.dumps({"total_return_pct": 5.0, "excess_return_pct": 2.0, "sharpe_ratio": 0.8, "max_drawdown_pct": -3.0}),
                encoding="utf-8",
            )
            signals_path = tempdir_path / "signals.csv"
            pd.DataFrame(
                [{"symbol": symbol, "next_trading_day_action": "buy", "confidence": 0.8, "latest_close": 11.2}]
            ).to_csv(signals_path, index=False)
            output_path = tempdir_path / "dashboard.html"

            with patch.object(data_module, "ARTIFACTS_DIR", artifacts_root), patch.object(
                data_module, "MODEL_DIR", models_root
            ), patch.object(training_module, "ARTIFACTS_DIR", artifacts_root):
                result = build_dashboard([symbol], output_path=output_path, signals_path=signals_path)

            self.assertTrue(output_path.exists())
            self.assertIn(symbol, output_path.read_text(encoding="utf-8"))
            self.assertEqual(result["output_path"], str(output_path))


class BatchTrainingTests(unittest.TestCase):
    @patch("rl_stock_pro.training.train_parallel")
    def test_train_symbol_batch_ranks_by_test_metrics(self, mock_train_parallel) -> None:
        mock_train_parallel.side_effect = [
            {
                "best_run_index": 0,
                "best_model_path": "model_a.zip",
                "best_test_metrics": {
                    "total_return_pct": 10.0,
                    "excess_return_pct": 4.0,
                    "sharpe_ratio": 1.0,
                },
            },
            {
                "best_run_index": 1,
                "best_model_path": "model_b.zip",
                "best_test_metrics": {
                    "total_return_pct": 14.0,
                    "excess_return_pct": 6.0,
                    "sharpe_ratio": 1.2,
                },
            },
        ]

        configs = [
            TrainConfig(symbol="sh.600001", train_path="a_train.csv", validation_path="a_val.csv", test_path="a_test.csv"),
            TrainConfig(symbol="sh.600002", train_path="b_train.csv", validation_path="b_val.csv", test_path="b_test.csv"),
        ]

        with tempfile.TemporaryDirectory() as tempdir:
            output_path = Path(tempdir) / "batch.json"
            result = train_symbol_batch(configs, output_path=output_path)

            self.assertEqual(result["results"][0]["symbol"], "sh.600002")
            self.assertEqual(result["results"][0]["rank"], 1)
            self.assertTrue(output_path.exists())

    @patch("rl_stock_pro.training.train_parallel")
    def test_train_symbol_batch_can_continue_on_error(self, mock_train_parallel) -> None:
        mock_train_parallel.side_effect = [
            RuntimeError("broken symbol"),
            {
                "best_run_index": 1,
                "best_model_path": "model_b.zip",
                "best_test_metrics": {
                    "total_return_pct": 14.0,
                    "excess_return_pct": 6.0,
                    "sharpe_ratio": 1.2,
                },
            },
        ]
        configs = [
            TrainConfig(symbol="sh.600001", train_path="a_train.csv", validation_path="a_val.csv", test_path="a_test.csv"),
            TrainConfig(symbol="sh.600002", train_path="b_train.csv", validation_path="b_val.csv", test_path="b_test.csv"),
        ]

        result = train_symbol_batch(configs, continue_on_error=True)
        self.assertEqual(result["num_failed"], 1)
        self.assertEqual(result["results"][0]["symbol"], "sh.600002")


if __name__ == "__main__":
    unittest.main()
