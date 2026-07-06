from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import rl_stock_pro.data as data_module
from rl_stock_pro.data import (
    DateRange,
    split_symbol_dataset,
    test_path_for_symbol,
    train_path_for_symbol,
    validation_path_for_symbol,
)


class SplitDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.symbol = "zz.000001"
        self.tempdir = tempfile.TemporaryDirectory()
        self.data_root = Path(self.tempdir.name)
        self.patcher = patch.multiple(
            data_module,
            RAW_DIR=self.data_root / "raw",
            TRAIN_DIR=self.data_root / "splits" / "train",
            VALIDATION_DIR=self.data_root / "splits" / "validation",
            TEST_DIR=self.data_root / "splits" / "test",
        )
        self.patcher.start()
        self.raw_path = Path(self.tempdir.name) / "synthetic.csv"
        dates = pd.date_range("2024-01-01", periods=9, freq="D")
        frame = pd.DataFrame(
            {
                "date": dates,
                "code": [self.symbol] * len(dates),
                "open": range(10, 19),
                "high": range(11, 20),
                "low": range(9, 18),
                "close": range(10, 19),
                "volume": [1000] * len(dates),
                "amount": [10_000] * len(dates),
                "adjustflag": [2] * len(dates),
                "turn": [1.0] * len(dates),
                "tradestatus": [1] * len(dates),
                "pctChg": [0.5] * len(dates),
                "peTTM": [10.0] * len(dates),
                "pbMRQ": [1.0] * len(dates),
                "psTTM": [1.0] * len(dates),
                "pcfNcfTTM": [1.0] * len(dates),
                "isST": [0] * len(dates),
            }
        )
        frame.to_csv(self.raw_path, index=False)

    def tearDown(self) -> None:
        self.patcher.stop()
        self.tempdir.cleanup()

    def test_split_creates_train_validation_and_test_files(self) -> None:
        paths = split_symbol_dataset(
            self.symbol,
            train_range=DateRange("2024-01-01", "2024-01-03"),
            validation_range=DateRange("2024-01-04", "2024-01-06"),
            test_range=DateRange("2024-01-07", "2024-01-09"),
            source_path=self.raw_path,
        )

        self.assertTrue(paths.train.exists())
        self.assertTrue(paths.validation.exists())
        self.assertTrue(paths.test.exists())
        self.assertEqual(len(pd.read_csv(paths.train)), 3)
        self.assertEqual(len(pd.read_csv(paths.validation)), 3)
        self.assertEqual(len(pd.read_csv(paths.test)), 3)
        self.assertEqual(paths.train, train_path_for_symbol(self.symbol))
        self.assertEqual(paths.validation, validation_path_for_symbol(self.symbol))
        self.assertEqual(paths.test, test_path_for_symbol(self.symbol))

    def test_split_rejects_overlapping_ranges(self) -> None:
        with self.assertRaisesRegex(ValueError, "Train range must end before validation range starts"):
            split_symbol_dataset(
                self.symbol,
                train_range=DateRange("2024-01-01", "2024-01-04"),
                validation_range=DateRange("2024-01-04", "2024-01-06"),
                test_range=DateRange("2024-01-07", "2024-01-09"),
                source_path=self.raw_path,
            )


if __name__ == "__main__":
    unittest.main()
