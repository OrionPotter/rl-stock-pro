from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import baostock as bs
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = DATA_DIR / "splits" / "train"
VALIDATION_DIR = DATA_DIR / "splits" / "validation"
TEST_DIR = DATA_DIR / "splits" / "test"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "models"
RUNS_DIR = ARTIFACTS_DIR / "runs"

BAOSTOCK_FIELDS = ",".join(
    [
        "date",
        "code",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "adjustflag",
        "turn",
        "tradestatus",
        "pctChg",
        "peTTM",
        "pbMRQ",
        "psTTM",
        "pcfNcfTTM",
        "isST",
    ]
)

NUMERIC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "adjustflag",
    "turn",
    "tradestatus",
    "pctChg",
    "peTTM",
    "pbMRQ",
    "psTTM",
    "pcfNcfTTM",
    "isST",
]


@dataclass(slots=True)
class DateRange:
    start: str
    end: str


@dataclass(slots=True)
class SplitPaths:
    raw: Path
    train: Path
    validation: Path
    test: Path


def _normalize_dataset(df: pd.DataFrame, path_hint: Path | str) -> pd.DataFrame:
    if df.empty:
        raise ValueError(f"Dataset is empty: {path_hint}")

    normalized = df.copy()
    normalized["date"] = pd.to_datetime(normalized["date"])
    for column in NUMERIC_COLUMNS:
        if column in normalized.columns:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

    normalized = normalized.sort_values("date").dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if normalized.empty:
        raise ValueError(f"Dataset has no valid OHLC rows after cleaning: {path_hint}")
    return normalized


def validate_date_range(date_range: DateRange, label: str) -> None:
    start = pd.Timestamp(date_range.start)
    end = pd.Timestamp(date_range.end)
    if start > end:
        raise ValueError(f"{label} start date must be earlier than or equal to end date: {date_range.start} > {date_range.end}")


def ensure_directories() -> None:
    for directory in (RAW_DIR, TRAIN_DIR, VALIDATION_DIR, TEST_DIR, MODEL_DIR, RUNS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def sanitize_symbol(symbol: str) -> str:
    return symbol.replace(".", "_")


def raw_path_for_symbol(symbol: str) -> Path:
    return RAW_DIR / f"{sanitize_symbol(symbol)}.csv"


def train_path_for_symbol(symbol: str) -> Path:
    return TRAIN_DIR / f"{sanitize_symbol(symbol)}.csv"


def test_path_for_symbol(symbol: str) -> Path:
    return TEST_DIR / f"{sanitize_symbol(symbol)}.csv"


def validation_path_for_symbol(symbol: str) -> Path:
    return VALIDATION_DIR / f"{sanitize_symbol(symbol)}.csv"


def model_dir_for_symbol(symbol: str) -> Path:
    return MODEL_DIR / sanitize_symbol(symbol)


def load_dataset(path: Path) -> pd.DataFrame:
    resolved_path = Path(path).resolve()
    stat = resolved_path.stat()
    return _load_dataset_cached(str(resolved_path), stat.st_mtime_ns).copy()


@lru_cache(maxsize=32)
def _load_dataset_cached(path_str: str, mtime_ns: int) -> pd.DataFrame:
    del mtime_ns
    df = pd.read_csv(path_str)
    return _normalize_dataset(df, path_str)


def list_symbols_from_raw_dir() -> list[str]:
    symbols: list[str] = []
    for file_path in RAW_DIR.glob("*.csv"):
        symbols.append(file_path.stem.replace("_", "."))
    return sorted(symbols)


@contextmanager
def baostock_session():
    login_result = bs.login()
    if login_result.error_code != "0":
        raise RuntimeError(f"Baostock login failed: {login_result.error_code} {login_result.error_msg}")
    try:
        yield
    finally:
        bs.logout()


def query_all_symbols(as_of_date: str) -> list[str]:
    with baostock_session():
        result = bs.query_all_stock(as_of_date)
        if result.error_code != "0":
            raise RuntimeError(f"query_all_stock failed: {result.error_code} {result.error_msg}")
        stock_df = result.get_data()
    return stock_df["code"].dropna().tolist()


def fetch_symbol_history(symbol: str, start_date: str, end_date: str, adjustflag: str = "2") -> pd.DataFrame:
    result = bs.query_history_k_data_plus(
        symbol,
        BAOSTOCK_FIELDS,
        start_date=start_date,
        end_date=end_date,
        frequency="d",
        adjustflag=adjustflag,
    )
    if result.error_code != "0":
        raise RuntimeError(f"query_history_k_data_plus failed for {symbol}: {result.error_code} {result.error_msg}")
    df = result.get_data()
    if df.empty:
        raise ValueError(f"No data returned for {symbol} between {start_date} and {end_date}")
    return _normalize_dataset(df, f"{symbol} {start_date}..{end_date}")


def fetch_and_save_symbols(
    symbols: Iterable[str],
    fetch_range: DateRange,
    adjustflag: str = "2",
) -> list[Path]:
    ensure_directories()
    output_paths: list[Path] = []
    symbol_list = list(symbols)
    if not symbol_list:
        raise ValueError("No symbols provided for fetching.")
    validate_date_range(fetch_range, "Fetch range")

    with baostock_session():
        for symbol in symbol_list:
            df = fetch_symbol_history(symbol, fetch_range.start, fetch_range.end, adjustflag=adjustflag)
            output_path = raw_path_for_symbol(symbol)
            df.to_csv(output_path, index=False)
            output_paths.append(output_path)
    return output_paths


def split_symbol_dataset(
    symbol: str,
    train_range: DateRange,
    validation_range: DateRange,
    test_range: DateRange,
    source_path: Path | None = None,
) -> SplitPaths:
    ensure_directories()
    validate_date_range(train_range, "Train range")
    validate_date_range(validation_range, "Validation range")
    validate_date_range(test_range, "Test range")
    if pd.Timestamp(train_range.end) >= pd.Timestamp(validation_range.start):
        raise ValueError("Train range must end before validation range starts.")
    if pd.Timestamp(validation_range.end) >= pd.Timestamp(test_range.start):
        raise ValueError("Validation range must end before test range starts.")
    raw_path = source_path or raw_path_for_symbol(symbol)
    df = load_dataset(raw_path)

    train_mask = (df["date"] >= pd.Timestamp(train_range.start)) & (df["date"] <= pd.Timestamp(train_range.end))
    validation_mask = (df["date"] >= pd.Timestamp(validation_range.start)) & (
        df["date"] <= pd.Timestamp(validation_range.end)
    )
    test_mask = (df["date"] >= pd.Timestamp(test_range.start)) & (df["date"] <= pd.Timestamp(test_range.end))

    train_df = df.loc[train_mask].reset_index(drop=True)
    validation_df = df.loc[validation_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)

    if train_df.empty:
        raise ValueError(f"No training data for {symbol} in range {train_range.start} to {train_range.end}")
    if validation_df.empty:
        raise ValueError(
            f"No validation data for {symbol} in range {validation_range.start} to {validation_range.end}"
        )
    if test_df.empty:
        raise ValueError(f"No test data for {symbol} in range {test_range.start} to {test_range.end}")

    train_path = train_path_for_symbol(symbol)
    validation_path = validation_path_for_symbol(symbol)
    test_path = test_path_for_symbol(symbol)
    train_df.to_csv(train_path, index=False)
    validation_df.to_csv(validation_path, index=False)
    test_df.to_csv(test_path, index=False)

    return SplitPaths(raw=raw_path, train=train_path, validation=validation_path, test=test_path)
