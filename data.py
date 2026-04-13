"""
Dataset utilities for the RevIN paper experiments.

Datasets
--------
ETTh1, ETTh2  — Electricity Transformer Temperature, hourly,  7 variables
ETTm1         — Electricity Transformer Temperature, 15-min,  7 variables
ECL           — Electricity Consuming Load, hourly, 321 variables
AirQuality    — UCI Air Quality, hourly, 13 variables
Nasdaq        — 82 market variables, daily
M4            — 100k univariate series (6 frequencies)

Split rows (absolute, matching Informer / SCINet official code)
---------------------------------------------------------------
ETTh1/ETTh2 : train=8640  val=11520  total≈17420
ETTm1       : train=34560 val=46080  total≈69680
ECL         : train=18317 val=21044  total≈26304
AirQuality  : train=6675  val=7612   total≈9357
Nasdaq      : 70/10/20% proportional (no canonical split)

All series are z-score normalised using training-set statistics.
"""

from __future__ import annotations

import io
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# ─────────────────────────────────────────────────────────────────────────────
# Download helpers
# ─────────────────────────────────────────────────────────────────────────────

ETT_BASE_URL = (
    "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/"
)


def _download_file(url: str, dst: Path, desc: str = "") -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {desc or url} …")
    tmp = dst.with_suffix(".tmp")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _download_ett(data_dir: Path) -> None:
    for name in ("ETTh1.csv", "ETTh2.csv", "ETTm1.csv"):
        _download_file(ETT_BASE_URL + name, data_dir / name, name)


def _download_ecl(data_dir: Path) -> Path:
    csv_path = data_dir / "ECL.csv"
    if csv_path.exists():
        return csv_path
    data_dir.mkdir(parents=True, exist_ok=True)
    # Try multiple mirrors for ECL
    urls = [
        "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/electricity/electricity.txt.gz",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip",
    ]
    for url in urls:
        try:
            _download_file(url, data_dir / Path(url).name, "ECL")
            break
        except Exception:
            continue

    # Try gzipped version first
    gz = data_dir / "electricity.txt.gz"
    if gz.exists():
        import gzip
        with gzip.open(gz, "rb") as f:
            raw = f.read()
        df = pd.read_csv(io.BytesIO(raw), sep=",", header=None)
        df.to_csv(csv_path, index=False)
        return csv_path

    # Try zip version
    zp = data_dir / "LD2011_2014.txt.zip"
    if zp.exists():
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(data_dir)
        raw_path = data_dir / "LD2011_2014.txt"
        df = pd.read_csv(raw_path, sep=";", decimal=",", index_col=0, parse_dates=True)
        df.to_csv(csv_path)
        return csv_path

    raise FileNotFoundError(
        "Could not download ECL. Please download manually from:\n"
        "https://archive.ics.uci.edu/ml/datasets/ElectricityLoadDiagrams20112014\n"
        f"and place 'ECL.csv' in {data_dir}"
    )


def _download_air_quality(data_dir: Path) -> Path:
    csv_path = data_dir / "AirQuality.csv"
    if csv_path.exists():
        return csv_path
    data_dir.mkdir(parents=True, exist_ok=True)
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00360/AirQualityUCI.zip"
    zip_path = data_dir / "AirQualityUCI.zip"
    _download_file(url, zip_path, "AirQuality")
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.endswith(".xlsx") or name.endswith(".csv"):
                zf.extract(name, data_dir)
                break

    # Find the extracted file
    for p in data_dir.glob("*.xlsx"):
        df = pd.read_excel(p, sheet_name=0)
        break
    else:
        for p in data_dir.glob("AirQuality*.csv"):
            df = pd.read_csv(p, sep=";", decimal=",")
            break
        else:
            raise FileNotFoundError("AirQuality file not found after extraction")

    # Drop date/time columns and rows with all -200 (missing)
    time_cols = [c for c in df.columns if "Date" in c or "Time" in c]
    df = df.drop(columns=time_cols, errors="ignore")
    df = df.replace(-200, np.nan)
    df = df.dropna(how="all")
    df = df.select_dtypes(include=[np.number])
    df.to_csv(csv_path, index=False)
    return csv_path


def _download_nasdaq(data_dir: Path) -> Path:
    csv_path = data_dir / "Nasdaq.csv"
    if csv_path.exists():
        return csv_path
    data_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00056/"
        "CNNpred.zip"
    )
    zip_path = data_dir / "CNNpred.zip"
    try:
        _download_file(url, zip_path, "Nasdaq/CNNpred")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(data_dir)
    except Exception:
        pass

    # Try the NASDAQ dataset from a known GitHub mirror of the paper's data
    url2 = (
        "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/"
        "master/nasdaq/nasdaq100_padding.txt"
    )
    raw = data_dir / "nasdaq100.txt"
    try:
        _download_file(url2, raw, "Nasdaq100")
        df = pd.read_csv(raw, header=None)
        df.to_csv(csv_path, index=False)
        return csv_path
    except Exception:
        pass

    raise FileNotFoundError(
        "Could not download Nasdaq dataset. Please place 'Nasdaq.csv' "
        f"in {data_dir} with shape (T, 82)."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Split boundaries (absolute row counts matching official repos)
# ─────────────────────────────────────────────────────────────────────────────

# fmt: off
SPLIT_BOUNDS: dict[str, dict[str, tuple[int, int]]] = {
    # Informer paper / official code split points
    "ETTh1": {"train": (0, 8640),  "val": (8640,  11520), "test": (11520, 17420)},
    "ETTh2": {"train": (0, 8640),  "val": (8640,  11520), "test": (11520, 17420)},
    "ETTm1": {"train": (0, 34560), "val": (34560, 46080), "test": (46080, 69680)},
    # 15/3/4 months at hourly resolution (≈30.5 days/month)
    "ECL":   {"train": (0, 18317), "val": (18317, 21044), "test": (21044, 26304)},
    # Air quality: 6675/937/1745 rows (70/10/20%)
    "AirQuality": {"train": (0, 6675), "val": (6675, 7612), "test": (7612, 9357)},
    # Nasdaq: 70/10/20 proportional (applied dynamically)
}
# fmt: on


def _proportional_bounds(total: int, ratios=(0.7, 0.1, 0.2)):
    t1 = int(total * ratios[0])
    t2 = t1 + int(total * ratios[1])
    return {"train": (0, t1), "val": (t1, t2), "test": (t2, total)}


# ─────────────────────────────────────────────────────────────────────────────
# Core sliding-window dataset
# ─────────────────────────────────────────────────────────────────────────────

class TimeSeriesDataset(Dataset):
    """Sliding-window dataset.

    Returns ``(x, y)`` pairs:
      x : (T_x, K)  — input window (normalised)
      y : (T_y, K)  — forecast target (normalised)

    Normalisation uses z-score statistics from the training split.
    """

    def __init__(
        self,
        data: np.ndarray,               # (T_total, K)
        input_len: int,
        pred_len: int,
        split_indices: tuple[int, int], # (start, end) into data
        mean: np.ndarray | None = None, # (1, K)
        std:  np.ndarray | None = None, # (1, K)
    ) -> None:
        start, end = split_indices
        raw = data[start:end]           # (split_len, K)

        if mean is None:
            mean = raw.mean(axis=0, keepdims=True)
        if std is None:
            std = raw.std(axis=0, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)

        self.mean = mean
        self.std  = std
        self.data = (raw - mean) / std  # normalise
        self.input_len = input_len
        self.pred_len  = pred_len
        self.n_samples = max(0, len(self.data) - input_len - pred_len + 1)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        s = idx
        m = idx + self.input_len
        e = m + self.pred_len
        x = torch.tensor(self.data[s:m], dtype=torch.float32)
        y = torch.tensor(self.data[m:e], dtype=torch.float32)
        return x, y


# ─────────────────────────────────────────────────────────────────────────────
# Public factory
# ─────────────────────────────────────────────────────────────────────────────

Split = Literal["train", "val", "test"]
DatasetName = Literal["ETTh1", "ETTh2", "ETTm1", "ECL", "AirQuality", "Nasdaq"]


def get_dataloaders(
    dataset_name: DatasetName,
    input_len: int,
    pred_len: int,
    data_dir: str | Path = "./data",
    batch_size: int = 32,
    num_workers: int = 0,
    train_data: np.ndarray | None = None,  # for cross-domain: override train source
    test_data:  np.ndarray | None = None,  # for cross-domain: override test source
) -> dict[Split, DataLoader]:
    """Return train/val/test DataLoaders for a named dataset.

    Data are downloaded automatically when not in *data_dir*.
    """
    data_dir = Path(data_dir)

    # ── load raw data ──
    if dataset_name in ("ETTh1", "ETTh2", "ETTm1"):
        _download_ett(data_dir)
        df = pd.read_csv(data_dir / f"{dataset_name}.csv", parse_dates=["date"],
                         index_col="date")
        bounds = SPLIT_BOUNDS[dataset_name]
    elif dataset_name == "ECL":
        _download_ecl(data_dir)
        df = pd.read_csv(data_dir / "ECL.csv")
        df = df.select_dtypes(include=[np.number])
        bounds = SPLIT_BOUNDS["ECL"]
    elif dataset_name == "AirQuality":
        _download_air_quality(data_dir)
        df = pd.read_csv(data_dir / "AirQuality.csv")
        bounds = SPLIT_BOUNDS["AirQuality"]
    elif dataset_name == "Nasdaq":
        _download_nasdaq(data_dir)
        df = pd.read_csv(data_dir / "Nasdaq.csv", header=None)
        df = df.select_dtypes(include=[np.number])
        bounds = _proportional_bounds(len(df))
    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r}")

    data = df.values.astype(np.float32)

    # ── cross-domain override ──
    if train_data is not None:
        tr_raw = train_data
    else:
        tr_s, tr_e = bounds["train"]
        tr_raw = data[tr_s:tr_e]

    tr_mean = tr_raw.mean(axis=0, keepdims=True)
    tr_std  = tr_raw.std(axis=0,  keepdims=True)
    tr_std  = np.where(tr_std < 1e-8, 1.0, tr_std)

    if test_data is not None:
        # Cross-domain: different source for train vs test
        loaders: dict[Split, DataLoader] = {}
        for split, raw in [("train", train_data), ("val", train_data), ("test", test_data)]:
            total = len(raw)
            if split in ("train", "val"):
                b = _proportional_bounds(total)
                sl_bounds = b[split]
            else:
                sl_bounds = (0, total)
            ds = TimeSeriesDataset(raw, input_len, pred_len, sl_bounds, tr_mean, tr_std)
            loaders[split] = DataLoader(ds, batch_size=batch_size,
                                        shuffle=(split == "train"),
                                        num_workers=num_workers)
        return loaders

    loaders = {}
    for split in ("train", "val", "test"):
        sl_s, sl_e = bounds[split]
        # clamp to actual data length
        sl_e = min(sl_e, len(data))
        ds = TimeSeriesDataset(data, input_len, pred_len,
                               (sl_s, sl_e), tr_mean, tr_std)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            drop_last=False,
        )
    return loaders


# ─────────────────────────────────────────────────────────────────────────────
# M4 dataset
# ─────────────────────────────────────────────────────────────────────────────

M4_HORIZONS = {
    "Yearly":    6,
    "Quarterly": 8,
    "Monthly":   18,
    "Weekly":    13,
    "Daily":     14,
    "Hourly":    48,
}
M4_SEASONAL_PERIODS = {
    "Yearly": 1, "Quarterly": 4, "Monthly": 12,
    "Weekly": 1, "Daily": 1,   "Hourly": 24,
}


class M4Dataset(Dataset):
    """Univariate M4 competition dataset (single frequency group).

    Downloads data from the M4 GitHub if not present.
    """

    BASE_URL = (
        "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/"
    )

    def __init__(
        self,
        frequency: str,
        split: Split,
        data_dir: Path,
        input_multiplier: int = 2,
    ):
        self.frequency = frequency
        horizon = M4_HORIZONS[frequency]
        csv_url_train = self.BASE_URL + f"Train/{frequency}-train.csv"
        csv_url_test  = self.BASE_URL + f"Test/{frequency}-test.csv"

        train_path = data_dir / f"M4_{frequency}_train.csv"
        test_path  = data_dir / f"M4_{frequency}_test.csv"
        _download_file(csv_url_train, train_path, f"M4 {frequency} train")
        _download_file(csv_url_test,  test_path,  f"M4 {frequency} test")

        train_df = pd.read_csv(train_path, index_col=0)
        test_df  = pd.read_csv(test_path,  index_col=0)

        self.horizon = horizon
        self.input_len = horizon * input_multiplier
        self.series: list[tuple[np.ndarray, np.ndarray]] = []  # (x, y)

        for i in range(len(train_df)):
            train_vals = train_df.iloc[i].dropna().values.astype(np.float32)
            test_vals  = test_df.iloc[i].dropna().values.astype(np.float32)

            if len(train_vals) < self.input_len:
                continue  # skip too-short series

            if split in ("train", "val"):
                # Create sliding windows from training portion
                n = len(train_vals)
                split_pt = int(n * 0.85) if split == "train" else n
                start    = 0 if split == "train" else int(n * 0.85)
                for j in range(start, split_pt - self.input_len - horizon + 1):
                    x = train_vals[j : j + self.input_len]
                    y = train_vals[j + self.input_len : j + self.input_len + horizon]
                    self.series.append((x, y))
            else:
                # Test: last input_len of train + horizon of test
                x = train_vals[-self.input_len:]
                y = test_vals[:horizon]
                if len(y) == horizon:
                    self.series.append((x, y))

    def __len__(self):
        return len(self.series)

    def __getitem__(self, idx):
        x, y = self.series[idx]
        # z-score normalise per series
        mu  = x.mean()
        sig = x.std() + 1e-8
        x_n = (x - mu) / sig
        y_n = (y - mu) / sig
        return (
            torch.tensor(x_n[:, None], dtype=torch.float32),   # (T, 1)
            torch.tensor(y_n[:, None], dtype=torch.float32),   # (H, 1)
            torch.tensor(mu,  dtype=torch.float32),
            torch.tensor(sig, dtype=torch.float32),
        )


def get_m4_loaders(
    frequency: str,
    data_dir: str | Path = "./data",
    batch_size: int = 256,
    num_workers: int = 0,
) -> dict[Split, DataLoader]:
    data_dir = Path(data_dir) / "M4"
    data_dir.mkdir(parents=True, exist_ok=True)
    loaders = {}
    for split in ("train", "val", "test"):
        ds = M4Dataset(frequency, split, data_dir)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
        )
    return loaders
