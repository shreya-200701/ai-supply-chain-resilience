"""Causal feature engineering and strict unit_id splitting for NASA C-MAPSS FD001."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["unit_id", "cycle"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
ALL_RAW_COLS = ID_COLS + SETTING_COLS + SENSOR_COLS

# Standard rolling windows (strictly trailing / causal — never centered)
ROLL_WINDOWS = (5, 15)


def load_cmapss_fd001(cmapss_dir: Path | str = "data/raw/cmapss") -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load raw FD001 train, test, and RUL files with canonical column names."""
    d = Path(cmapss_dir)
    train_df = pd.read_csv(d / "train_FD001.txt", sep=r"\s+", header=None, names=ALL_RAW_COLS)
    test_df = pd.read_csv(d / "test_FD001.txt", sep=r"\s+", header=None, names=ALL_RAW_COLS)
    test_rul = pd.read_csv(d / "RUL_FD001.txt", sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=float)

    # Attach exact uncapped true RUL to training trajectories (complete run-to-failure)
    max_cycle = train_df.groupby("unit_id")["cycle"].transform("max")
    train_df["true_rul_raw"] = (max_cycle - train_df["cycle"]).astype(float)
    return train_df, test_df, test_rul


def split_unit_ids(
    unit_ids: np.ndarray,
    train_n: int = 60,
    calib_n: int = 20,
    sim_n: int = 20,
    seed: int = 20261224,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Disjoint reproducible unit_id split (never row-split!)."""
    unique = np.sort(np.unique(unit_ids))
    if len(unique) != train_n + calib_n + sim_n:
        raise ValueError(
            f"Expected {train_n + calib_n + sim_n} units, got {len(unique)}"
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique)
    return (
        np.sort(perm[:train_n]),
        np.sort(perm[train_n : train_n + calib_n]),
        np.sort(perm[train_n + calib_n :]),
    )


def select_informative_sensors(train_subset: pd.DataFrame, min_std: float = 1e-3) -> list[str]:
    """Drop constant / near-constant sensors using ONLY the training split."""
    stds = train_subset[SENSOR_COLS].std(ddof=1)
    return [c for c in SENSOR_COLS if float(stds[c]) >= min_std]


def build_causal_features(df: pd.DataFrame, active_sensors: list[str]) -> pd.DataFrame:
    """Build strictly backward-looking per-unit features with zero future leakage.

    For each active sensor:
      - raw value at cycle t
      - trailing rolling mean over w in ROLL_WINDOWS (min_periods=1)
      - trailing rolling std over w in ROLL_WINDOWS (min_periods=1, fillna 0.0)
      - trailing delta over 5 cycles: x(t) - x(max(1, t-5))
    Plus elapsed cycle count `cycle` (known at inference time).
    """
    ordered = df.sort_values(["unit_id", "cycle"]).copy()
    grp = ordered.groupby("unit_id", sort=False)

    parts: list[pd.Series] = [ordered["cycle"].astype(float).rename("cycle")]
    for col in active_sensors:
        s = ordered[col].astype(float)
        parts.append(s.rename(col))
        for w in ROLL_WINDOWS:
            rm = grp[col].transform(lambda x, win=w: x.rolling(win, min_periods=1).mean())
            rs = grp[col].transform(lambda x, win=w: x.rolling(win, min_periods=1).std(ddof=0)).fillna(0.0)
            parts.append(rm.rename(f"{col}_rmean{w}"))
            parts.append(rs.rename(f"{col}_rstd{w}"))
        delta5 = s - grp[col].shift(5).fillna(grp[col].transform("first"))
        parts.append(delta5.rename(f"{col}_diff5"))

    feats = pd.concat(parts, axis=1)
    feats.index = ordered.index
    return feats.loc[df.index]
