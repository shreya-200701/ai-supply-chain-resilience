"""Day 1-2 sanity tests for downloaded datasets and config files."""

from pathlib import Path

import pandas as pd
import yaml

RAW_DIR = Path("data/raw")
CONFIG_DIR = Path("configs")


def test_configs_parse_and_horizon_covers_max_disruption():
    bom = yaml.safe_load((CONFIG_DIR / "plant_bom.yaml").read_text(encoding="utf-8"))
    events = yaml.safe_load((CONFIG_DIR / "events.yaml").read_text(encoding="utf-8"))

    lt = bom["lead_times_weeks"]
    max_disrupted = lt["primary_normal_mean"] + max(lt["reroute_adder_weeks_default"].values())
    assert bom["simulation"]["horizon_weeks"] >= max_disrupted + 2.0, (
        "LP horizon H must cover max disrupted lead time + 2 weeks buffer"
    )
    assert lt["expedite_lag_lp"] >= 1, "LP expedite lag must be >= 1 week (no zero-lag optimism)"
    assert sum(s["machines_count"] for s in bom["skus"]) == bom["fleet"]["n_machines"]
    assert sum(bom["fleet"]["split_by_unit_id"].values()) == 100
    assert len(events["prediction_events"]) == 3
    assert any(e["id"] == "ever_given_2021" for e in events["stress_only_events"])


def test_gscpi_loaded_and_valid():
    path = RAW_DIR / "gscpi_monthly.csv"
    assert path.exists(), "Run scripts/check_and_fetch_data.py first"
    df = pd.read_csv(path, parse_dates=["date"])
    assert len(df) >= 250
    assert df["gscpi"].notna().all()
    assert df["date"].is_monotonic_increasing


def test_portwatch_loaded_with_required_columns():
    path = RAW_DIR / "portwatch_chokepoints_daily.csv"
    assert path.exists(), "Run scripts/check_and_fetch_data.py first"
    df = pd.read_csv(path, low_memory=False)
    for col in ("portid", "portname", "n_total", "n_tanker", "n_container", "n_cargo"):
        assert col in df.columns, f"Missing PortWatch column: {col}"
    assert df["portid"].nunique() >= 24
    assert (df["n_total"].dropna() >= 0).all()


def test_cmapss_fd001_integrity():
    cp_dir = RAW_DIR / "cmapss"
    tr = pd.read_csv(cp_dir / "train_FD001.txt", sep=r"\s+", header=None)
    te = pd.read_csv(cp_dir / "test_FD001.txt", sep=r"\s+", header=None)
    rul = pd.read_csv(cp_dir / "RUL_FD001.txt", sep=r"\s+", header=None)
    assert tr[0].nunique() == 100
    assert te[0].nunique() == 100
    assert len(rul) == 100
    assert tr.shape[1] == 26 and te.shape[1] == 26
