# -*- coding: utf-8 -*-
"""
EE106 — Digital Health Data Visualisation (Week 1)

Project context:
Hospital-at-Home / Virtual Ward monitoring using wearables capturing:
- Heart rate (HR)
- Respiration rate (RR)
- Temperature
- Oxygen saturation (SpO2)
- Optional triaxial accelerometer (ax, ay, az)

Goals met:
1) Timestamp datatype + representations (ISO strings, epoch seconds, epoch ms, timezone-aware handling)
2) Pandas cleaning: drop duplicates, merge same timestamp rows, interpolate missing values
3) Time-series plots (HR/RR/Temp/SpO2 vs time): labelled, sensible y-limits, optional zoom window
4) Statistical plots (Seaborn if available): histograms, boxplots, correlation heatmap
5) Alerts: threshold flags + per-person alert exports

Spyder:
- Put health_data_week1.csv in same folder as this script
- Run (F5)
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    HAS_SEABORN = True
except Exception:
    HAS_SEABORN = False


# =========================
# CONFIG
# =========================
CSV_PATH = Path("health_data_week1.csv")
OUT_DIR = Path("outputs_week1")

N_PEOPLE = 10

# Resample interval for a uniform timebase (recommended for smooth interpolation)
# Set to "" to disable resampling.
RESAMPLE_RULE = "1min"

# Optional zoom window for additional zoomed time-series plots
# Set both to None to disable zoom plots
ZOOM_START = "2026-02-01 10:00:00"
ZOOM_END   = "2026-02-01 12:00:00"

# If you know your column names, set them; otherwise leave None for auto-detect
ID_COL: str | None = None
TS_COL: str | None = None

PREFERRED_ID_NAMES = [
    "participant_id", "patient_id", "subject_id", "user_id", "id", "participant", "patient", "subject"
]
PREFERRED_TS_NAMES = [
    "timestamp", "datetime", "date_time", "recorded_at", "time", "date", "ts"
]

# Biomarker alias mapping -> standard names
ALIAS_MAP = {
    "heart_rate": ["heart_rate", "hr", "heartrate"],
    "respiration_rate": ["respiration_rate", "rr", "resp_rate", "respirationrate"],
    "temperature": ["temperature", "temp"],
    "spo2": ["spo2", "sp02", "oxygen", "oxygen_saturation"],
}

# Accelerometer aliases (optional)
ACCEL_ALIASES = {
    "ax": ["ax", "acc_x", "accel_x", "acceleration_x"],
    "ay": ["ay", "acc_y", "accel_y", "acceleration_y"],
    "az": ["az", "acc_z", "accel_z", "acceleration_z"],
}

# Axis ranges (edit if your module expects different ranges)
AXIS_LIMITS = {
    "heart_rate": (30, 200),          # bpm
    "respiration_rate": (5, 40),      # breaths/min
    "temperature": (34, 41),          # °C
    "spo2": (70, 100),                # %
    "accel_magnitude": (0, None),     # auto upper
}

# Labels with units
LABELS = {
    "heart_rate": "Heart Rate (bpm)",
    "respiration_rate": "Respiration Rate (breaths/min)",
    "temperature": "Temperature (°C)",
    "spo2": "SpO₂ (%)",
    "accel_magnitude": "Acceleration Magnitude (arb.)",
}

# Alerts (applied only if column exists)
ALERT_RULES = {
    "heart_rate": {"high": 120, "low": 40},
    "respiration_rate": {"high": 24, "low": 8},
    "temperature": {"high": 38.0, "low": 35.0},
    "spo2": {"low": 92},
}

# Plot toggles
MAKE_PLOTS = True
MAKE_STATS_PLOTS = True
MAKE_CORRELATION_HEATMAP = True  # requires seaborn


# =========================
# Helper functions
# =========================
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower().strip() if ch.isalnum())


def sanitize_filename(value: object, max_len: int = 80) -> str:
    s = str(value).strip()
    s = re.sub(r'[<>:"/\\|?*\x00-\x1F]', "_", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(" .")
    return (s if s else "UNKNOWN")[:max_len]


def find_best_column(columns: list[str], preferred: list[str]) -> str | None:
    col_norm = {c: norm(c) for c in columns}
    pref_norm = [norm(p) for p in preferred]

    # exact match
    for p in pref_norm:
        for c, cn in col_norm.items():
            if cn == p:
                return c

    # substring match
    for p in pref_norm:
        for c, cn in col_norm.items():
            if p and p in cn:
                return c

    return None


def print_headers(path: Path) -> None:
    head = pd.read_csv(path, nrows=5, low_memory=False)
    print("\n=== CSV HEADERS ===")
    print(list(head.columns))
    print("===================\n")


def detect_id_timestamp(path: Path, id_col: str | None, ts_col: str | None) -> tuple[str, str]:
    head = pd.read_csv(path, nrows=200, low_memory=False)
    cols = list(head.columns)

    if id_col and ts_col:
        return id_col, ts_col

    det_id = id_col or find_best_column(cols, PREFERRED_ID_NAMES)
    det_ts = ts_col or find_best_column(cols, PREFERRED_TS_NAMES)

    # Timestamp fallback: best datetime parse success
    if not det_ts:
        best_col, best_score = None, -1.0
        for c in cols:
            parsed = pd.to_datetime(head[c], errors="coerce")
            score = float(parsed.notna().mean())
            if score > best_score:
                best_col, best_score = c, score
        if best_score >= 0.4:
            det_ts = best_col

    # ID fallback: repetition score (IDs repeat; timestamps usually mostly unique)
    if not det_id:
        best_col, best_score = None, -1.0
        for c in cols:
            s = head[c].dropna()
            if s.empty:
                continue
            score = 1.0 - (s.astype(str).nunique() / max(1, len(s)))
            if score > best_score:
                best_col, best_score = c, score
        if best_score >= 0.1:
            det_id = best_col

    if not det_id or not det_ts:
        raise ValueError("Could not auto-detect ID/timestamp columns. Set ID_COL and TS_COL in CONFIG.")

    print(f"Detected ID_COL = {det_id}")
    print(f"Detected TS_COL = {det_ts}\n")
    return det_id, det_ts


def map_aliases(df: pd.DataFrame, alias_map: dict[str, list[str]]) -> pd.DataFrame:
    df = df.copy()
    cols_by_norm = {norm(c): c for c in df.columns}

    for std, aliases in alias_map.items():
        if std in df.columns:
            continue
        for a in aliases:
            a_col = cols_by_norm.get(norm(a))
            if a_col and a_col in df.columns:
                df[std] = df[a_col]
                break

    return df


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def parse_timestamp_with_detection(df: pd.DataFrame, ts_col: str) -> tuple[pd.DataFrame, str]:
    """
    Goal (1): Recognise timestamp representations and convert to datetime.

    Tries:
    - ISO / datetime strings
    - Epoch milliseconds
    - Epoch seconds

    Also:
    - If timezone-aware timestamps appear, they will remain tz-aware.
      For plotting and resampling, this is fine in pandas; you can also convert to local/UTC if needed.
    """
    df = df.copy()

    # Attempt 1: normal datetime parsing (ISO strings etc.)
    p0 = pd.to_datetime(df[ts_col], errors="coerce")
    s0 = float(p0.notna().mean())

    # Attempt 2: epoch milliseconds
    pms = pd.to_datetime(df[ts_col], errors="coerce", unit="ms")
    sms = float(pms.notna().mean())

    # Attempt 3: epoch seconds
    ps = pd.to_datetime(df[ts_col], errors="coerce", unit="s")
    ss = float(ps.notna().mean())

    best = max(
        [(s0, p0, "datetime_string_or_iso"), (sms, pms, "epoch_milliseconds"), (ss, ps, "epoch_seconds")],
        key=lambda x: x[0],
    )

    df[ts_col] = best[1]
    mode = best[2]

    print(f"Timestamp parse success: ISO={s0:.2f}, ms={sms:.2f}, s={ss:.2f} -> chosen: {mode}")
    return df, mode


def drop_duplicates_and_merge(df: pd.DataFrame, id_col: str, ts_col: str) -> pd.DataFrame:
    """
    Goal (2): clean duplicates and merge same timestamp rows.
    - Drops exact duplicate rows
    - Merges rows with same (ID, timestamp) by mean of numeric columns
    """
    df = df.copy()

    df = df.drop_duplicates()
    df = df.groupby([id_col, ts_col], as_index=False).mean(numeric_only=True)

    return df


def resample_and_interpolate(df: pd.DataFrame, id_col: str, ts_col: str, rule: str | None) -> pd.DataFrame:
    """
    Goal (2): uniform timebase + interpolation between missing values.
    Per participant:
    - sort
    - set timestamp index
    - optional resample to regular grid
    - time interpolation to fill gaps
    """
    df = df.copy().sort_values([id_col, ts_col]).set_index(ts_col)
    frames: list[pd.DataFrame] = []

    for pid, g in df.groupby(id_col):
        g2 = g.drop(columns=[id_col])

        if rule:
            g2 = g2.resample(rule).mean()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g2 = g2.interpolate(method="time", limit_direction="both")

        g2[id_col] = pid
        frames.append(g2)

    out = pd.concat(frames).reset_index().sort_values([id_col, ts_col])
    return out


def first_n_people(df: pd.DataFrame, id_col: str, n: int) -> pd.DataFrame:
    ids = df[id_col].dropna().astype(str).map(str.strip).unique().tolist()[:n]
    return df[df[id_col].astype(str).map(str.strip).isin(ids)].copy()


def apply_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Goal (5): threshold-based alert flags.
    Adds:
    - alert_<biomarker> in {0,1}
    - alert overall in {0,1}
    """
    df = df.copy()
    overall = pd.Series(False, index=df.index)

    for col, bounds in ALERT_RULES.items():
        if col not in df.columns:
            continue

        flag = pd.Series(False, index=df.index)

        if "high" in bounds and bounds["high"] is not None:
            flag |= df[col] > bounds["high"]
        if "low" in bounds and bounds["low"] is not None:
            flag |= df[col] < bounds["low"]

        df[f"alert_{col}"] = flag.astype(int)
        overall |= flag

    df["alert"] = overall.astype(int)
    return df


def plot_series(df_pid: pd.DataFrame, pid_safe: str, ts_col: str, col: str, out_dir: Path, suffix: str = "") -> None:
    fig = plt.figure(figsize=(12, 4))
    plt.plot(df_pid[ts_col], df_pid[col])

    plt.xlabel("Time")
    plt.ylabel(LABELS.get(col, col.replace("_", " ").title()))
    plt.title(f"{LABELS.get(col, col)} vs Time (Participant {pid_safe})")
    plt.grid(True)

    lo, hi = AXIS_LIMITS.get(col, (None, None))
    if lo is not None or hi is not None:
        plt.ylim(lo, hi)

    plt.tight_layout()
    fig.savefig(out_dir / f"{pid_safe}_{col}_vs_time{suffix}.png", dpi=200)
    plt.close(fig)


def plot_time_series_bundle(df_pid: pd.DataFrame, pid_safe: str, ts_col: str, out_dir: Path) -> None:
    cols = [c for c in ["heart_rate", "respiration_rate", "temperature", "spo2", "accel_magnitude"] if c in df_pid.columns]
    if not cols:
        return

    # Full range
    for c in cols:
        plot_series(df_pid, pid_safe, ts_col, c, out_dir, suffix="")

    # Optional zoom
    if ZOOM_START and ZOOM_END:
        zs = pd.to_datetime(ZOOM_START)
        ze = pd.to_datetime(ZOOM_END)
        zoom = df_pid[(df_pid[ts_col] >= zs) & (df_pid[ts_col] <= ze)]
        if not zoom.empty:
            for c in cols:
                plot_series(zoom, pid_safe, ts_col, c, out_dir, suffix="_zoom")


def plot_statistics(df_pid: pd.DataFrame, pid_safe: str, out_dir: Path) -> None:
    cols = [c for c in ["heart_rate", "respiration_rate", "temperature", "spo2"] if c in df_pid.columns]
    if not cols:
        return

    # Histograms
    for c in cols:
        fig = plt.figure(figsize=(6, 4))
        data = df_pid[c].dropna()

        if HAS_SEABORN:
            sns.histplot(data, kde=True)
        else:
            plt.hist(data, bins=30)

        plt.xlabel(LABELS.get(c, c))
        plt.ylabel("Count")
        plt.title(f"Distribution of {LABELS.get(c, c)} (Participant {pid_safe})")
        plt.tight_layout()
        fig.savefig(out_dir / f"{pid_safe}_{c}_hist.png", dpi=200)
        plt.close(fig)

    # Boxplot across biomarkers
    fig = plt.figure(figsize=(8, 4))
    data = df_pid[cols].dropna(how="all")
    if HAS_SEABORN:
        sns.boxplot(data=data)
    else:
        plt.boxplot([data[c].dropna().values for c in cols], tick_labels=cols)

    plt.title(f"Biomarker Summary (Participant {pid_safe})")
    plt.tight_layout()
    fig.savefig(out_dir / f"{pid_safe}_biomarkers_box.png", dpi=200)
    plt.close(fig)

    # Correlation heatmap
    if MAKE_CORRELATION_HEATMAP and HAS_SEABORN:
        corr = df_pid[cols].corr()
        fig = plt.figure(figsize=(6, 5))
        sns.heatmap(corr, annot=True, vmin=-1, vmax=1)
        plt.title(f"Correlation (Participant {pid_safe})")
        plt.tight_layout()
        fig.savefig(out_dir / f"{pid_safe}_correlation_heatmap.png", dpi=200)
        plt.close(fig)


# =========================
# Main
# =========================
def main() -> None:
    ensure_dir(OUT_DIR)

    print_headers(CSV_PATH)

    # Detect ID + TS columns
    id_col, ts_col = detect_id_timestamp(CSV_PATH, ID_COL, TS_COL)

    # Load full CSV
    df = pd.read_csv(CSV_PATH, low_memory=False)

    # Clean ID early
    df[id_col] = df[id_col].astype(str).map(str.strip)

    # Standardise biomarker/accel names
    df = map_aliases(df, ALIAS_MAP)
    df = map_aliases(df, ACCEL_ALIASES)

    # Parse timestamp (ISO / epoch ms / epoch s)
    df, ts_mode = parse_timestamp_with_detection(df, ts_col)

    # Drop invalid timestamp/ID
    df = df.dropna(subset=[id_col, ts_col])

    # Columns present
    biomarker_cols = [c for c in ["heart_rate", "respiration_rate", "temperature", "spo2"] if c in df.columns]
    accel_cols = [c for c in ["ax", "ay", "az"] if c in df.columns]

    # Numeric conversion
    df = coerce_numeric(df, biomarker_cols + accel_cols)

    # Goal (2): drop duplicates + merge same (ID, timestamp)
    df = drop_duplicates_and_merge(df, id_col, ts_col)

    # Goal (2): uniform timebase + interpolation
    rule = RESAMPLE_RULE.strip() if RESAMPLE_RULE.strip() else None
    df_clean = resample_and_interpolate(df, id_col, ts_col, rule)

    # First N participants
    df_n = first_n_people(df_clean, id_col, N_PEOPLE)

    # Acceleration magnitude if accel exists
    if all(c in df_n.columns for c in ["ax", "ay", "az"]):
        df_n["accel_magnitude"] = np.sqrt(df_n["ax"] ** 2 + df_n["ay"] ** 2 + df_n["az"] ** 2)

    # Goal (5): alerts
    df_n = apply_alerts(df_n)

    # Save combined cleaned output
    df_n.to_csv(OUT_DIR / "health_data_week1_cleaned_first_10.csv", index=False)

    # Save metadata (evidence for timestamp representation + processing choices)
    meta = OUT_DIR / "run_metadata.txt"
    meta.write_text(
        f"Timestamp column: {ts_col}\n"
        f"Timestamp parsing mode chosen: {ts_mode}\n"
        f"Resample rule: {rule}\n"
        f"Individuals extracted: {N_PEOPLE}\n"
        f"Biomarkers found: {biomarker_cols}\n"
        f"Accel found: {accel_cols}\n"
        f"Seaborn available: {HAS_SEABORN}\n",
        encoding="utf-8",
    )

    # Per-participant outputs
    summary_rows = []
    for pid, g in df_n.groupby(id_col):
        pid_safe = sanitize_filename(pid)
        pid_dir = OUT_DIR / f"participant_{pid_safe}"
        ensure_dir(pid_dir)

        # Per-person cleaned data and alert-only rows
        g.to_csv(pid_dir / f"{pid_safe}_cleaned.csv", index=False)
        g[g["alert"] == 1].to_csv(pid_dir / f"{pid_safe}_alerts.csv", index=False)

        # Descriptive stats for biomarkers
        if biomarker_cols:
            g[biomarker_cols].describe().T.to_csv(pid_dir / f"{pid_safe}_biomarker_stats.csv")

        # Plots
        if MAKE_PLOTS:
            plot_time_series_bundle(g, pid_safe, ts_col, pid_dir)
        if MAKE_STATS_PLOTS:
            plot_statistics(g, pid_safe, pid_dir)

        summary_rows.append(
            {
                "participant_id": str(pid),
                "participant_safe": pid_safe,
                "rows": int(len(g)),
                "alerts": int((g["alert"] == 1).sum()),
            }
        )

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "summary_first_10.csv", index=False)

    print("DONE")
    print("Outputs folder:", OUT_DIR.resolve())
    print("Timestamp mode used:", ts_mode)


if __name__ == "__main__":
    main()
