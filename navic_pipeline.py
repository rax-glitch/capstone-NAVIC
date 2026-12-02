from __future__ import annotations

import io
import re
import zipfile
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

F_L5 = 1176.45e6
F_S = 2492.028e6
DISPERSION_FACTOR = 40.3 * ((1.0 / (F_L5 ** 2)) - (1.0 / (F_S ** 2)))
TARGET_PRN_DEFAULT = 2
WINDOW_LEN = 60
STRIDE = 15
ROLLING_WINDOW = 900
ROLLING_MIN_PERIODS = 60
LOCK_THRESHOLD = 30
CYCLE_SLIP_THRESHOLD_M = 50.0
WEEKDAYS = {
    "SUNDAY": 0, "MONDAY": 1, "TUESDAY": 2, "WEDNESDAY": 3,
    "THURSDAY": 4, "FRIDAY": 5, "SATURDAY": 6,
}


class StableGatedDeltaBlock(nn.Module):
    """Architecture copied from the notebook's StableGatedDeltaBlock."""
    def __init__(self, d_in: int = 2, d_state: int = 16):
        super().__init__()
        self.d_state = d_state
        self.q_proj = nn.Linear(d_in, d_state)
        self.k_proj = nn.Linear(d_in, d_state)
        self.v_proj = nn.Linear(d_in, d_state)
        self.gate_alpha = nn.Linear(d_in, d_state)
        self.gate_beta = nn.Linear(d_in, 1)
        self.out_proj = nn.Linear(d_state, d_state)
        self.norm = nn.LayerNorm(d_state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        state = torch.zeros(batch, self.d_state, self.d_state, device=x.device)
        outputs = []
        for t in range(seq_len):
            xt = x[:, t, :]
            k = F.normalize(self.k_proj(xt), p=2, dim=-1)
            q = F.normalize(self.q_proj(xt), p=2, dim=-1)
            v = self.v_proj(xt)
            alpha = torch.sigmoid(self.gate_alpha(xt)).unsqueeze(-1)
            beta = torch.sigmoid(self.gate_beta(xt)).unsqueeze(-1)
            retrieved = torch.bmm(state, k.unsqueeze(-1))
            error = v.unsqueeze(-1) - retrieved
            update = beta * torch.bmm(error, k.unsqueeze(1))
            state = alpha * state + update
            outputs.append(torch.bmm(state, q.unsqueeze(-1)).squeeze(-1))
        hidden_seq = torch.stack(outputs, dim=1)
        return self.norm(self.out_proj(hidden_seq))


class StableGatedDeltaNet(nn.Module):
    """Architecture copied from the notebook's StableGatedDeltaNet."""
    def __init__(self, d_in: int = 2, d_state: int = 16):
        super().__init__()
        self.ssm = StableGatedDeltaBlock(d_in, d_state)
        self.head = nn.Sequential(
            nn.Linear(d_state, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.ssm(x)
        return self.head(torch.mean(hidden, dim=1))


def load_gated_deltanet_weights(weight_source: bytes | str) -> StableGatedDeltaNet:
    """Load the notebook state_dict; supports its .pth and .pth.zip uploads."""
    model = StableGatedDeltaNet()
    source = io.BytesIO(weight_source) if isinstance(weight_source, bytes) else weight_source
    state = torch.load(source, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _parse_date_anchor(path: str) -> date | None:
    # Dataset week/date folder convention: DD_MM_YYYY (e.g. 15_03_2015).
    for part in path.replace("\\", "/").split("/"):
        match = re.fullmatch(r"(\d{2})_(\d{2})_(\d{4})", part)
        if match:
            try:
                return date(int(match.group(3)), int(match.group(2)), int(match.group(1)))
            except ValueError:
                return None
    return None


def _index_hour_path(path: str) -> dict[str, Any] | None:
    normalized = path.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    lower = [p.lower() for p in parts]
    try:
        irnss_idx = lower.index("irnss_parameters")
    except ValueError:
        return None
    if irnss_idx + 2 >= len(parts):
        return None
    weekday = parts[irnss_idx + 1].upper()
    if weekday not in WEEKDAYS:
        return None
    hour_text = parts[irnss_idx + 2]
    if not re.fullmatch(r"\d{1,2}", hour_text):
        return None
    hour = int(hour_text)
    if not 0 <= hour <= 23:
        return None
    anchor = _parse_date_anchor(normalized)
    if anchor is None:
        return None
    explicit_year_folders = {int(p) for p in parts if p in ("2015", "2016")}
    split_year = next(iter(explicit_year_folders)) if len(explicit_year_folders) == 1 else anchor.year
    year_conflict = len(explicit_year_folders) > 1 or (
        len(explicit_year_folders) == 1 and split_year != anchor.year
    )
    # The notebook's sample archive is week-anchored: 15_03_2015 is Sunday,
    # while MONDAY/hour 0 has TOWC 86400. Keep the anchor and weekday separate.
    observation_date = anchor + timedelta(days=WEEKDAYS[weekday])
    return {
        "anchor_date": anchor,
        "anchor_year": anchor.year,
        "split_year": split_year,
        "year_conflict": year_conflict,
        "weekday": weekday,
        "weekday_offset": WEEKDAYS[weekday],
        "observation_date": observation_date,
        "hour": hour,
        "folder": "/".join(parts[:irnss_idx + 3]),
    }


def index_dataset_archives(archives: list[tuple[str, bytes]]) -> tuple[dict, list[str]]:
    """
    Index only IRNSS SATB_L5/SATB_S pairs from ZIPs.
    Key = (archive_id, anchor_date_iso, weekday, hour), retaining archive identity
    so different weeks/archives cannot overwrite each other.
    """
    index: dict[tuple, dict[str, Any]] = {}
    issues: list[str] = []
    for archive_id, (_, archive_bytes) in enumerate(archives):
        try:
            zf = zipfile.ZipFile(io.BytesIO(archive_bytes))
        except zipfile.BadZipFile:
            issues.append(f"Archive {archive_id + 1}: invalid ZIP file.")
            continue
        by_folder: dict[str, dict[str, str]] = {}
        folder_meta: dict[str, dict[str, Any]] = {}
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".csv"):
                continue
            name = info.filename.replace("\\", "/")
            base = name.rsplit("/", 1)[-1].lower()
            if base not in ("satb_l5.csv", "satb_s.csv"):
                continue
            meta = _index_hour_path(name)
            if meta is None:
                issues.append(f"Could not interpret IRNSS date/weekday/hour path: {name}")
                continue
            folder = meta["folder"]
            folder_meta[folder] = meta
            band = "L5" if base == "satb_l5.csv" else "S"
            bucket = by_folder.setdefault(folder, {})
            if band in bucket:
                bucket[band] = "__DUPLICATE__"
            else:
                bucket[band] = name

        for folder, files in by_folder.items():
            meta = folder_meta[folder]
            key = (archive_id, meta["anchor_date"].isoformat(), meta["weekday"], meta["hour"])
            entry = {
                **meta,
                "archive_id": archive_id,
                "files": files,
                "ambiguous": any(v == "__DUPLICATE__" for v in files.values()) or meta.get("year_conflict", False),
            }
            if meta.get("year_conflict"):
                issues.append(
                    f"Year-folder conflict in {folder}: date folder year {meta['anchor_year']} "
                    f"does not agree with explicit 2015/2016 path folder(s). This hour is marked ambiguous."
                )
            if key in index:
                index[key]["ambiguous"] = True
                index[key]["duplicate_folder"] = True
            else:
                index[key] = entry
    return index, issues


def read_pair_from_archive(archives: list[tuple[str, bytes]], entry: dict[str, Any]) -> tuple[bytes, bytes]:
    files = entry["files"]
    if entry.get("ambiguous") or set(files) != {"L5", "S"}:
        raise ValueError("This hour is ambiguous or does not contain exactly one L5 and one S-band CSV.")
    archive_bytes = archives[entry["archive_id"]][1]
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        return zf.read(files["L5"]), zf.read(files["S"])


def _gps_time_metadata(
    l5_bytes: bytes,
    s_bytes: bytes,
    towc_values: np.ndarray,
    week_anchor_date: date | None = None,
) -> dict[str, Any]:
    """Read optional Week no metadata; resolve the 10-bit GPS week rollover using the folder anchor."""
    result: dict[str, Any] = {}
    try:
        l5_week = pd.read_csv(io.BytesIO(l5_bytes), usecols=["Week no"])["Week no"]
        s_week = pd.read_csv(io.BytesIO(s_bytes), usecols=["Week no"])["Week no"]
    except Exception:
        return result
    l5_week = pd.to_numeric(l5_week, errors="coerce")
    s_week = pd.to_numeric(s_week, errors="coerce")
    if l5_week.isna().any() or s_week.isna().any():
        result["gps_week_warning"] = "Week no contains missing or non-numeric values."
        return result
    if not np.array_equal(l5_week.to_numpy(), s_week.to_numpy()):
        result["gps_week_warning"] = "L5 and S-band Week no sequences do not match."
        return result
    unique_weeks = l5_week.unique()
    if len(unique_weeks) != 1:
        result["gps_week_warning"] = "More than one GPS week occurs inside this hourly file pair."
        return result
    week_raw = int(unique_weeks[0])
    # Receiver logs may store the 10-bit GPS week number (modulo 1024).
    # A date-folder anchor disambiguates the 19.6-year rollover.
    gps_epoch = datetime(1980, 1, 6)
    week = week_raw
    rollover_count = None
    if week_anchor_date is not None:
        expected_week = round((week_anchor_date - gps_epoch.date()).days / 7)
        rollover_count = round((expected_week - week_raw) / 1024)
        week = week_raw + 1024 * rollover_count
    first = gps_epoch + timedelta(weeks=week, seconds=float(towc_values[0]))
    last = gps_epoch + timedelta(weeks=week, seconds=float(towc_values[-1]))
    result.update({
        "gps_week_raw": week_raw,
        "gps_week": week,
        "gps_week_rollover_count": rollover_count,
        "gps_time_start": first.isoformat(sep=" "),
        "gps_time_end": last.isoformat(sep=" "),
        "gps_date_start": first.date().isoformat(),
    })
    return result


def inspect_and_preprocess_pair(
    l5_bytes: bytes,
    s_bytes: bytes,
    target_prn: int = TARGET_PRN_DEFAULT,
    week_anchor_date: date | None = None,
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None, pd.DataFrame | None]:
    """
    Validate raw pair and reproduce notebook process_single_hour() preprocessing.
    No row sorting, timestamp deduplication, interpolation of TOWC, or synthetic data.
    """
    report: dict[str, Any] = {
        "ok": False, "errors": [], "warnings": [], "rows_l5": None, "rows_s": None,
        "matched_rows": None, "windows": 0, "gaps": 0, "duplicates_l5": 0,
        "duplicates_s": 0, "first_towc": None, "last_towc": None,
        "header_layout": "standard",
    }
    pr_col = f"PR-{target_prn} (m)"
    lock_col = f"Lock Time-{target_prn} (s)"
    use_cols = ["TOWC", pr_col, lock_col]

    try:
        l5 = pd.read_csv(io.BytesIO(l5_bytes), usecols=use_cols)
        sb = pd.read_csv(io.BytesIO(s_bytes), usecols=use_cols)
    except Exception as exc:
        # This is deliberately not auto-repaired. The training notebook's usecols
        # parser also rejects files where a data row appears before the header.
        report["errors"].append(
            "CSV does not match the notebook's expected header format: " + str(exc)
        )
        return report, None, None, None

    report["rows_l5"], report["rows_s"] = len(l5), len(sb)
    for label, frame in (("L5", l5), ("S-band", sb)):
        for col in use_cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if frame["TOWC"].isna().any():
            report["errors"].append(f"{label}: TOWC contains missing/non-numeric values.")
        towc = frame["TOWC"]
        if towc.duplicated().any():
            count = int(towc.duplicated(keep=False).sum())
            report[f"duplicates_{'l5' if label == 'L5' else 's'}"] = count
            report["errors"].append(f"{label}: duplicate TOWC rows detected ({count} rows involved).")
        if not towc.isna().any() and not towc.is_monotonic_increasing:
            report["errors"].append(f"{label}: TOWC is out of order. No sorting was applied.")
        for col in (pr_col, lock_col):
            if frame[col].notna().sum() == 0:
                report["errors"].append(f"{label}: {col} contains no numeric observations.")
            elif frame[col].isna().any():
                report["warnings"].append(
                    f"{label}: {col} contains {int(frame[col].isna().sum())} blank/non-numeric values; "
                    "the notebook preprocessing handles these through its original lock/interpolation steps."
                )

    if report["errors"]:
        return report, None, None, None

    l5_t = l5["TOWC"].to_numpy(dtype=np.float64)
    s_t = sb["TOWC"].to_numpy(dtype=np.float64)
    if not np.array_equal(l5_t, s_t):
        report["errors"].append("L5 and S-band TOWC do not match row-for-row; no merge-based row loss is allowed.")
        return report, None, None, None

    report["matched_rows"] = len(l5_t)
    if len(l5_t):
        report.update(_gps_time_metadata(l5_bytes, s_bytes, l5_t, week_anchor_date))
        report["first_towc"] = float(l5_t[0])
        report["last_towc"] = float(l5_t[-1])
        diffs = np.diff(l5_t)
        report["gaps"] = int(np.sum(diffs > 1))
        if report["gaps"]:
            report["warnings"].append(
                f"{report['gaps']} forward TOWC gap(s) detected. Since the model assumes 1 Hz epochs, inference is blocked."
            )
            report["errors"].append("TOWC is not contiguous at one-second cadence.")
        if len(l5_t) < WINDOW_LEN:
            report["errors"].append(f"Only {len(l5_t)} aligned rows; at least {WINDOW_LEN} are required.")

    if report["errors"]:
        return report, None, None, None

    # This block follows notebook cell 8 / process_single_hour exactly.
    df = pd.merge(l5, sb, on="TOWC", suffixes=("_L5", "_S"))
    if len(df) < WINDOW_LEN:
        report["errors"].append("Fewer than 60 merged epochs.")
        return report, None, None, None

    lock_l5 = df[f"{lock_col}_L5"].fillna(0)
    lock_s = df[f"{lock_col}_S"].fillna(0)
    lock_mask = (lock_l5 >= LOCK_THRESHOLD) & (lock_s >= LOCK_THRESHOLD)
    pr_l5 = df[f"{pr_col}_L5"]
    pr_s = df[f"{pr_col}_S"]
    pr_diff = (pr_l5 - pr_s).where(lock_mask, np.nan)

    step_diff = pr_diff.diff().abs()
    pr_diff_clean = pr_diff.mask(step_diff > CYCLE_SLIP_THRESHOLD_M).interpolate(method="linear").bfill().ffill()
    if pr_diff_clean.isna().all() or pr_diff_clean.std() == 0:
        report["errors"].append("Preprocessed pseudorange difference is empty or constant, as rejected by the notebook.")
        return report, None, None, None

    stec = (pr_diff_clean / DISPERSION_FACTOR) / 1e16
    rolling_mu = stec.rolling(window=ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS).mean().bfill().ffill()
    rolling_sigma = stec.rolling(window=ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS).std().bfill().ffill()
    delta_stec = stec - rolling_mu
    scaled_signal = delta_stec / (rolling_sigma + 1e-4)
    signal_diff = scaled_signal.diff().fillna(0.0)

    sig_arr = scaled_signal.to_numpy(dtype=np.float32)
    diff_arr = signal_diff.to_numpy(dtype=np.float32)
    starts = np.arange(0, len(sig_arr) - WINDOW_LEN, STRIDE)
    windows, start_towcs = [], []
    for start in starts:
        w_sig = sig_arr[start:start + WINDOW_LEN]
        w_diff = diff_arr[start:start + WINDOW_LEN]
        if np.isnan(w_sig).any() or np.isnan(w_diff).any():
            continue
        windows.append(np.column_stack([w_sig, w_diff]))
        start_towcs.append(float(df["TOWC"].iloc[start]))
    if not windows:
        report["errors"].append("No complete finite 60-sample windows remain after the notebook's preprocessing.")
        return report, None, None, None

    report["windows"] = len(windows)
    report["ok"] = True
    report["first_towc"] = float(df["TOWC"].iloc[0])
    report["last_towc"] = float(df["TOWC"].iloc[-1])
    window_array = np.asarray(windows, dtype=np.float32)
    start_array = np.asarray(start_towcs, dtype=np.float64)
    prepared = pd.DataFrame({
        "window_start_towc": start_array,
        "window_end_towc": start_array + WINDOW_LEN - 1,
    })
    return report, window_array, start_array, prepared


def infer_windows(model: StableGatedDeltaNet, windows: np.ndarray, batch_size: int = 128) -> np.ndarray:
    """Return actual sigmoid probabilities from the trained GatedDeltaNet."""
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.as_tensor(windows[start:start + batch_size], dtype=torch.float32)
            logits = model(batch)
            probs = torch.sigmoid(logits).squeeze(-1)
            outputs.append(probs.cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty((0,), dtype=np.float32)
