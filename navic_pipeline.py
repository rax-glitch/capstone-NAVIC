from __future__ import annotations

import io
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

F_L5 = 1176.45e6
F_S = 2492.028e6
DISPERSION_FACTOR = 40.3 * ((1.0 / F_L5**2) - (1.0 / F_S**2))
TARGET_PRN = 2
WINDOW_LEN = 60
STRIDE = 15
ROLLING_WINDOW = 900
ROLLING_MIN_PERIODS = 60
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)


def read_csv_upload(uploaded_file) -> pd.DataFrame:
    """Read a CSV without silently promoting a data row to the header."""
    raw = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file
    if isinstance(raw, (str, Path)):
        df = pd.read_csv(raw)
    else:
        df = pd.read_csv(io.BytesIO(raw))
    # The notebook uses normal header-row CSVs. A repeated header inside the data is not repaired.
    df.columns = [str(c).strip() for c in df.columns]
    if "Unnamed: 125" in df.columns and df["Unnamed: 125"].isna().all():
        df = df.drop(columns=["Unnamed: 125"])
    required = ["TOWC", "Week no", f"PR-{TARGET_PRN} (m)", f"Lock Time-{TARGET_PRN} (s)"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[required].isna().any().any():
        bad = {c: int(df[c].isna().sum()) for c in required if df[c].isna().any()}
        raise ValueError(f"Non-numeric or missing values in required columns: {bad}")
    return df


def resolve_gps_week(week_value: float, towc: float, era_start=2015, era_end=2016) -> int:
    """Resolve a 10-bit GPS week number using the project's known 2015/2016 era."""
    week = int(week_value)
    # The supplied receiver field is 10-bit. If it already contains a full week, retain it.
    if week >= 1024:
        return week
    min_dt = datetime(era_start, 1, 1, tzinfo=timezone.utc)
    max_dt = datetime(era_end + 1, 1, 1, tzinfo=timezone.utc)
    min_week = int((min_dt - GPS_EPOCH).total_seconds() // 604800) - 1
    max_week = int((max_dt - GPS_EPOCH).total_seconds() // 604800) + 1
    candidates = [week + 1024 * k for k in range(0, 8) if min_week <= week + 1024 * k <= max_week]
    if len(candidates) != 1:
        raise ValueError(f"Cannot uniquely resolve 10-bit GPS week {week} in {era_start}-{era_end}; candidates={candidates}")
    return candidates[0]


def timestamp_summary(df_l5: pd.DataFrame, df_s: pd.DataFrame) -> dict:
    tow_l5 = df_l5["TOWC"].to_numpy(dtype=np.int64)
    tow_s = df_s["TOWC"].to_numpy(dtype=np.int64)
    if len(tow_l5) == 0 or len(tow_s) == 0:
        raise ValueError("One or both files contain no measurement rows.")
    if pd.Series(tow_l5).duplicated().any() or pd.Series(tow_s).duplicated().any():
        raise ValueError("Duplicate TOWC values detected. Resolve duplicates in the source files; none were removed.")
    if np.any(np.diff(tow_l5) <= 0) or np.any(np.diff(tow_s) <= 0):
        raise ValueError("TOWC is not strictly increasing in both files. Files were not reordered.")
    if not np.array_equal(tow_l5, tow_s):
        only_l5 = np.setdiff1d(tow_l5, tow_s)
        only_s = np.setdiff1d(tow_s, tow_l5)
        raise ValueError(f"L5/S TOWC sequences do not match (L5-only={len(only_l5)}, S-only={len(only_s)}). No rows were discarded.")
    weeks = np.concatenate([df_l5["Week no"].to_numpy(), df_s["Week no"].to_numpy()])
    if not np.all(weeks == weeks[0]):
        raise ValueError("Week no changes within the uploaded pair; automatic date inference is ambiguous.")
    tow0 = int(tow_l5[0])
    full_week = resolve_gps_week(float(weeks[0]), tow0)
    start = GPS_EPOCH + timedelta(weeks=full_week, seconds=tow0)
    end = GPS_EPOCH + timedelta(weeks=full_week, seconds=int(tow_l5[-1]))
    return {
        "rows": len(tow_l5), "week_raw": int(weeks[0]), "week_full": full_week,
        "tow_start": tow0, "tow_end": int(tow_l5[-1]),
        "start_gps": start, "end_gps": end,
        "sample_seconds": np.diff(tow_l5),
        "missing_epochs": int(max(0, int(tow_l5[-1] - tow_l5[0] + 1) - len(tow_l5))),
        "hour_of_day": int((tow0 % 86400) // 3600),
        "gps_weekday_index": int((tow0 % 604800) // 86400),
    }


class StableGatedDeltaBlock(nn.Module):
    def __init__(self, d_in=2, d_state=16):
        super().__init__()
        self.d_state = d_state
        self.q_proj = nn.Linear(d_in, d_state)
        self.k_proj = nn.Linear(d_in, d_state)
        self.v_proj = nn.Linear(d_in, d_state)
        self.gate_alpha = nn.Linear(d_in, d_state)
        self.gate_beta = nn.Linear(d_in, 1)
        self.out_proj = nn.Linear(d_state, d_state)
        self.norm = nn.LayerNorm(d_state)

    def forward(self, x):
        b, seq_len, _ = x.shape
        state = torch.zeros(b, self.d_state, self.d_state, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(seq_len):
            xt = x[:, t, :]
            k = F.normalize(self.k_proj(xt), p=2, dim=-1)
            q = F.normalize(self.q_proj(xt), p=2, dim=-1)
            v = self.v_proj(xt)
            alpha = torch.sigmoid(self.gate_alpha(xt)).unsqueeze(-1)
            beta = torch.sigmoid(self.gate_beta(xt)).unsqueeze(-1)
            retrieved = torch.bmm(state, k.unsqueeze(-1))
            err = v.unsqueeze(-1) - retrieved
            update = beta * torch.bmm(err, k.unsqueeze(1))
            state = alpha * state + update
            outputs.append(torch.bmm(state, q.unsqueeze(-1)).squeeze(-1))
        hidden = torch.stack(outputs, dim=1)
        return self.norm(self.out_proj(hidden))


class StableGatedDeltaNet(nn.Module):
    def __init__(self, d_in=2, d_state=16):
        super().__init__()
        self.ssm = StableGatedDeltaBlock(d_in, d_state)
        self.head = nn.Sequential(nn.Linear(d_state, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.head(torch.mean(self.ssm(x), dim=1))


def load_model(weight_path: str | Path) -> StableGatedDeltaNet:
    # torch.save(state_dict, path) uses a ZIP container internally; load it directly.
    model = StableGatedDeltaNet()
    state = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def preprocess_hour(df_l5: pd.DataFrame, df_s: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Notebook-faithful process_single_hour preprocessing; independently per uploaded hour."""
    # Validate exact sequence first. Never merge/sort/drop duplicates to conceal ambiguity.
    timestamp_summary(df_l5, df_s)
    pr_col = f"PR-{TARGET_PRN} (m)"
    lock_col = f"Lock Time-{TARGET_PRN} (s)"
    lock_mask = (df_l5[lock_col] >= 30) & (df_s[lock_col] >= 30)
    pr_diff = (df_l5[pr_col] - df_s[pr_col]).where(lock_mask, np.nan)
    step_diff = pr_diff.diff().abs()
    pr_diff_clean = pr_diff.mask(step_diff > 50).interpolate(method="linear").bfill().ffill()
    if pr_diff_clean.isna().all() or pr_diff_clean.std() == 0:
        raise ValueError("Cleaned dual-frequency pseudorange difference is empty or constant; no inference performed.")
    stec = (pr_diff_clean / DISPERSION_FACTOR) / 1e16
    rolling_mu = stec.rolling(window=ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS).mean().bfill().ffill()
    rolling_sigma = stec.rolling(window=ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS).std().bfill().ffill()
    delta_stec = stec - rolling_mu
    scaled_signal = delta_stec / (rolling_sigma + 1e-4)
    signal_diff = scaled_signal.diff().fillna(0.0)
    tensor_rows = np.column_stack([scaled_signal.to_numpy(), signal_diff.to_numpy()]).astype(np.float32)
    if not np.isfinite(tensor_rows).all():
        raise ValueError("Preprocessing produced non-finite model inputs; inference stopped.")
    return pd.DataFrame({"TOWC": df_l5["TOWC"].astype(int), "sTEC_raw": stec, "scaled_delta_sTEC": scaled_signal}), tensor_rows


def infer_hour(df_l5: pd.DataFrame, df_s: pd.DataFrame, model: nn.Module) -> tuple[pd.DataFrame, dict]:
    frame, features = preprocess_hour(df_l5, df_s)
    if len(features) <= WINDOW_LEN:
        raise ValueError(f"This upload has {len(features)} rows; the notebook requires more than {WINDOW_LEN} rows to form windows.")
    windows = [features[start:start + WINDOW_LEN] for start in range(0, len(features) - WINDOW_LEN, STRIDE)]
    x = torch.tensor(np.stack(windows), dtype=torch.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(x)).squeeze(-1).cpu().numpy()
    results = pd.DataFrame({
        "window_index": np.arange(len(probs)),
        "start_towc": [int(frame.iloc[i * STRIDE]["TOWC"]) for i in range(len(probs))],
        "end_towc": [int(frame.iloc[i * STRIDE + WINDOW_LEN - 1]["TOWC"]) for i in range(len(probs))],
        "probability": probs,
        "prediction": (probs >= 0.5).astype(int),
    })
    summary = {
        "windows": len(probs), "anomaly_windows": int((probs >= 0.5).sum()),
        "max_probability": float(np.max(probs)), "mean_probability": float(np.mean(probs)),
        "threshold": 0.5, "input_shape": list(x.shape),
    }
    return results, summary
