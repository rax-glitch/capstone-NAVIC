from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
F_L5 = 1176.45e6
F_S = 2492.028e6
DISPERSION_FACTOR = 40.3 * ((1.0 / F_L5**2) - (1.0 / F_S**2))
TARGET_PRN = 2                 # slot/PRN the model weights were trained on
DEFAULT_CHANNEL = TARGET_PRN
N_CHANNELS = 11
WINDOW_LEN = 60
STRIDE = 15
ROLLING_WINDOW = 900
ROLLING_MIN_PERIODS = 60
PROB_THRESHOLD = 0.5
LOCK_MIN_S = 30
SLIP_JUMP_M = 50.0
S4_WINDOW = 60
S4_MIN_PERIODS = 45

# IRNSS System Time (IRNSST): week 0 starts 22 Aug 1999 00:00 (= GPS week 1024).
# Naive datetimes in this module are on the IRNSST scale, NOT UTC.
IRNSS_EPOCH = datetime(1999, 8, 22)
IRNSS_WEEK_ROLLOVER = 1024
# (UTC date the offset takes effect, IRNSST - UTC in seconds), newest first.
# IRNSST has no leap seconds. Add a row if a new leap second is announced.
LEAP_TABLE = [
    (datetime(2017, 1, 1), 18),
    (datetime(2015, 7, 1), 17),
    (datetime(2012, 7, 1), 16),
    (datetime(2009, 1, 1), 15),
    (datetime(2006, 1, 1), 14),
    (datetime(1999, 1, 1), 13),
]
IST_OFFSET_S = 5.5 * 3600


# ----------------------------------------------------------------------------
# CSV reading and column handling
# ----------------------------------------------------------------------------
def _norm(col) -> str:
    """Collapse tabs/newlines/repeated spaces, e.g. 'Elevation \\t\\t-2 (deg)' -> 'Elevation -2 (deg)'."""
    return re.sub(r"\s+", " ", str(col)).strip()


_CANON = {
    "PRN": "prn", "CHANNO": "chan", "CHANNELTRACKINGSTATUS": "track",
    "DOPPLER": "doppler", "CNO": "cn0", "CN0": "cn0", "AZIMUTH": "az",
    "ELEVATION": "el", "PR": "pr", "DR": "dr", "REJECTCODE": "reject",
    "LOCKTIME": "lock",
}


def channel_columns(df: pd.DataFrame, channel: int) -> dict[str, str]:
    """Map canonical names (prn, cn0, el, ...) to the real column names of one receiver channel slot."""
    out: dict[str, str] = {}
    for col in df.columns:
        m = re.match(r"^(.*?)\s*-\s*(\d+)\b", col)
        if not m or int(m.group(2)) != channel:
            continue
        key = _CANON.get(re.sub(r"[^A-Z0-9]", "", m.group(1).upper()))
        if key and key not in out:
            out[key] = col
    return out


def read_csv_upload(uploaded_file, channel: int = DEFAULT_CHANNEL) -> pd.DataFrame:
    """Read a CSV without silently promoting a data row to the header."""
    if not 1 <= channel <= N_CHANNELS:
        raise ValueError(f"Channel slot must be 1-{N_CHANNELS}.")
    raw = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file
    df = pd.read_csv(raw) if isinstance(raw, (str, Path)) else pd.read_csv(io.BytesIO(raw))
    df.columns = [_norm(c) for c in df.columns]
    empty_unnamed = [c for c in df.columns if c.startswith("Unnamed") and df[c].isna().all()]
    df = df.drop(columns=empty_unnamed)
    required = ["TOWC", "Week no", f"PR-{channel} (m)", f"Lock Time-{channel} (s)"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[required].isna().any().any():
        bad = {c: int(df[c].isna().sum()) for c in required if df[c].isna().any()}
        raise ValueError(f"Non-numeric or missing values in required columns: {bad}")
    return df


def channel_prn_report(df_l5: pd.DataFrame, df_s: pd.DataFrame, channel: int) -> dict:
    """Which PRN(s) does this receiver channel slot actually carry in each file?"""
    found = {}
    for tag, df in (("l5", df_l5), ("s", df_s)):
        col = channel_columns(df, channel).get("prn")
        vals = pd.to_numeric(df[col], errors="coerce").dropna().astype(int).unique().tolist() if col else []
        found[tag] = sorted(vals)
    single = found["l5"] == found["s"] and len(found["l5"]) == 1
    return {"l5": found["l5"], "s": found["s"], "single_prn": single, "prn": found["l5"][0] if single else None}


# ----------------------------------------------------------------------------
# IRNSS time
# ----------------------------------------------------------------------------
def irnsst_minus_utc(t: datetime) -> int:
    """IRNSST - UTC in whole seconds (+-1 s uncertainty on the day of a leap second)."""
    for eff_utc, offset in LEAP_TABLE:
        if t - timedelta(seconds=offset) >= eff_utc:
            return offset
    raise ValueError("IRNSST-UTC offset is only tabulated from 1999 onward.")


def resolve_irnss_week(week_value: float, era_start: int = 2015, era_end: int = 2016) -> int:
    """Resolve the receiver's 10-bit IRNSS week using the known campaign years."""
    week = int(week_value)
    if week >= IRNSS_WEEK_ROLLOVER:  # already a full week count
        return week
    lo = int((datetime(era_start, 1, 1) - IRNSS_EPOCH).total_seconds() // 604800) - 1
    hi = int((datetime(era_end + 1, 1, 1) - IRNSS_EPOCH).total_seconds() // 604800) + 1
    candidates = [week + IRNSS_WEEK_ROLLOVER * k for k in range(8) if lo <= week + IRNSS_WEEK_ROLLOVER * k <= hi]
    if len(candidates) != 1:
        raise ValueError(f"Cannot uniquely resolve IRNSS week {week} within {era_start}-{era_end}; candidates={candidates}")
    return candidates[0]


def validate_pair(df_l5: pd.DataFrame, df_s: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Strict TOWC checks. Never sorts, merges or drops rows to hide a problem."""
    tow_l5 = df_l5["TOWC"].to_numpy(dtype=np.int64)
    tow_s = df_s["TOWC"].to_numpy(dtype=np.int64)
    if len(tow_l5) == 0 or len(tow_s) == 0:
        raise ValueError("One or both files contain no measurement rows.")
    if pd.Series(tow_l5).duplicated().any() or pd.Series(tow_s).duplicated().any():
        raise ValueError("Duplicate TOWC values detected. Resolve duplicates in the source files; none were removed.")
    if np.any(np.diff(tow_l5) <= 0) or np.any(np.diff(tow_s) <= 0):
        raise ValueError("TOWC is not strictly increasing in both files. Files were not reordered.")
    if not np.array_equal(tow_l5, tow_s):
        only_l5, only_s = np.setdiff1d(tow_l5, tow_s), np.setdiff1d(tow_s, tow_l5)
        raise ValueError(f"L5/S TOWC sequences do not match (L5-only={len(only_l5)}, S-only={len(only_s)}). No rows were discarded.")
    weeks = np.concatenate([df_l5["Week no"].to_numpy(), df_s["Week no"].to_numpy()])
    if not np.all(weeks == weeks[0]):
        raise ValueError("Week no changes within the uploaded pair; automatic date inference is ambiguous.")
    return tow_l5, weeks


def timestamp_summary(df_l5: pd.DataFrame, df_s: pd.DataFrame, era_start: int = 2015, era_end: int = 2016) -> dict:
    tow, weeks = validate_pair(df_l5, df_s)
    week_raw = int(weeks[0])
    irnss_week = resolve_irnss_week(week_raw, era_start, era_end)
    tow0, tow1 = int(tow[0]), int(tow[-1])
    base = IRNSS_EPOCH + timedelta(weeks=irnss_week)
    start, end = base + timedelta(seconds=tow0), base + timedelta(seconds=tow1)
    leap = irnsst_minus_utc(start)
    return {
        "rows": len(tow), "week_raw": week_raw, "irnss_week": irnss_week,
        "gps_week": irnss_week + IRNSS_WEEK_ROLLOVER,  # reference only: same instant on the GPS week count
        "tow_start": tow0, "tow_end": tow1,
        "start_irnsst": start, "end_irnsst": end,
        "irnsst_minus_utc_s": leap,
        "start_utc": start - timedelta(seconds=leap), "end_utc": end - timedelta(seconds=leap),
        "missing_epochs": int(max(0, tow1 - tow0 + 1 - len(tow))),
        "hour_of_day": int((tow0 % 86400) // 3600),
        "weekday_index": int((tow0 % 604800) // 86400),
    }


def display_shift_seconds(meta: dict, scale: str) -> int:
    """Seconds to add to IRNSST to show the chosen scale: 'IRNSST', 'UTC' or 'IST'."""
    leap = meta["irnsst_minus_utc_s"]
    return {"IRNSST": 0, "UTC": -leap, "IST": int(-leap + IST_OFFSET_S)}[scale]


# ----------------------------------------------------------------------------
# Gated DeltaNet (unchanged from the notebook)
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# sTEC preprocessing (notebook-faithful) and model inference
# ----------------------------------------------------------------------------
def preprocess_hour(df_l5: pd.DataFrame, df_s: pd.DataFrame, channel: int = DEFAULT_CHANNEL) -> tuple[pd.DataFrame, np.ndarray]:
    """Notebook process_single_hour preprocessing, independent per uploaded hour."""
    validate_pair(df_l5, df_s)
    pr_col, lock_col = f"PR-{channel} (m)", f"Lock Time-{channel} (s)"
    lock_mask = (df_l5[lock_col] >= LOCK_MIN_S) & (df_s[lock_col] >= LOCK_MIN_S)
    pr_diff_raw = df_l5[pr_col] - df_s[pr_col]
    pr_diff = pr_diff_raw.where(lock_mask, np.nan)
    step_diff = pr_diff.diff().abs()
    slip = (step_diff > SLIP_JUMP_M).fillna(False)
    pr_diff_clean = pr_diff.mask(step_diff > SLIP_JUMP_M).interpolate(method="linear").bfill().ffill()
    if pr_diff_clean.isna().all() or pr_diff_clean.std() == 0:
        raise ValueError("Cleaned dual-frequency pseudorange difference is empty or constant; no inference performed.")
    stec = (pr_diff_clean / DISPERSION_FACTOR) / 1e16  # TECU, relative (includes DCBs)
    rolling_mu = stec.rolling(window=ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS).mean().bfill().ffill()
    rolling_sigma = stec.rolling(window=ROLLING_WINDOW, min_periods=ROLLING_MIN_PERIODS).std().bfill().ffill()
    delta_stec = stec - rolling_mu
    scaled_signal = delta_stec / (rolling_sigma + 1e-4)
    signal_diff = scaled_signal.diff().fillna(0.0)
    features = np.column_stack([scaled_signal.to_numpy(), signal_diff.to_numpy()]).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Preprocessing produced non-finite model inputs; inference stopped.")
    frame = pd.DataFrame({
        "TOWC": df_l5["TOWC"].astype(int).to_numpy(),
        "pr_diff_raw": pr_diff_raw.to_numpy(), "pr_diff_clean": pr_diff_clean.to_numpy(),
        "lock_ok": lock_mask.to_numpy(), "slip": slip.to_numpy(),
        "sTEC": stec.to_numpy(), "sTEC_background": rolling_mu.to_numpy(),
        "delta_sTEC": delta_stec.to_numpy(), "scaled_delta_sTEC": scaled_signal.to_numpy(),
    })
    return frame, features


def _score_windows(features: np.ndarray, frame: pd.DataFrame, model: nn.Module) -> tuple[pd.DataFrame, dict]:
    if len(features) <= WINDOW_LEN:
        raise ValueError(f"This upload has {len(features)} rows; the notebook requires more than {WINDOW_LEN} rows to form windows.")
    starts = np.arange(0, len(features) - WINDOW_LEN, STRIDE)  # notebook loop: excludes a window starting at n-60
    x = torch.tensor(np.stack([features[s:s + WINDOW_LEN] for s in starts]), dtype=torch.float32)
    with torch.no_grad():
        logits = model(x).squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy()
        logits = logits.cpu().numpy()
    towc = frame["TOWC"].to_numpy()
    results = pd.DataFrame({
        "window_index": np.arange(len(probs)),
        "start_towc": towc[starts], "end_towc": towc[starts + WINDOW_LEN - 1],
        "logit": logits, "probability": probs,
        "prediction": (probs >= PROB_THRESHOLD).astype(int),
    })
    summary = {
        "windows": len(probs), "anomaly_windows": int((probs >= PROB_THRESHOLD).sum()),
        "max_probability": float(np.max(probs)), "mean_probability": float(np.mean(probs)),
        "threshold": PROB_THRESHOLD, "input_shape": list(x.shape),
    }
    return results, summary


def infer_hour(df_l5: pd.DataFrame, df_s: pd.DataFrame, model: nn.Module, channel: int = DEFAULT_CHANNEL) -> tuple[pd.DataFrame, dict]:
    frame, features = preprocess_hour(df_l5, df_s, channel)
    return _score_windows(features, frame, model)


# ----------------------------------------------------------------------------
# Receiver parameters (C/N0, S4 proxy, geometry, tracking, ranging)
# ----------------------------------------------------------------------------
def s4_proxy(cn0_dbhz: pd.Series, window: int = S4_WINDOW, min_periods: int = S4_MIN_PERIODS) -> pd.Series:
    """Amplitude-scintillation proxy from 1 Hz C/N0: std(SI)/mean(SI) over a centred window, SI = 10^(C/N0/10).

    Not a true 50 Hz S4: 1 Hz receiver-averaged C/N0 smooths fast fading, so it underestimates S4.
    No ambient-noise correction is applied.
    """
    si = 10 ** (cn0_dbhz.where(cn0_dbhz > 0) / 10.0)
    mean = si.rolling(window, min_periods=min_periods, center=True).mean()
    std = si.rolling(window, min_periods=min_periods, center=True).std(ddof=0)
    return std / mean


def _channel_frame(df: pd.DataFrame, channel: int) -> pd.DataFrame:
    out = pd.DataFrame({"TOWC": df["TOWC"].astype(int).to_numpy()})
    for key, col in channel_columns(df, channel).items():
        out[key] = pd.to_numeric(df[col], errors="coerce").to_numpy()
    return out


def compute_parameters(df_l5: pd.DataFrame, df_s: pd.DataFrame, channel: int = DEFAULT_CHANNEL) -> pd.DataFrame:
    a, b = _channel_frame(df_l5, channel), _channel_frame(df_s, channel)
    p = pd.DataFrame({"TOWC": a["TOWC"]})
    for tag, src in (("l5", a), ("s", b)):
        for key in ("prn", "track", "doppler", "cn0", "pr", "dr", "reject", "lock"):
            if key in src:
                p[f"{key}_{tag}"] = src[key]
        for key in ("pr", "dr"):  # relative to first valid value; absolute values are ~1e7 m and unreadable
            if key in src and src[key].notna().any():
                p[f"{key}_rel_{tag}"] = src[key] - src[key].dropna().iloc[0]
        if "cn0" in src:
            p[f"s4_{tag}"] = s4_proxy(src["cn0"])
    for key in ("el", "az"):  # geometry from the L5 file
        if key in a:
            p[key] = a[key]
    return p


def analyse_hour(df_l5: pd.DataFrame, df_s: pd.DataFrame, model: nn.Module, channel: int = DEFAULT_CHANNEL) -> dict:
    """Full per-hour analysis: predictions, summary and a 1 Hz epoch table (sTEC + receiver parameters)."""
    frame, features = preprocess_hour(df_l5, df_s, channel)
    predictions, summary = _score_windows(features, frame, model)
    params = compute_parameters(df_l5, df_s, channel)
    epochs = pd.concat([frame, params.drop(columns=["TOWC"])], axis=1)
    return {"predictions": predictions, "summary": summary, "epochs": epochs}


# ----------------------------------------------------------------------------
# Rule-based state evaluation ("Evaluating State" block of the flowchart)
# ----------------------------------------------------------------------------
STATE_NAMES = ["Quiet", "Disturbed", "Severe"]
# (moderate, severe). Placeholders: calibrate against your own quiet-day statistics.
DEFAULT_STATE_THRESHOLDS = {"ml_fraction": (0.10, 0.40), "dstec_tecu": (3.0, 6.0), "s4": (0.30, 0.60)}


def _level(value, pair) -> int | None:
    if value is None or not np.isfinite(value):
        return None
    return 2 if value >= pair[1] else 1 if value >= pair[0] else 0


def evaluate_state(summary: dict, epochs: pd.DataFrame, thresholds: dict | None = None, spike_sigma: float = 2.5,
                   min_run: int = 5) -> dict:
    th = {**DEFAULT_STATE_THRESHOLDS, **(thresholds or {})}
    rows = [
        ("Model-positive window fraction", summary["anomaly_windows"] / max(summary["windows"], 1), th["ml_fraction"]),
        # Sustained peak: the largest |ΔsTEC| that holds for at least min_run consecutive epochs,
        # so one outlier epoch cannot set the state on its own.
        (f"Peak |ΔsTEC| sustained ≥ {min_run} s (TECU)",
         float(epochs["delta_sTEC"].abs().rolling(max(int(min_run), 1)).min().max()), th["dstec_tecu"]),
    ]
    for tag, name in (("l5", "L5"), ("s", "S")):
        if f"s4_{tag}" in epochs and epochs[f"s4_{tag}"].notna().any():
            rows.append((f"Peak S4 proxy, {name}", float(epochs[f"s4_{tag}"].max()), th["s4"]))
    table = pd.DataFrame([{
        "Criterion": name, "Value": round(val, 3), "Disturbed ≥": pair[0], "Severe ≥": pair[1],
        "Level": STATE_NAMES[_level(val, pair)] if _level(val, pair) is not None else "n/a",
    } for name, val, pair in rows])
    levels = [_level(val, pair) for _, val, pair in rows]
    top = max([lv for lv in levels if lv is not None], default=0)
    spikes = int((epochs["scaled_delta_sTEC"].abs() >= spike_sigma).sum())
    return {"level": top, "state": STATE_NAMES[top], "criteria": table, "spike_epochs": spikes, "spike_sigma": spike_sigma}


# ----------------------------------------------------------------------------
# Zip of hourly folders: <zip>/<any folder name>/SATB_L5.csv + SATB_S.csv
# ----------------------------------------------------------------------------
MAX_HOURS = 24
MAX_MEMBER_BYTES = 60 * 1024 * 1024
MAX_TOTAL_BYTES = 800 * 1024 * 1024
_SATB = re.compile(r"^SATB_(L5|S)\.csv$", re.IGNORECASE)


def _natural_key(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def find_hour_pairs(zf: zipfile.ZipFile) -> dict[str, dict[str, str]]:
    """Group SATB_L5/SATB_S members by their parent folder. Every other file in the zip is ignored."""
    groups: dict[str, dict[str, str]] = {}
    total = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        parts = info.filename.replace("\\", "/").split("/")
        if "__MACOSX" in parts or parts[-1].startswith("."):
            continue
        m = _SATB.match(parts[-1])
        if not m:
            continue
        if info.file_size > MAX_MEMBER_BYTES:
            raise ValueError(f"{info.filename} is larger than {MAX_MEMBER_BYTES // 2**20} MB uncompressed.")
        total += info.file_size
        folder = "/".join(parts[:-1]) or "(zip root)"
        groups.setdefault(folder, {})["l5" if m.group(1).upper() == "L5" else "s"] = info.filename
    if total > MAX_TOTAL_BYTES:
        raise ValueError(f"The SATB files total {total // 2**20} MB uncompressed; the limit is {MAX_TOTAL_BYTES // 2**20} MB.")
    return groups


def list_zip_hours(data: bytes) -> list[str]:
    """Folder names that contain at least one SATB file, in natural order."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            return sorted(find_hour_pairs(zf), key=_natural_key)
    except zipfile.BadZipFile as exc:
        raise ValueError("This file is not a valid zip archive.") from exc


def process_zip(data: bytes, model: nn.Module, channel: int = DEFAULT_CHANNEL,
                era_start: int = 2015, era_end: int = 2016, progress=None) -> tuple[dict, list[dict]]:
    """Process every hour folder in the zip. A bad hour is skipped with a reason; the others still run.

    Hours are identified by week + TOWC inside the files, never by folder name.
    Returns (results keyed by hour/slot, skipped list of {folder, reason, start?, end?}).
    """
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ValueError("This file is not a valid zip archive.") from exc
    results: dict = {}
    skipped: list[dict] = []
    with zf:
        groups = find_hour_pairs(zf)
        if not groups:
            raise ValueError("No SATB_L5.csv / SATB_S.csv files were found in the zip.")
        if len(groups) > MAX_HOURS:
            raise ValueError(f"The zip has {len(groups)} hour folders; the maximum is {MAX_HOURS} per upload.")
        folders = sorted(groups, key=_natural_key)
        seen: dict[str, str] = {}
        for i, folder in enumerate(folders):
            if progress:
                progress(i, len(folders), folder)
            g, info = groups[folder], {"folder": folder}
            try:
                if "l5" not in g or "s" not in g:
                    raise ValueError("missing " + ("SATB_S.csv" if "l5" in g else "SATB_L5.csv"))
                l5 = read_csv_upload(zf.read(g["l5"]), channel)
                s = read_csv_upload(zf.read(g["s"]), channel)
                meta = timestamp_summary(l5, s, era_start, era_end)
                info.update(start=meta["start_irnsst"], end=meta["end_irnsst"])
                if meta["missing_epochs"]:
                    raise ValueError(f"{meta['missing_epochs']} missing epochs inside the TOWC span; no inference across gaps")
                key = f"{meta['irnss_week']}:{meta['tow_start']}:{meta['tow_end']}:slot{channel}"
                if key in seen:
                    raise ValueError(f"same hour and slot as folder '{seen[key]}'")
                prn = channel_prn_report(l5, s, channel)
                results[key] = {
                    "meta": meta, "channel": channel, "prn": prn["prn"], "folder": folder,
                    "l5_name": g["l5"], "s_name": g["s"], **analyse_hour(l5, s, model, channel),
                }
                seen[key] = folder
            except Exception as exc:  # one bad hour must not stop the rest
                skipped.append({**info, "reason": str(exc)})
        if progress:
            progress(len(folders), len(folders), "")
    return results, skipped


# ----------------------------------------------------------------------------
# Calibrating the state thresholds from hours the user knows were quiet
# ----------------------------------------------------------------------------
def hour_metrics(summary: dict, epochs: pd.DataFrame, min_run: int = 5) -> dict:
    """The three quantities the state rule compares with thresholds, for one hour."""
    s4_peaks = [float(epochs[c].max()) for c in ("s4_l5", "s4_s") if c in epochs and epochs[c].notna().any()]
    return {
        "ml_fraction": summary["anomaly_windows"] / max(summary["windows"], 1),
        "dstec_tecu": float(epochs["delta_sTEC"].abs().rolling(max(int(min_run), 1)).min().max()),
        "s4": max(s4_peaks) if s4_peaks else float("nan"),  # larger of the L5 and S hourly peaks
    }


def calibrate_thresholds(hours: list[dict], min_run: int = 5, p_disturbed: float = 95.0, p_severe: float = 99.0) -> dict:
    """Thresholds from per-hour metrics of quiet hours: Disturbed = p_disturbed percentile, Severe = p_severe percentile.

    `hours` are processed-hour results (each with 'summary' and 'epochs'). Returns thresholds in the same
    shape as DEFAULT_STATE_THRESHOLDS plus the per-hour table used. Severe is always kept above Disturbed.
    """
    if not hours:
        raise ValueError("Select at least one quiet hour.")
    if not 0 < p_disturbed < p_severe <= 100:
        raise ValueError("Percentiles must satisfy 0 < Disturbed < Severe <= 100.")
    table = pd.DataFrame([hour_metrics(h["summary"], h["epochs"], min_run) for h in hours])
    caps = {"ml_fraction": 1.0, "dstec_tecu": 100.0, "s4": 2.0}
    out: dict[str, tuple[float, float]] = {}
    for key, cap in caps.items():
        vals = table[key].dropna()
        if vals.empty:
            continue
        lo, hi = np.percentile(vals, [p_disturbed, p_severe])
        lo = round(float(min(lo, cap)), 2)
        hi = round(float(min(hi, cap)), 2)
        if hi <= lo:  # all quiet hours alike: leave headroom so Severe stays above Disturbed
            hi = round(min(lo * 1.25 if lo > 0 else lo + 0.05, cap), 2)
        out[key] = (lo, hi)
    return {"thresholds": out, "table": table, "n": len(table), "p": (p_disturbed, p_severe), "min_run": min_run}
