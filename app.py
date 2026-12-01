from __future__ import annotations

import io
import re
import zipfile
from pathlib import PurePosixPath
from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="NavIC Ionospheric Research Workbench",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
      div[data-testid="stMetricValue"] { font-family: monospace; }
      .small-muted { color: #94a3b8; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛰️ NavIC/IRNSS Dual-Frequency Ionospheric Research Workbench")
st.caption(
    "Hourly L5 (1176.45 MHz) + S-band (2492.028 MHz) telemetry ingestion "
    "and validation — research pipeline integration follows after validation."
)

HOURS = list(range(24))
REQUIRED_COLUMNS_BASE = ["TOWC"]


def _hour_from_path(name: str) -> int | None:
    """Identify an hour from a folder component (00..23) or filename token."""
    parts = [p for p in PurePosixPath(name.replace("\\", "/")).parts if p not in ("", ".")]
    for part in reversed(parts[:-1]):
        if re.fullmatch(r"(?:hour[_ -]?)?(\d{1,2})", part, flags=re.I):
            value = int(re.search(r"\d+", part).group())
            if 0 <= value <= 23:
                return value
    stem = PurePosixPath(parts[-1] if parts else name).stem
    # Examples: SATB_L5_07, SATB_S-hour-7, hour07_SATB_L5
    patterns = [
        r"(?:^|[_ -])hour[_ -]?(\d{1,2})(?:$|[_ -])",
        r"(?:^|[_ -])(\d{1,2})$",
        r"^(\d{1,2})[_ -]",
    ]
    for pattern in patterns:
        match = re.search(pattern, stem, flags=re.I)
        if match:
            value = int(match.group(1))
            if 0 <= value <= 23:
                return value
    return None


def _band_from_name(name: str) -> str | None:
    base = PurePosixPath(name.replace("\\", "/")).name.upper()
    if "SATB_L5" in base or re.search(r"(?:^|[_-])L5(?:[_-]|\.)", base):
        return "L5"
    if "SATB_S" in base or re.search(r"(?:^|[_-])S(?:[_-]|\.)", base):
        return "S"
    return None


def parse_daily_zip(zip_bytes: bytes) -> tuple[dict[int, dict[str, bytes]], list[str]]:
    """Read supported ZIP layouts without extracting files to persistent disk."""
    pairs: dict[int, dict[str, bytes]] = {}
    issues: list[str] = []
    try:
        archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile:
        return {}, ["The uploaded file is not a valid ZIP archive."]

    for info in archive.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".csv"):
            continue
        hour = _hour_from_path(info.filename)
        band = _band_from_name(info.filename)
        if hour is None or band is None:
            issues.append(f"Could not identify hour or band from: {info.filename}")
            continue
        bucket = pairs.setdefault(hour, {})
        if band in bucket:
            issues.append(f"More than one {band} CSV found for hour {hour:02d}.")
            continue
        bucket[band] = archive.read(info)

    return pairs, issues


def inspect_pair(l5_bytes: bytes, s_bytes: bytes, prn: int) -> dict[str, Any]:
    """Validate a pair without sorting, dropping, interpolating, or modifying it."""
    result: dict[str, Any] = {
        "ok": False,
        "errors": [],
        "warnings": [],
        "l5_rows": None,
        "s_rows": None,
        "matched_rows": None,
        "first_towc": None,
        "last_towc": None,
        "gaps": 0,
        "duplicates_l5": 0,
        "duplicates_s": 0,
    }
    pr_col = f"PR-{prn} (m)"
    lock_col = f"Lock Time-{prn} (s)"
    required = ["TOWC", pr_col, lock_col]

    try:
        l5 = pd.read_csv(io.BytesIO(l5_bytes))
        sb = pd.read_csv(io.BytesIO(s_bytes))
    except Exception as exc:
        result["errors"].append(f"CSV read error: {exc}")
        return result

    result["l5_rows"] = len(l5)
    result["s_rows"] = len(sb)
    for label, frame in (("L5", l5), ("S-band", sb)):
        missing = [col for col in required if col not in frame.columns]
        if missing:
            result["errors"].append(f"{label} is missing required column(s): {', '.join(missing)}")

    if result["errors"]:
        return result

    # Work on copies for validation only; do not reorder the uploaded data.
    for label, frame in (("L5", l5), ("S-band", sb)):
        towc = pd.to_numeric(frame["TOWC"], errors="coerce")
        if towc.isna().any():
            result["errors"].append(f"{label}: TOWC contains blank or non-numeric values.")
        if towc.duplicated().any():
            count = int(towc.duplicated(keep=False).sum())
            result[f"duplicates_{'l5' if label == 'L5' else 's'}"] = count
            result["errors"].append(f"{label}: duplicate TOWC values detected ({count} rows involved).")
        if not towc.isna().any() and not towc.is_monotonic_increasing:
            result["errors"].append(f"{label}: TOWC is not in increasing order. No automatic sorting was applied.")
        for col in (pr_col, lock_col):
            values = pd.to_numeric(frame[col], errors="coerce")
            if values.isna().all():
                result["errors"].append(f"{label}: {col} has no numeric observations.")
            elif values.isna().any():
                result["warnings"].append(f"{label}: {col} has {int(values.isna().sum())} non-numeric/blank value(s).")

    if result["errors"]:
        return result

    l5_t = pd.to_numeric(l5["TOWC"], errors="coerce").reset_index(drop=True)
    s_t = pd.to_numeric(sb["TOWC"], errors="coerce").reset_index(drop=True)
    if not np.array_equal(l5_t.to_numpy(dtype=float), s_t.to_numpy(dtype=float)):
        l5_set, s_set = set(l5_t.tolist()), set(s_t.tolist())
        only_l5 = len(l5_set - s_set)
        only_s = len(s_set - l5_set)
        result["errors"].append(
            "L5 and S-band TOWC sequences do not match row-for-row "
            f"(only L5: {only_l5}, only S-band: {only_s})."
        )
        return result

    result["matched_rows"] = len(l5_t)
    if len(l5_t):
        result["first_towc"] = int(l5_t.iloc[0])
        result["last_towc"] = int(l5_t.iloc[-1])
        diffs = l5_t.diff().dropna()
        gap_count = int((diffs > 1).sum())
        result["gaps"] = gap_count
        if gap_count:
            result["warnings"].append(
                f"Found {gap_count} forward TOWC gap(s). These will not be silently interpolated."
            )
        if (diffs <= 0).any():
            result["errors"].append("TOWC must increase strictly within an hour.")
        if len(l5_t) != 3600:
            result["warnings"].append(
                f"Expected about 3,600 one-second epochs for a complete hour; found {len(l5_t)}."
            )

    result["ok"] = len(result["errors"]) == 0
    return result


def _render_hour_status(hours: dict[int, dict[str, bytes]]) -> None:
    st.subheader("Hourly upload basket")
    uploaded = sorted(hours)
    complete = [h for h in uploaded if set(hours[h]) == {"L5", "S"}]
    missing = [h for h in HOURS if h not in complete]
    m1, m2, m3 = st.columns(3)
    m1.metric("Complete hours", f"{len(complete)} / 24")
    m2.metric("Uploaded hours", len(uploaded))
    m3.metric("Hours not yet complete", len(missing))
    cols = st.columns(6)
    for idx, hour in enumerate(HOURS):
        files = hours.get(hour, {})
        status = "✅" if set(files) == {"L5", "S"} else ("⚠️" if files else "—")
        with cols[idx % 6]:
            st.caption(f"{hour:02d}:00 {status}")
    if complete:
        st.success("Complete hour pair(s): " + ", ".join(f"{h:02d}" for h in complete))
    if missing:
        st.caption("Not complete: " + ", ".join(f"{h:02d}" for h in missing))


if "hourly_files" not in st.session_state:
    st.session_state.hourly_files = {}

with st.sidebar:
    st.header("🔬 Research configuration")
    prn = st.selectbox("Target PRN", options=list(range(1, 8)), index=1)
    st.caption("Notebook training pipeline uses PRN 2 by default.")
    upload_mode = st.radio("Upload mode", ["Daily ZIP", "Individual hour(s)"], index=1)
    research_date = st.date_input("Observation date (optional)")

st.header("1. Telemetry upload")

if upload_mode == "Daily ZIP":
    zip_file = st.file_uploader(
        "Upload one ZIP containing hourly SATB_L5 and SATB_S files",
        type=["zip"],
        key="daily_zip_upload",
        help="Hours must be identifiable from folders named 00–23 / hour_00–hour_23, or filenames containing the hour.",
    )
    if zip_file is not None:
        if st.button("Read ZIP and add hourly pairs", type="primary"):
            parsed, zip_issues = parse_daily_zip(zip_file.getvalue())
            for issue in zip_issues:
                st.warning(issue)
            if not parsed:
                st.error("No identifiable hourly L5/S-band CSV files were found.")
            else:
                duplicates = sorted(h for h in parsed if h in st.session_state.hourly_files)
                if duplicates:
                    st.warning(
                        "These hours already exist in the current session: "
                        + ", ".join(f"{h:02d}" for h in duplicates)
                        + ". Use the replacement control below if you intend to overwrite them."
                    )
                    st.session_state.pending_zip_pairs = parsed
                else:
                    st.session_state.hourly_files.update(parsed)
                    st.success(f"Added {len(parsed)} hour folder(s) to the temporary session.")

    pending = st.session_state.get("pending_zip_pairs", {})
    if pending:
        replace = st.checkbox("Replace existing hours with the matching hours from this ZIP", key="replace_zip_hours")
        if st.button("Confirm ZIP import"):
            if replace:
                st.session_state.hourly_files.update(pending)
                st.success("ZIP hour pairs imported; matching previous hours were replaced.")
            else:
                new_only = {h: pair for h, pair in pending.items() if h not in st.session_state.hourly_files}
                st.session_state.hourly_files.update(new_only)
                st.info(f"Imported {len(new_only)} new hour(s); existing hours were kept.")
            st.session_state.pop("pending_zip_pairs", None)
            st.rerun()

else:
    st.write("Select an hour, then upload its matching L5 and S-band CSV files.")
    selected_hour = st.selectbox("Hour of day (0–23)", options=HOURS, format_func=lambda h: f"Hour {h:02d} — {h:02d}:00 to {h:02d}:59")
    c1, c2 = st.columns(2)
    with c1:
        l5_upload = st.file_uploader("SATB_L5.csv", type=["csv"], key="hour_l5_upload")
    with c2:
        s_upload = st.file_uploader("SATB_S.csv", type=["csv"], key="hour_s_upload")
    if l5_upload and s_upload:
        if selected_hour in st.session_state.hourly_files:
            st.warning(f"Hour {selected_hour:02d} already has files in this session. Choose whether to replace them.")
            replace_hour = st.checkbox("Replace the existing L5 + S-band pair", key=f"replace_hour_{selected_hour}")
        else:
            replace_hour = True
        if st.button("Add selected hour", type="primary"):
            if selected_hour in st.session_state.hourly_files and not replace_hour:
                st.info("Existing hour kept. Enable replacement to overwrite it.")
            else:
                st.session_state.hourly_files[selected_hour] = {
                    "L5": l5_upload.getvalue(),
                    "S": s_upload.getvalue(),
                }
                st.success(f"Hour {selected_hour:02d} added to the temporary upload basket.")
                st.rerun()

_render_hour_status(st.session_state.hourly_files)

st.divider()
st.header("2. Validate uploaded observations")

if not st.session_state.hourly_files:
    st.info("Upload one or more hourly L5/S-band pairs to see validation results.")
else:
    validation: dict[int, dict[str, Any]] = {}
    for hour, pair in sorted(st.session_state.hourly_files.items()):
        with st.expander(f"Hour {hour:02d} — file pair validation", expanded=True):
            if set(pair) != {"L5", "S"}:
                st.error("This hour does not contain both L5 and S-band files.")
                continue
            report = inspect_pair(pair["L5"], pair["S"], prn)
            validation[hour] = report
            if report["ok"]:
                st.success(f"L5/S-band aligned: {report['matched_rows']:,} epochs")
            for error in report["errors"]:
                st.error(error)
            for warning in report["warnings"]:
                st.warning(warning)
            if report["matched_rows"] is not None:
                st.caption(
                    f"TOWC: {report['first_towc']} → {report['last_towc']} | "
                    f"L5 rows: {report['l5_rows']:,} | S-band rows: {report['s_rows']:,}"
                )

    valid_hours = [h for h, r in validation.items() if r["ok"]]
    invalid_hours = [h for h, r in validation.items() if not r["ok"]]
    st.write(f"**Validated hours:** {len(valid_hours)} | **Hours requiring attention:** {len(invalid_hours)}")
    if valid_hours:
        st.success("Ready for the next pipeline stage: " + ", ".join(f"{h:02d}" for h in valid_hours))

st.divider()
if "remove_widget_version" not in st.session_state:
    st.session_state.remove_widget_version = 0
if st.session_state.hourly_files:
    uploaded_hour_choices = sorted(st.session_state.hourly_files)
    hours_to_remove = st.multiselect(
        "Remove selected hour(s) from this temporary session",
        options=uploaded_hour_choices,
        format_func=lambda h: f"Hour {h:02d}",
        key=f"hours_to_remove_{st.session_state.remove_widget_version}",
    )
    if st.button("Remove selected hour(s)") and hours_to_remove:
        for hour in hours_to_remove:
            st.session_state.hourly_files.pop(hour, None)
        st.session_state.remove_widget_version += 1
        st.rerun()

left, right = st.columns(2)
with left:
    if st.button("Clear all uploaded hours", type="secondary"):
        st.session_state.hourly_files = {}
        st.session_state.pop("pending_zip_pairs", None)
        st.rerun()
with right:
    st.caption("Uploads are kept only in this Streamlit session. They are not saved to Supabase or a permanent database.")

st.info(
    "**Phase 1 status:** upload modes, temporary hourly collection, duplicate-hour replacement, "
    "and raw CSV validation are implemented. Model inference and scientific plots are intentionally "
    "not run yet: the next phase must reproduce the notebook's exact preprocessing and avoid the "
    "synthetic measurements in the previous dashboard implementation."
)
