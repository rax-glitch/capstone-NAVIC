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
