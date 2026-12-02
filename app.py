from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from navic_pipeline import (
    index_dataset_archives,
    read_pair_from_archive,
    inspect_and_preprocess_pair,
    load_gated_deltanet_weights,
    infer_windows,
)

st.set_page_config(
    page_title="NavIC / IRNSS Research Workbench",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.1rem; padding-bottom: 2rem;}
      div[data-testid="stMetricValue"] {font-family: monospace;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛰️ NavIC / IRNSS Dual-Frequency Ionospheric Research Workbench")
st.caption(
    "Dataset-aware IRNSS ingestion, notebook-faithful preprocessing, "
    "and trained Gated DeltaNet inference."
)

if "dataset_archives" not in st.session_state:
    st.session_state.dataset_archives = []
if "dataset_index" not in st.session_state:
    st.session_state.dataset_index = {}
if "index_issues" not in st.session_state:
    st.session_state.index_issues = []
if "inference_results" not in st.session_state:
    st.session_state.inference_results = None


@st.cache_resource(show_spinner=False)
def cached_model(weight_bytes: bytes):
    return load_gated_deltanet_weights(weight_bytes)


def fmt_date(value):
    return value.strftime("%d %b %Y")


with st.sidebar:
    st.header("🔬 Research configuration")
    target_prn = st.selectbox("Target PRN / channel", options=list(range(1, 8)), index=1)
    st.caption("The notebook's training configuration uses PRN 2.")
    st.divider()
    st.caption("Training / testing split is fixed by the notebook.")
    st.markdown("- **2015:** training data")
    st.markdown("- **2016:** testing data")
    st.caption("No database or permanent upload storage is used.")

st.header("1. Upload observation ZIP archive(s)")
st.write(
    "Upload one or more ZIP files containing your original folder hierarchy. "
    "The app indexes only `IRNSS_Parameters/.../<hour>/SATB_L5.csv` and "
    "`SATB_S.csv`; other measurement files remain untouched inside the uploaded ZIP."
)

uploaded_zips = st.file_uploader(
    "Select complete dataset ZIPs (you can add multiple ZIPs)",
    type=["zip"],
    accept_multiple_files=True,
    key="dataset_zip_uploader",
    help=(
        "Preserve the original date / IRNSS_Parameters / weekday / hour folders. "
        "For large datasets, split into week-level ZIPs if your hosting memory is limited."
    ),
)

c1, c2 = st.columns([1, 1])
with c1:
    index_clicked = st.button("Index uploaded ZIPs", type="primary", disabled=not uploaded_zips)
with c2:
    clear_clicked = st.button("Clear temporary dataset")

if clear_clicked:
    st.session_state.dataset_archives = []
    st.session_state.dataset_index = {}
    st.session_state.index_issues = []
    st.session_state.inference_results = None
    st.rerun()

if index_clicked:
    existing_hashes = {item[2] for item in st.session_state.dataset_archives}
    added = 0
    for uploaded in uploaded_zips:
        payload = uploaded.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        if digest in existing_hashes:
            st.warning(f"Already indexed in this session; skipped duplicate archive: {uploaded.name}")
            continue
        st.session_state.dataset_archives.append((uploaded.name, payload, digest))
        existing_hashes.add(digest)
        added += 1

    # The indexer receives only (display name, ZIP bytes).
    archive_payloads = [(name, payload) for name, payload, _ in st.session_state.dataset_archives]
    with st.spinner("Scanning ZIP directory entries (files are not extracted to disk)..."):
        index, issues = index_dataset_archives(archive_payloads)
    st.session_state.dataset_index = index
    st.session_state.index_issues = issues
    st.session_state.inference_results = None
    st.success(f"Indexed {len(index)} IRNSS hourly folders. Added {added} new ZIP archive(s).")

for issue in st.session_state.index_issues:
    st.warning(issue)

index = st.session_state.dataset_index
if not index:
    st.info(
        "Upload your dataset ZIP(s), then select **Index uploaded ZIPs**. "
        "No CSV data is processed until you select observation hours."
    )
    st.stop()

entries = list(index.values())
valid_pair_entries = [
    e for e in entries
    if not e.get("ambiguous") and set(e["files"]) == {"L5", "S"}
]
incomplete_entries = [
    e for e in entries
    if not e.get("ambiguous") and set(e["files"]) != {"L5", "S"}
]
ambiguous_entries = [e for e in entries if e.get("ambiguous")]

year_counts = {}
for e in entries:
    year_counts[e["split_year"]] = year_counts.get(e["split_year"], 0) + 1

st.header("2. Discovered dataset")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Hourly folders", len(entries))
m2.metric("Complete L5/S pairs", len(valid_pair_entries))
m3.metric("Incomplete pairs", len(incomplete_entries))
m4.metric("Ambiguous folders", len(ambiguous_entries))

year_cols = st.columns(max(1, len(year_counts)))
for col, (year, count) in zip(year_cols, sorted(year_counts.items())):
    role = "Training" if year == 2015 else ("Testing" if year == 2016 else "Other year")
    col.metric(f"{year} · {role}", count)

st.caption(
    "Date-folder interpretation: DD_MM_YYYY is treated as the week anchor; "
    "the weekday folder determines the observation date offset (Sunday=0 through Saturday=6). "
    "For example, 15_03_2015 / MONDAY maps to 16_03_2015. The original anchor year "
    "still determines the notebook's 2015/2016 split."
)

anchor_dates = sorted({e["anchor_date"] for e in entries})
selected_anchor = st.selectbox(
    "Observation week / date folder",
    options=anchor_dates,
    format_func=lambda d: f"{fmt_date(d)} (folder anchor)",
)
week_entries = [e for e in entries if e["anchor_date"] == selected_anchor]
weekdays = sorted({e["weekday"] for e in week_entries}, key=lambda d: next(e["weekday_offset"] for e in week_entries if e["weekday"] == d))
selected_weekday = st.selectbox("Weekday folder", options=weekdays)
day_entries = [e for e in week_entries if e["weekday"] == selected_weekday]
observation_date = day_entries[0]["observation_date"] if day_entries else selected_anchor
split_year = day_entries[0]["split_year"] if day_entries else selected_anchor.year
st.write(
    f"**Observation date inferred from folder convention:** {fmt_date(observation_date)} "
    f"· **Dataset role:** {'2015 training' if split_year == 2015 else ('2016 testing' if split_year == 2016 else 'outside configured split')}"
)

hour_to_entry = {e["hour"]: e for e in day_entries}
available_hours = sorted(hour_to_entry)
complete_hours = [
    h for h in available_hours
    if not hour_to_entry[h].get("ambiguous")
    and set(hour_to_entry[h]["files"]) == {"L5", "S"}
]
not_complete = [h for h in range(24) if h not in complete_hours]

st.subheader("Hourly availability")
st.write(f"**Complete pairs:** {len(complete_hours)} / 24 · **Missing or incomplete:** {len(not_complete)}")
hour_cols = st.columns(6)
for h in range(24):
    entry = hour_to_entry.get(h)
    if entry is None:
        status = "—"
    elif entry.get("ambiguous"):
        status = "⚠️"
    elif set(entry["files"]) == {"L5", "S"}:
        status = "✅"
    else:
        status = "⚠️"
    with hour_cols[h % 6]:
        st.caption(f"{h:02d}:00 {status}")

if ambiguous_entries:
    with st.expander("Ambiguous folders (must be resolved before inference)"):
        for e in ambiguous_entries:
            st.error(
                f"{fmt_date(e['anchor_date'])} / {e['weekday']} / hour {e['hour']:02d}: "
                "duplicate folder or duplicate file detected."
            )
if incomplete_entries:
    with st.expander("Incomplete L5/S-band pairs"):
        for e in incomplete_entries:
            st.warning(
                f"{fmt_date(e['anchor_date'])} / {e['weekday']} / hour {e['hour']:02d}: "
                f"found {', '.join(sorted(e['files'])) or 'no required files'}."
            )

selected_hours = st.multiselect(
    "Select hour(s) to validate and process",
    options=complete_hours,
    default=complete_hours,
    format_func=lambda h: f"{h:02d}:00–{h:02d}:59",
)
if not selected_hours:
    st.info("Select at least one complete hour.")
    st.stop()

st.header("3. Trained Gated DeltaNet")
local_weight_path = Path(__file__).with_name("gated_deltanet_weights.pth.zip")
local_weight_plain = Path(__file__).with_name("gated_deltanet_weights.pth")
weight_upload = st.file_uploader(
    "Optional: upload your trained gated_deltanet_weights.pth or .zip",
    type=["pth", "zip"],
    key="gated_weight_upload",
)
weight_bytes = None
if weight_upload is not None:
    weight_bytes = weight_upload.getvalue()
elif local_weight_path.exists():
    weight_bytes = local_weight_path.read_bytes()
elif local_weight_plain.exists():
    weight_bytes = local_weight_plain.read_bytes()

if weight_bytes is None:
    st.warning(
        "Gated DeltaNet weights were not found beside app.py. Add "
        "`gated_deltanet_weights.pth.zip` to your GitHub repository or upload it above."
    )
else:
    st.success("Gated DeltaNet weight file is available.")
    st.caption("The model architecture and state_dict are loaded strictly; mismatched keys stop inference.")

st.header("4. Validate and run inference")
st.write(
    "The selected hours are checked before inference. If any selected hour is malformed, "
    "misaligned, duplicated, out of order, or has missing one-second epochs, the run is blocked "
    "rather than silently skipping or repairing it."
)

run_clicked = st.button(
    "Validate selected hours and run Gated DeltaNet",
    type="primary",
    disabled=weight_bytes is None,
)

if run_clicked:
    model = None
    try:
        with st.spinner("Loading trained model weights..."):
            model = cached_model(weight_bytes)
    except Exception as exc:
        st.error(f"Could not load Gated DeltaNet weights strictly: {exc}")
        st.stop()

    all_reports = []
    prepared_hours = []
    selected_errors = []
    progress = st.progress(0)
    status = st.empty()

    for i, hour in enumerate(selected_hours):
        entry = hour_to_entry[hour]
        status.write(f"Validating {selected_weekday} hour {hour:02d}...")
        try:
            l5_bytes, s_bytes = read_pair_from_archive(
                [(name, payload) for name, payload, _ in st.session_state.dataset_archives],
                entry,
            )
            report, windows, starts, _ = inspect_and_preprocess_pair(
                l5_bytes, s_bytes, target_prn=target_prn, week_anchor_date=selected_anchor
            )
            if report.get("gps_date_start") and report["gps_date_start"] != observation_date.isoformat():
                report["warnings"].append(
                    f"Folder-derived observation date is {observation_date.isoformat()}, but GPS Week no + TOWC "
                    f"indicates {report['gps_date_start']} (GPS time). Check the date/weekday folder convention."
                )
        except Exception as exc:
            report = {"ok": False, "errors": [str(exc)], "warnings": []}
            windows, starts = None, None

        all_reports.append((hour, report))
        if report.get("ok"):
            prepared_hours.append((hour, windows, starts, report))
        else:
            selected_errors.append(hour)
        progress.progress((i + 1) / len(selected_hours))

    st.subheader("Validation report")
    for hour, report in all_reports:
        with st.expander(f"Hour {hour:02d} · {'PASS' if report.get('ok') else 'BLOCKED'}", expanded=not report.get("ok")):
            if report.get("ok"):
                st.success(
                    f"{report['matched_rows']:,} aligned epochs · "
                    f"{report['windows']} finite 60-sample windows · "
                    f"TOWC {report['first_towc']:g}–{report['last_towc']:g}"
                )
                if report.get("gps_week") is not None:
                    st.caption(
                        f"GPS week {report['gps_week']} "
                        f"(raw receiver week {report.get('gps_week_raw')}, rollover +{report.get('gps_week_rollover_count')}) · "
                        f"GPS time {report['gps_time_start']} → {report['gps_time_end']} "
                        "(GPS time scale, not UTC)"
                    )
            for warning in report.get("warnings", []):
                st.warning(warning)
            for error in report.get("errors", []):
                st.error(error)

    if selected_errors:
        st.error(
            "Inference was not run. Resolve the blocked hour(s) or select only hours that pass validation: "
            + ", ".join(f"{h:02d}" for h in selected_errors)
        )
        st.session_state.inference_results = None
    else:
        output_rows = []
        with st.spinner("Running actual trained Gated DeltaNet inference..."):
            for hour, windows, starts, report in prepared_hours:
                probabilities = infer_windows(model, windows)
                for window_idx, (towc, probability) in enumerate(zip(starts, probabilities)):
                    output_rows.append({
                        "hour": hour,
                        "window_index": window_idx,
                        "window_start_towc": towc,
                        "window_end_towc": towc + 59,
                        "anomaly_probability": float(probability),
                        "predicted_class": int(probability >= 0.5),
                    })
        result_df = pd.DataFrame(output_rows)
        st.session_state.inference_results = result_df
        status.success(
            f"Inference completed: {len(result_df):,} actual model window predictions "
            f"across {len(prepared_hours)} hour(s)."
        )

if st.session_state.inference_results is not None:
    result_df = st.session_state.inference_results
    st.header("5. Gated DeltaNet results")
    total = len(result_df)
    predicted = int(result_df["predicted_class"].sum())
    a, b, c = st.columns(3)
    a.metric("Model windows", f"{total:,}")
    b.metric("Predicted anomaly windows", f"{predicted:,}")
    c.metric("Predicted nominal windows", f"{total - predicted:,}")

    st.caption(
        "Probabilities are sigmoid outputs from your trained Gated DeltaNet. "
        "The 0.5 class threshold matches the notebook's evaluation code; these are model predictions, "
        "not independently verified physical event labels."
    )
    chart_df = result_df.copy()
    chart_df["hour_label"] = chart_df["hour"].map(lambda h: f"{h:02d}:00")
    st.line_chart(
        chart_df.set_index("window_start_towc")[["anomaly_probability"]],
        y="anomaly_probability",
    )
    st.dataframe(result_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download prediction results CSV",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="gated_deltanet_predictions.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Temporary processing only: uploaded ZIP bytes and results live in Streamlit session state. "
    "Use 'Clear temporary dataset' to clear the dataset from this session. Session expiry or a "
    "hosting process restart also clears session data. No Supabase or persistent database is used."
)
