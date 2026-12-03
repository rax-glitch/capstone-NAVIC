from __future__ import annotations

import hashlib
import io
import time
from datetime import timezone

import pandas as pd
import plotly.express as px
import streamlit as st

from navic_pipeline import read_csv_upload, timestamp_summary, load_model, infer_hour

st.set_page_config(page_title="NavIC Research Workbench", page_icon="🛰️", layout="wide")
st.title("🛰️ NavIC / IRNSS Dual-Frequency Research Workbench")
st.caption("Individual hourly CSV-pair upload · automatic GPS timestamp detection · Gated DeltaNet inference")
st.info("Upload one hourly SATB_L5 + SATB_S pair at a time. The observation date and hour are inferred from Week no and TOWC; no manual date/hour entry is normally needed.")

@st.cache_resource
def get_model():
    return load_model("gated_deltanet_weights.pth.zip")

if "hour_results" not in st.session_state:
    st.session_state.hour_results = {}

st.subheader("1. Upload one hourly pair")
left, right = st.columns(2)
with left:
    l5_file = st.file_uploader("SATB_L5 CSV", type=["csv"], key="l5_upload", help="Select the L5 file for one observation hour.")
with right:
    s_file = st.file_uploader("SATB_S CSV", type=["csv"], key="s_upload", help="Select the matching S-band file for the same hour.")

if l5_file and s_file:
    try:
        if "SATB_S" in l5_file.name.upper() or "SATB_L5" in s_file.name.upper():
            raise ValueError("The selected files appear to be in the wrong upload slots. Put SATB_L5 in the L5 slot and SATB_S in the S-band slot.")
        l5_df = read_csv_upload(l5_file)
        s_df = read_csv_upload(s_file)
        meta = timestamp_summary(l5_df, s_df)
        start = meta["start_gps"]
        end = meta["end_gps"]
        st.subheader("2. Automatically detected observation time")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("GPS date", start.strftime("%d %b %Y"))
        m2.metric("Start (GPS)", start.strftime("%H:%M:%S"))
        m3.metric("End (GPS)", end.strftime("%H:%M:%S"))
        m4.metric("Rows", f"{meta['rows']:,}")
        st.caption(f"GPS week: {meta['week_full']} (receiver field: {meta['week_raw']}) · TOWC: {meta['tow_start']}–{meta['tow_end']} · inferred hour of day: {meta['hour_of_day']:02d}")
        if meta["missing_epochs"]:
            st.warning(f"{meta['missing_epochs']} missing epochs inside this file's TOWC span. The app will not interpolate across missing timestamps or silently remove rows.")
            st.stop()
        if not (meta["rows"] == meta["tow_end"] - meta["tow_start"] + 1):
            st.warning("This is a partial or discontinuous hour. Confirm the source file contains a single continuous observation segment. No inference is run across missing epochs.")
            st.stop()
        st.success("L5/S pairing validated: TOWC sequences match exactly, are strictly increasing, and contain no duplicate timestamps.")
        st.write("**Lock-time check (PRN 2):**")
        lock_l5 = int((l5_df["Lock Time-2 (s)"] >= 30).sum())
        lock_s = int((s_df["Lock Time-2 (s)"] >= 30).sum())
        c1, c2 = st.columns(2)
        c1.metric("L5 epochs with lock ≥ 30 s", f"{lock_l5:,} / {len(l5_df):,}")
        c2.metric("S epochs with lock ≥ 30 s", f"{lock_s:,} / {len(s_df):,}")

        pair_key = f"{meta['week_full']}:{meta['tow_start']}:{meta['tow_end']}"
        if pair_key in st.session_state.hour_results:
            st.warning("An upload for this GPS time interval already exists. Choose whether to replace it.")
            replace = st.checkbox("Replace the existing result for this hour", key=f"replace_{pair_key}")
        else:
            replace = True
        if st.button("Run Gated DeltaNet inference and add this hour", type="primary", disabled=not replace):
            with st.spinner("Loading trained weights and processing this hour..."):
                model = get_model()
                predictions, summary = infer_hour(l5_df, s_df, model)
                st.session_state.hour_results[pair_key] = {
                    "meta": meta, "predictions": predictions, "summary": summary,
                    "l5_name": l5_file.name, "s_name": s_file.name,
                }
            st.success(f"Inference complete: {summary['windows']} windows processed.")
    except Exception as exc:
        st.error(f"Upload validation failed: {exc}")

st.divider()
st.subheader("3. Uploaded and processed hours")
if not st.session_state.hour_results:
    st.caption("No hours processed in this session yet.")
else:
    rows = []
    for key, item in st.session_state.hour_results.items():
        m, s = item["meta"], item["summary"]
        rows.append({
            "GPS date": m["start_gps"].strftime("%Y-%m-%d"),
            "GPS start": m["start_gps"].strftime("%H:%M:%S"),
            "GPS end": m["end_gps"].strftime("%H:%M:%S"),
            "GPS week": m["week_full"], "TOWC start": m["tow_start"],
            "Rows": m["rows"], "Windows": s["windows"],
            "Predicted positive windows": s["anomaly_windows"],
            "Maximum probability": round(s["max_probability"], 4),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    selected_key = st.selectbox("Inspect processed hour", list(st.session_state.hour_results.keys()), format_func=lambda k: f"{st.session_state.hour_results[k]['meta']['start_gps'].strftime('%Y-%m-%d %H:%M')} GPS")
    selected = st.session_state.hour_results[selected_key]
    pred = selected["predictions"]
    fig = px.line(pred, x="start_towc", y="probability", title="Gated DeltaNet window probability", labels={"start_towc": "Window start TOWC (s)", "probability": "Predicted probability"})
    fig.add_hline(y=0.5, line_dash="dash", annotation_text="Notebook threshold = 0.5")
    st.plotly_chart(fig, use_container_width=True)
    st.download_button("Download selected hour predictions CSV", data=pred.to_csv(index=False).encode(), file_name="navic_gated_deltanet_predictions.csv", mime="text/csv")
    if st.button("Clear all session results"):
        st.session_state.hour_results = {}
        st.rerun()
    st.caption("All uploaded file bytes and predictions are held only in Streamlit session memory. They are not written to a database or permanent upload folder. Session expiration, server restart, or Clear all session results removes the session-held results.")

with st.expander("Scientific method and limitations"):
    st.markdown("""
    - Model: original notebook `StableGatedDeltaNet`, strict state-dictionary loading.
    - PRN: 2; frequencies: L5 1176.45 MHz and S-band 2492.028 MHz.
    - Lock mask: both bands ≥ 30 s; cycle-slip rejection: absolute adjacent pseudorange-difference jump > 50 m.
    - sTEC conversion uses the notebook dispersion factor.
    - Rolling background: 900 samples, `min_periods=60`, recalculated independently for each uploaded hour.
    - Features: scaled detrended sTEC and its first difference.
    - Windows: 60 samples, stride 15; the notebook's exact loop excludes a window starting at `n-60`.
    - Binary threshold: 0.5, matching the notebook evaluation code. A positive prediction is a model classification, not independent physical confirmation of an ionospheric disturbance.
    - Timestamp display is GPS time. The receiver's 10-bit GPS week is resolved using the known project period (2015–2016); if it cannot be resolved uniquely, processing stops.
    """)
