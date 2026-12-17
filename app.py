from __future__ import annotations

import pandas as pd
import streamlit as st

from navic_pipeline import (
    DEFAULT_CHANNEL, DEFAULT_STATE_THRESHOLDS, MAX_HOURS, N_CHANNELS, TARGET_PRN,
    analyse_hour, channel_prn_report, display_shift_seconds, evaluate_state, irnsst_minus_utc,
    list_zip_hours, load_model, process_zip, read_csv_upload, timestamp_summary, calibrate_thresholds,
)
from style import inject_css, page_header, sidebar_brand, sidebar_note
from plots import day_figure, geometry_figure, merge_positive_windows, ranging_figure, signal_figure, tec_figure

st.set_page_config(page_title="IRNSS Ionospheric Effects Workbench", page_icon="🛰️", layout="wide")
inject_css()
page_header(
    "Anomaly detection",
    "From satellite signals to actionable insights. Analyze, detect, and compare.",
    "Ionospheric intelligence",
    "Detection and Analysis of Ionospheric Effects on IRNSS Satellite Performance · IRNSS System Time (IRNSST) · Gated DeltaNet",
)


@st.cache_resource
def get_model():
    return load_model("gated_deltanet_weights.pth.zip")


if "hour_results" not in st.session_state:
    st.session_state.hour_results = {}
if "skipped" not in st.session_state:
    st.session_state.skipped = []

# State thresholds live in session state so a calibration callback can fill them in.
_D = DEFAULT_STATE_THRESHOLDS
THRESHOLD_DEFAULTS = {
    "th_ml_lo": _D["ml_fraction"][0], "th_ml_hi": _D["ml_fraction"][1],
    "th_te_lo": _D["dstec_tecu"][0], "th_te_hi": _D["dstec_tecu"][1],
    "th_s4_lo": _D["s4"][0], "th_s4_hi": _D["s4"][1], "th_min_run": 5,
    "cal_p_lo": 95.0, "cal_p_hi": 99.0,
}
for _k, _v in THRESHOLD_DEFAULTS.items():
    st.session_state.setdefault(_k, _v)
st.session_state.setdefault("calibration", None)


def apply_calibration():
    """Button callback: runs before the next script run, so the sidebar widgets pick up the new values."""
    keys = [k for k in st.session_state.get("quiet_hours", []) if k in st.session_state.hour_results]
    try:
        cal = calibrate_thresholds([st.session_state.hour_results[k] for k in keys], int(st.session_state.th_min_run),
                                   float(st.session_state.cal_p_lo), float(st.session_state.cal_p_hi))
    except ValueError as exc:
        st.session_state.calibration = {"error": str(exc)}
        return
    for name, key in (("ml_fraction", "ml"), ("dstec_tecu", "te"), ("s4", "s4")):
        if name in cal["thresholds"]:
            lo, hi = cal["thresholds"][name]
            st.session_state[f"th_{key}_lo"], st.session_state[f"th_{key}_hi"] = float(lo), float(hi)
    st.session_state.calibration = cal


def reset_thresholds():
    for k in [k for k in THRESHOLD_DEFAULTS if k.startswith("th_")]:
        st.session_state[k] = THRESHOLD_DEFAULTS[k]
    st.session_state.calibration = None

# ----------------------------------------------------------------------------
# Sidebar settings
# ----------------------------------------------------------------------------
with st.sidebar:
    sidebar_brand()
    st.header("Analysis settings")
    channel = int(st.number_input(
        "Receiver channel slot", min_value=1, max_value=N_CHANNELS, value=DEFAULT_CHANNEL, step=1,
        help="Column group (PR-n, Lock Time-n, ...) to analyse. The weights were trained on slot/PRN 2.",
    ))
    if channel != TARGET_PRN:
        st.warning(f"The model was trained on PRN {TARGET_PRN}. Output for slot {channel} is not validated.")
    time_scale = st.radio("Time axis", ["IRNSST", "UTC", "IST"], horizontal=True,
                          help="IRNSST has no leap seconds. UTC = IRNSST minus the leap-second offset. IST = UTC + 5:30.")
    spike_sigma = st.slider("TEC spike threshold (σ from background)", 2.0, 6.0, 2.5, 0.5,
                             help="Display only: does not change the model. 2.5σ matches the training label rule.")
    with st.expander("State thresholds (Disturbed / Severe)"):
        cal = st.session_state.calibration
        if cal and "n" in cal:
            st.caption(f"Calibrated from {cal['n']} quiet hour(s): Disturbed = P{cal['p'][0]:g}, Severe = P{cal['p'][1]:g}.")
        else:
            st.caption("Placeholders. Use 'Calibrate thresholds from quiet hours' under Processed hours, or set your own.")
        ml_lo = st.number_input("Positive-window fraction: Disturbed ≥", 0.0, 1.0, step=0.05, key="th_ml_lo")
        ml_hi = st.number_input("Positive-window fraction: Severe ≥", 0.0, 1.0, step=0.05, key="th_ml_hi")
        te_lo = st.number_input("Peak |ΔsTEC| (TECU): Disturbed ≥", 0.0, 100.0, step=0.5, key="th_te_lo")
        te_hi = st.number_input("Peak |ΔsTEC| (TECU): Severe ≥", 0.0, 100.0, step=0.5, key="th_te_hi")
        s4_lo = st.number_input("S4 proxy: Disturbed ≥", 0.0, 2.0, step=0.05, key="th_s4_lo")
        s4_hi = st.number_input("S4 proxy: Severe ≥", 0.0, 2.0, step=0.05, key="th_s4_hi")
        min_run = int(st.number_input("ΔsTEC must hold for at least (s)", 1, 60, step=1, key="th_min_run",
                                      help="A single-epoch spike cannot set the state; the deviation must last this many consecutive seconds."))
    with st.expander("Campaign years (week-rollover resolution)"):
        era_start, era_end = st.slider("Observation years", 2013, 2035, (2015, 2016),
                                       help="The receiver reports a 10-bit week. The years pick the unique matching week.")

with st.sidebar:
    with st.expander("Scientific method and limitations"):
        st.markdown("""
        - Model: original notebook `StableGatedDeltaNet`, strict state-dictionary loading. Trained on PRN 2.
        - Time: receiver week and TOWC are IRNSS System Time (week 0 = 22 Aug 1999). UTC = IRNSST − leap-second offset (16/17/18 s over 2015–2017).
        - Frequencies: L5 1176.45 MHz and S-band 2492.028 MHz.
        - Lock mask: both bands ≥ 30 s; cycle-slip rejection: absolute adjacent pseudorange-difference jump > 50 m (single epoch removed and interpolated).
        - sTEC comes from the dual-frequency pseudorange difference. It is relative slant TEC: it includes satellite and receiver biases and code noise, and is not vertical TEC.
        - Rolling background: 900 samples, `min_periods=60`, recalculated independently for each uploaded hour.
        - Features: scaled detrended sTEC and its first difference.
        - Windows: 60 samples, stride 15; the notebook's exact loop excludes a window starting at `n-60`.
        - Binary threshold: 0.5, matching the notebook evaluation code. A positive prediction is a model classification, not independent physical confirmation of an ionospheric disturbance.
        - S4 proxy: from 1 Hz C/N0, centred 60 s window, no noise correction. Treat it as an indicator, not a calibrated S4.
        - Evaluated state: maximum level across the listed criteria, using the sidebar thresholds. The ΔsTEC criterion uses the largest deviation sustained for the chosen number of seconds, so a single outlier epoch cannot set the state. Defaults are placeholders, not validated values.
        """)

with st.sidebar:
    sidebar_note()

thresholds = {"ml_fraction": (ml_lo, ml_hi), "dstec_tecu": (te_lo, te_hi), "s4": (s4_lo, s4_hi)}

# ----------------------------------------------------------------------------
# 1. Upload
# ----------------------------------------------------------------------------
with st.container(border=True):
    st.info("Upload a zip of hourly folders (each with SATB_L5.csv and SATB_S.csv), or a single hourly pair. "
            "The date and hour come from the IRNSS week and TOWC inside the files, not from file or folder names.")
    mode = st.radio("Upload mode", ["Zip of hourly folders", "Single hour pair"], horizontal=True)

    if mode == "Zip of hourly folders":
        st.subheader("Start a new analysis · zip of 1 to %d hours" % MAX_HOURS)
        st.caption("Layout: zip → one folder per hour → SATB_L5.csv and SATB_S.csv. Folder names can be anything; other files are ignored.")
        zip_file = st.file_uploader("Zip file", type=["zip"], key="zip_upload")
        if zip_file:
            try:
                data = zip_file.getvalue()
                folders = list_zip_hours(data)
                if not folders:
                    raise ValueError("No SATB_L5.csv / SATB_S.csv files were found in the zip.")
                if len(folders) > MAX_HOURS:
                    raise ValueError(f"The zip has {len(folders)} hour folders; the maximum is {MAX_HOURS} per upload.")
                st.success(f"Found {len(folders)} hour folder(s) with SATB files.")
                if st.button(f"Process {len(folders)} hour(s) with Gated DeltaNet", type="primary"):
                    bar = st.progress(0.0, text="Starting...")

                    def on_progress(i, n, folder):
                        bar.progress(min(i / n, 1.0), text=f"Processing folder '{folder}' ({i + 1}/{n})" if folder else "Done")

                    new, skipped = process_zip(data, get_model(), channel, era_start, era_end, on_progress)
                    replaced = sum(k in st.session_state.hour_results for k in new)
                    st.session_state.hour_results.update(new)
                    st.session_state.skipped = skipped
                    st.success(f"Processed {len(new)} hour(s)" + (f", replacing {replaced} existing." if replaced else ".")
                               + (f" Skipped {len(skipped)}; see below." if skipped else ""))
            except Exception as exc:
                st.error(f"Zip processing failed: {exc}")
    else:
        st.subheader("Start a new analysis · single hour pair")
        left, right = st.columns(2)
        with left:
            l5_file = st.file_uploader("SATB_L5 CSV", type=["csv"], key="l5_upload", help="L5 file for one observation hour.")
        with right:
            s_file = st.file_uploader("SATB_S CSV", type=["csv"], key="s_upload", help="Matching S-band file for the same hour.")

        if l5_file and s_file:
            try:
                if "SATB_S" in l5_file.name.upper() or "SATB_L5" in s_file.name.upper():
                    raise ValueError("The files appear to be in the wrong upload slots. Put SATB_L5 in the L5 slot and SATB_S in the S slot.")
                l5_df = read_csv_upload(l5_file, channel)
                s_df = read_csv_upload(s_file, channel)
                meta = timestamp_summary(l5_df, s_df, era_start, era_end)
                start, end = meta["start_irnsst"], meta["end_irnsst"]

                st.subheader("Detected observation time")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("IRNSST date", start.strftime("%d %b %Y"))
                m2.metric("Start (IRNSST)", start.strftime("%H:%M:%S"))
                m3.metric("End (IRNSST)", end.strftime("%H:%M:%S"))
                m4.metric("Rows", f"{meta['rows']:,}")
                ist_start = meta["start_utc"] + pd.Timedelta(hours=5, minutes=30)
                st.caption(
                    f"IRNSS week {meta['irnss_week']} (receiver field {meta['week_raw']}; GPS-count equivalent {meta['gps_week']}) · "
                    f"TOWC {meta['tow_start']}–{meta['tow_end']} · hour of day {meta['hour_of_day']:02d} · "
                    f"start in UTC {meta['start_utc']:%Y-%m-%d %H:%M:%S} (IRNSST − {meta['irnsst_minus_utc_s']} s) · "
                    f"IST {ist_start:%Y-%m-%d %H:%M:%S}"
                )
                if meta["missing_epochs"]:
                    raise ValueError(f"{meta['missing_epochs']} missing epochs inside this file's TOWC span. The app will not interpolate across missing timestamps or silently remove rows.")
                if meta["rows"] != meta["tow_end"] - meta["tow_start"] + 1:
                    raise ValueError("This is a partial or discontinuous hour. No inference is run across missing epochs.")
                st.success("L5/S pairing validated: TOWC sequences match exactly, are strictly increasing, and contain no duplicate timestamps.")

                prn = channel_prn_report(l5_df, s_df, channel)
                if not prn["single_prn"]:
                    st.warning(f"Channel slot {channel} does not carry a single PRN across both files (L5: {prn['l5']}, S: {prn['s']}). "
                               "The hour mixes satellites or the PRN column is missing; do not interpret the result as one satellite.")
                elif prn["prn"] != TARGET_PRN:
                    st.warning(f"Channel slot {channel} carries PRN {prn['prn']}, but the model was trained on PRN {TARGET_PRN}.")
                else:
                    st.caption(f"Channel slot {channel} carries PRN {prn['prn']} in both files.")

                st.write(f"**Lock-time check (channel slot {channel}):**")
                lock_l5 = int((l5_df[f"Lock Time-{channel} (s)"] >= 30).sum())
                lock_s = int((s_df[f"Lock Time-{channel} (s)"] >= 30).sum())
                c1, c2 = st.columns(2)
                c1.metric("L5 epochs with lock ≥ 30 s", f"{lock_l5:,} / {len(l5_df):,}")
                c2.metric("S epochs with lock ≥ 30 s", f"{lock_s:,} / {len(s_df):,}")

                pair_key = f"{meta['irnss_week']}:{meta['tow_start']}:{meta['tow_end']}:slot{channel}"
                if pair_key in st.session_state.hour_results:
                    st.warning("An upload for this IRNSST interval and channel slot already exists. Choose whether to replace it.")
                    replace = st.checkbox("Replace the existing result for this hour", key=f"replace_{pair_key}")
                else:
                    replace = True
                if st.button("Run Gated DeltaNet inference and add this hour", type="primary", disabled=not replace):
                    with st.spinner("Loading trained weights and processing this hour..."):
                        result = analyse_hour(l5_df, s_df, get_model(), channel)
                        st.session_state.hour_results[pair_key] = {
                            "meta": meta, "channel": channel, "prn": prn["prn"],
                            "l5_name": l5_file.name, "s_name": s_file.name, **result,
                        }
                    st.success(f"Inference complete: {result['summary']['windows']} windows processed.")
            except Exception as exc:
                st.error(f"Upload validation failed: {exc}")

# ----------------------------------------------------------------------------
# 3. Processed hours
# ----------------------------------------------------------------------------
st.divider()
st.subheader("Processed hours")
results = dict(sorted(st.session_state.hour_results.items(), key=lambda kv: kv[1]["meta"]["start_irnsst"]))
if st.session_state.skipped:
    st.warning(f"{len(st.session_state.skipped)} hour folder(s) were skipped. The other hours were processed normally.")
    st.dataframe(pd.DataFrame(st.session_state.skipped)[["folder", "reason"]], hide_index=True)
if not results:
    st.caption("No hours processed in this session yet.")
else:
    evals = {k: evaluate_state(v["summary"], v["epochs"], thresholds, spike_sigma, min_run) for k, v in results.items()}
    rows = []
    for key, item in results.items():
        m, s = item["meta"], item["summary"]
        rows.append({
            "IRNSST date": m["start_irnsst"].strftime("%Y-%m-%d"),
            "IRNSST start": m["start_irnsst"].strftime("%H:%M:%S"),
            "IRNSST end": m["end_irnsst"].strftime("%H:%M:%S"),
            "IRNSS week": m["irnss_week"], "TOWC start": m["tow_start"],
            "Slot / PRN": f"{item['channel']} / {item['prn'] if item['prn'] is not None else '?'}",
            "Rows": m["rows"], "Windows": s["windows"],
            "Positive windows": s["anomaly_windows"],
            "Max probability": round(s["max_probability"], 4),
            "State": evals[key]["state"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    with st.expander("Calibrate thresholds from quiet hours"):
        st.caption("Select hours you know were geomagnetically quiet (check Kp or Dst for that date; the app cannot know). "
                   "Disturbed and Severe become percentiles of those hours' own values. Use as many quiet hours as you can.")
        st.multiselect("Quiet hours", list(results.keys()), key="quiet_hours",
                       format_func=lambda k: f"{results[k]['meta']['start_irnsst']:%Y-%m-%d %H:%M} IRNSST · slot {results[k]['channel']}")
        pc1, pc2 = st.columns(2)
        pc1.number_input("Disturbed percentile", 50.0, 99.0, step=1.0, key="cal_p_lo")
        pc2.number_input("Severe percentile", 51.0, 100.0, step=1.0, key="cal_p_hi")
        b1, b2, _ = st.columns([1.3, 1, 2])
        b1.button("Set thresholds from selected hours", type="primary", on_click=apply_calibration,
                  disabled=not st.session_state.get("quiet_hours"))
        b2.button("Reset to defaults", on_click=reset_thresholds)
        cal = st.session_state.calibration
        if cal and "error" in cal:
            st.error(cal["error"])
        elif cal:
            if cal["n"] < 5:
                st.warning(f"Only {cal['n']} hour(s) selected. Percentiles from so few hours are unreliable; with fewer than 10, Severe is close to the largest value seen.")
            st.caption("Per-hour values used (S4 is the larger of the L5 and S hourly peaks):")
            show = cal["table"].round(3).rename(columns={"ml_fraction": "positive-window fraction",
                                                         "dstec_tecu": f"sustained |ΔsTEC| ≥ {cal['min_run']} s (TECU)", "s4": "S4 proxy peak"})
            st.dataframe(show, hide_index=True)

    # ------------------------------------------------------------------------
    # 4. Day overview (all processed hours on one real-time axis)
    # ------------------------------------------------------------------------
    st.subheader("Day overview")
    counts = pd.Series([e["state"] for e in evals.values()]).value_counts()
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Hours processed", len(results))
    d2.metric("Positive windows", f"{sum(v['summary']['anomaly_windows'] for v in results.values())} / {sum(v['summary']['windows'] for v in results.values())}")
    d3.metric("Disturbed hours", int(counts.get("Disturbed", 0)))
    d4.metric("Severe hours", int(counts.get("Severe", 0)))
    spans = []
    for sk in st.session_state.skipped:
        if sk.get("start") and sk.get("end"):
            sh = display_shift_seconds({"irnsst_minus_utc_s": irnsst_minus_utc(sk["start"])}, time_scale)
            spans.append((sk["start"] + pd.Timedelta(seconds=sh), sk["end"] + pd.Timedelta(seconds=sh)))
    day_fig = day_figure(results, lambda m: display_shift_seconds(m, time_scale), time_scale, (s4_lo, s4_hi), spans)
    st.caption("Hours join on real time; missing hours stay as gaps (skipped hours with a known time are grey). Red bands are model-positive windows. "
               "The day view is binned to 10 s; the hour tabs below are full 1 Hz. Hours are processed independently, so the background can step at hour boundaries.")
    st.plotly_chart(day_fig)

    selected_key = st.selectbox(
        "Inspect processed hour", list(results.keys()),
        format_func=lambda k: f"{results[k]['meta']['start_irnsst']:%Y-%m-%d %H:%M} IRNSST · slot {results[k]['channel']}",
    )
    item = results[selected_key]
    meta, pred, epochs, summary = item["meta"], item["predictions"], item["epochs"], item["summary"]
    ev = evals[selected_key]
    shift = display_shift_seconds(meta, time_scale)
    intervals = merge_positive_windows(pred)

    # ------------------------------------------------------------------------
    # 4. Evaluated state and diagnostics
    # ------------------------------------------------------------------------
    st.subheader("Selected hour · evaluated state")
    banner = f"Evaluated state: {ev['state']}. Rule-based on the evidence below; thresholds are set in the sidebar."
    (st.success, st.warning, st.error)[ev["level"]](banner)
    st.dataframe(ev["criteria"], hide_index=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("TEC spike epochs", f"{ev['spike_epochs']:,}", help=f"Epochs with |ΔsTEC/σ| ≥ {spike_sigma:g}")
    k2.metric("Model-positive windows", f"{summary['anomaly_windows']} / {summary['windows']}")
    cn0_l5 = epochs["cn0_l5"].mean() if "cn0_l5" in epochs else float("nan")
    cn0_s = epochs["cn0_s"].mean() if "cn0_s" in epochs else float("nan")
    k3.metric("Mean C/N0 L5 (dB-Hz)", f"{cn0_l5:.1f}")
    k4.metric("Mean C/N0 S (dB-Hz)", f"{cn0_s:.1f}")

    tab_tec, tab_sig, tab_geo, tab_rng, tab_data = st.tabs(
        ["TEC and model", "Signal quality", "Geometry and tracking", "Ranging", "Data and export"])
    common = dict(shift_s=shift, scale_label=time_scale)
    with tab_tec:
        st.caption("Red bands mark merged model-positive windows. × markers are epochs beyond the spike threshold.")
        st.plotly_chart(tec_figure(epochs, pred, meta, spike_sigma, **common))
    with tab_sig:
        st.caption("S4 proxy = std/mean of linear C/N0 over 60 s from 1 Hz data. It is not a 50 Hz S4 and underestimates fast fading.")
        fig = signal_figure(epochs, meta, intervals, s4_levels=(s4_lo, s4_hi), **common)
        if fig:
            st.plotly_chart(fig)
        else:
            st.info("No C/N0 columns found for this slot.")
    with tab_geo:
        fig = geometry_figure(epochs, meta, intervals, **common)
        if fig:
            st.plotly_chart(fig)
        else:
            st.info("No geometry or tracking columns found for this slot.")
    with tab_rng:
        st.caption("DR is shown exactly as the receiver reports it. Confirm its definition in the receiver manual before treating it as carrier phase.")
        fig = ranging_figure(epochs, meta, intervals, **common)
        if fig:
            st.plotly_chart(fig)
        else:
            st.info("No ranging columns found for this slot.")
    with tab_data:
        st.dataframe(epochs.head(200), hide_index=True)
        st.caption("Showing the first 200 of the 1 Hz epochs. Download for the full table.")
        stem = f"{meta['start_irnsst']:%Y%m%d_%H%M}_slot{item['channel']}"
        st.download_button("Download window predictions CSV", pred.to_csv(index=False).encode(),
                           file_name=f"irnss_predictions_{stem}.csv", mime="text/csv")
        st.download_button("Download 1 Hz epoch table CSV", epochs.to_csv(index=False).encode(),
                           file_name=f"irnss_epochs_{stem}.csv", mime="text/csv")

    if st.button("Clear all session results"):
        st.session_state.hour_results = {}
        st.session_state.skipped = []
        st.rerun()
    st.caption("All uploaded file bytes and predictions are held only in Streamlit session memory. They are not written to a database or permanent upload folder. Session expiration, server restart, or Clear all session results removes the session-held results.")
