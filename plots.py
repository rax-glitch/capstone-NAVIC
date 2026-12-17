from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

C_L5, C_S, C_NEUTRAL, C_ALERT = "#0F766E", "#6366F1", "#94A3B8", "#E5484D"
C_PROB = "#F59E0B"   # model output: its own colour so it never reads as the S band
TEXT, MUTED, GRID = "#16211F", "#5E6E69", "rgba(100,116,110,0.14)"
FONT = "Inter, system-ui, sans-serif"


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def towc_to_time(towc, meta: dict, shift_s: int = 0) -> pd.DatetimeIndex:
    """TOWC -> datetime on the chosen display scale (IRNSST + shift_s)."""
    delta = np.asarray(towc, dtype=np.int64) - meta["tow_start"] + shift_s
    return pd.Timestamp(meta["start_irnsst"]) + pd.to_timedelta(delta, unit="s")


def merge_positive_windows(pred: pd.DataFrame) -> list[list[int]]:
    """Merge overlapping/adjacent model-positive windows into [start_towc, end_towc] intervals."""
    pos = pred.loc[pred["prediction"] == 1, ["start_towc", "end_towc"]].sort_values("start_towc")
    merged: list[list[int]] = []
    for s, e in pos.itertuples(index=False):
        if merged and s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], int(e))
        else:
            merged.append([int(s), int(e)])
    return merged


def _shade(fig, intervals, meta, shift_s):
    for s, e in intervals:
        x0, x1 = towc_to_time([s, e], meta, shift_s).to_pydatetime()
        fig.add_vrect(x0=x0, x1=x1, fillcolor=C_ALERT, opacity=0.09, line_width=0, layer="below", row="all", col=1)


def _finish(fig, n_rows, scale_label, height_per_row):
    fig.update_xaxes(showgrid=True, gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED, size=11))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED, size=11))
    fig.update_xaxes(title_text=f"Time ({scale_label})", title_font=dict(color=MUTED, size=12), row=n_rows, col=1)
    fig.update_layout(
        height=max(300, height_per_row * n_rows + 90), hovermode="x unified",
        font=dict(family=FONT, color=TEXT, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=GRID, font=dict(family=FONT, size=12)),
        margin=dict(l=55, r=20, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=12), itemsizing="constant"),
    )
    return fig


def stacked_figure(epochs, meta, rows, intervals=None, shift_s=0, scale_label="IRNSST", height_per_row=185,
                   x_intervals=None, grey_spans=None, rangeslider=False):
    """Shared-x stack. Row keys: title, series [(col, label, color)], optional hlines, step, markers, yrange,
    and optional data/x_col (or a ready-made x) when the row lives on a different time base (e.g. model windows).

    Rows whose columns are all missing are skipped. Returns None if nothing can be drawn.
    """
    def src(r):
        return r.get("data", epochs)

    rows = [r for r in rows if any(c in src(r) and src(r)[c].notna().any() for c, _, _ in r["series"])]
    if not rows:
        return None
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, subplot_titles=[r["title"] for r in rows],
                        vertical_spacing=min(0.07, 0.6 / len(rows)))
    fig.for_each_annotation(lambda a: a.update(x=0, xanchor="left", font=dict(size=13, color=TEXT)))
    seen: set[str] = set()
    for i, r in enumerate(rows, start=1):
        df = src(r)
        x = pd.DatetimeIndex(r["x"]) if "x" in r else towc_to_time(df[r.get("x_col", "TOWC")], meta, shift_s)
        for col, label, color in r["series"]:
            if col not in df or not df[col].notna().any():
                continue
            fig.add_trace(go.Scatter(
                x=x, y=df[col], name=label, mode="lines", legendgroup=label, showlegend=label not in seen,
                line=dict(color=color, width=1.6 if not r.get("fill") else 1.8, shape="hv" if r.get("step") else "linear"),
                **({"fill": "tozeroy", "fillcolor": _rgba(color, 0.18)} if r.get("fill") else {}),
            ), row=i, col=1)
            seen.add(label)
        for mask_col, y_col, label, color in r.get("markers", []):
            if mask_col in df and y_col in df and df[mask_col].any():
                m = df[mask_col].to_numpy(dtype=bool)
                fig.add_trace(go.Scatter(
                    x=x[m], y=df.loc[m, y_col], mode="markers", name=label, legendgroup=label,
                    showlegend=label not in seen, marker=dict(color=color, size=7, symbol="x", line=dict(width=1.5)),
                ), row=i, col=1)
                seen.add(label)
        for y, text in r.get("hlines", []):
            fig.add_hline(y=y, line_dash="dash", line_width=1, line_color=C_NEUTRAL,
                          annotation_text=text, annotation_position="top right",
                          annotation_font=dict(size=10, color=MUTED), row=i, col=1)
        if "yrange" in r:
            fig.update_yaxes(range=r["yrange"], row=i, col=1)
    if intervals:
        _shade(fig, intervals, meta, shift_s)
    for spans, color, opacity in ((x_intervals, C_ALERT, 0.09), (grey_spans, "#808080", 0.22)):
        for x0, x1 in spans or []:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=opacity, line_width=0, layer="below", row="all", col=1)
    _finish(fig, len(rows), scale_label, height_per_row)
    if rangeslider:
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.05), row=len(rows), col=1)
    return fig


def tec_figure(epochs, pred, meta, k_sigma, shift_s=0, scale_label="IRNSST"):
    """sTEC + background + spikes, scaled deviation, model probability and logit; positive windows shaded."""
    ep = epochs.assign(spike=epochs["scaled_delta_sTEC"].abs() >= k_sigma)
    return stacked_figure(
        ep, meta, intervals=merge_positive_windows(pred), shift_s=shift_s, scale_label=scale_label, height_per_row=195,
        rows=[
            {"title": "sTEC (TECU)", "series": [("sTEC", "sTEC (cleaned)", C_L5), ("sTEC_background", "900 s background", "#64748B")],
             "markers": [("spike", "sTEC", f"|z| ≥ {k_sigma:g}σ", C_ALERT)]},
            {"title": "ΔsTEC / σ", "series": [("scaled_delta_sTEC", "scaled ΔsTEC", C_L5)],
             "hlines": [(k_sigma, f"+{k_sigma:g}σ"), (-k_sigma, f"−{k_sigma:g}σ")]},
            {"title": "P(anomaly)", "data": pred, "x_col": "start_towc", "step": True, "yrange": [-0.02, 1.02],
             "fill": True, "series": [("probability", "model probability", C_PROB)], "hlines": [(0.5, "threshold 0.5")]},
            {"title": "Model logit", "data": pred, "x_col": "start_towc", "step": True,
             "series": [("logit", "model logit", C_PROB)], "hlines": [(0, "logit 0 = p 0.5")]},
        ],
    )


def signal_figure(epochs, meta, intervals, s4_levels=(0.3, 0.6), shift_s=0, scale_label="IRNSST"):
    return stacked_figure(epochs, meta, intervals=intervals, shift_s=shift_s, scale_label=scale_label, rows=[
        {"title": "C/N0 (dB-Hz)", "series": [("cn0_l5", "L5", C_L5), ("cn0_s", "S", C_S)]},
        {"title": "S4 proxy (1 Hz)", "series": [("s4_l5", "L5", C_L5), ("s4_s", "S", C_S)],
         "hlines": [(s4_levels[0], f"{s4_levels[0]:g}"), (s4_levels[1], f"{s4_levels[1]:g}")]},
    ])


def geometry_figure(epochs, meta, intervals, shift_s=0, scale_label="IRNSST"):
    return stacked_figure(epochs, meta, intervals=intervals, shift_s=shift_s, scale_label=scale_label, rows=[
        {"title": "Elevation (°)", "series": [("el", "elevation", C_NEUTRAL)]},
        {"title": "Azimuth (°)", "series": [("az", "azimuth", C_NEUTRAL)]},
        {"title": "Doppler (Hz)", "series": [("doppler_l5", "L5", C_L5), ("doppler_s", "S", C_S)]},
        {"title": "Lock time (s)", "series": [("lock_l5", "L5", C_L5), ("lock_s", "S", C_S)], "hlines": [(30, "30 s lock mask")]},
        {"title": "Reject code", "series": [("reject_l5", "L5", C_L5), ("reject_s", "S", C_S)], "step": True},
        {"title": "Tracking status", "series": [("track_l5", "L5", C_L5), ("track_s", "S", C_S)], "step": True},
    ])


def ranging_figure(epochs, meta, intervals, shift_s=0, scale_label="IRNSST"):
    ep = epochs.assign(slip_marker=epochs["slip"])
    return stacked_figure(ep, meta, intervals=intervals, shift_s=shift_s, scale_label=scale_label, rows=[
        {"title": "PR L5 − S (m)", "series": [("pr_diff_raw", "raw", C_NEUTRAL), ("pr_diff_clean", "cleaned", C_L5)],
         "markers": [("slip_marker", "pr_diff_raw", "jump > 50 m", C_ALERT)]},
        {"title": "Pseudorange − first (m)", "series": [("pr_rel_l5", "L5", C_L5), ("pr_rel_s", "S", C_S)]},
        {"title": "Receiver DR − first (m, definition unverified)", "series": [("dr_rel_l5", "L5", C_L5), ("dr_rel_s", "S", C_S)]},
    ])


DAY_BIN_S = 10


def _bin_hour(ep: pd.DataFrame, n: int = DAY_BIN_S) -> pd.DataFrame:
    """Downsample 1 Hz epochs to n-second bins for the day view (mean; max for S4 so peaks survive)."""
    agg = {"TOWC": "first"}
    for col, how in (("sTEC", "mean"), ("sTEC_background", "mean"), ("cn0_l5", "mean"), ("cn0_s", "mean"),
                     ("s4_l5", "max"), ("s4_s", "max")):
        if col in ep:
            agg[col] = how
    return ep.groupby(np.arange(len(ep)) // n).agg(agg)


def day_figure(results: dict, shift_fn, scale_label="IRNSST", s4_levels=(0.3, 0.6), skipped_spans=()):
    """All processed hours on one real-time axis. Missing hours stay as gaps (lines break; skipped hours are grey)."""
    hours = sorted(results.values(), key=lambda r: r["meta"]["start_irnsst"])
    ep_parts, win_parts, red = [], [], []
    prev_end = None
    for r in hours:
        meta, sh = r["meta"], shift_fn(r["meta"])
        t0 = towc_to_time([meta["tow_start"]], meta, sh)[0]
        t1 = towc_to_time([meta["tow_end"]], meta, sh)[0]
        if prev_end is not None and (t0 - prev_end) > pd.Timedelta(seconds=2 * DAY_BIN_S):
            ep_parts.append(pd.DataFrame({"time": [prev_end + pd.Timedelta(seconds=DAY_BIN_S)]}))
            win_parts.append(pd.DataFrame({"time": [prev_end + pd.Timedelta(seconds=DAY_BIN_S)]}))
        b = _bin_hour(r["epochs"])
        b["time"] = towc_to_time(b["TOWC"], meta, sh)
        ep_parts.append(b)
        w = r["predictions"][["start_towc", "probability"]].copy()
        w["time"] = towc_to_time(w["start_towc"], meta, sh)
        win_parts.append(w)
        for s_, e_ in merge_positive_windows(r["predictions"]):
            red.append(tuple(towc_to_time([s_, e_], meta, sh).to_pydatetime()))
        prev_end = t1
    day, win = pd.concat(ep_parts, ignore_index=True), pd.concat(win_parts, ignore_index=True)
    rows = [
        {"title": "sTEC (TECU)", "data": day, "x": day["time"],
         "series": [("sTEC", "sTEC (cleaned)", C_L5), ("sTEC_background", "900 s background", "#64748B")]},
        {"title": "P(anomaly)", "data": win, "x": win["time"], "step": True, "yrange": [-0.02, 1.02],
         "fill": True, "series": [("probability", "model probability", C_PROB)], "hlines": [(0.5, "threshold 0.5")]},
        {"title": "S4 proxy (1 Hz)", "data": day, "x": day["time"],
         "series": [("s4_l5", "L5", C_L5), ("s4_s", "S", C_S)],
         "hlines": [(s4_levels[0], f"{s4_levels[0]:g}"), (s4_levels[1], f"{s4_levels[1]:g}")]},
        {"title": "C/N0 (dB-Hz)", "data": day, "x": day["time"],
         "series": [("cn0_l5", "L5", C_L5), ("cn0_s", "S", C_S)]},
    ]
    return stacked_figure(pd.DataFrame(), None, rows, scale_label=scale_label, height_per_row=190,
                          x_intervals=red, grey_spans=list(skipped_spans), rangeslider=True)
