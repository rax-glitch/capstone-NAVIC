NavIC Research Workbench — Phase 1
What is included
- Two upload modes: daily ZIP and individual-hour upload.
- Individual-hour mode: select hour 0–23 and upload one SATB_L5.csv plus one SATB_S.csv pair.
- Multiple hours can be accumulated in one Streamlit session; partial days are supported.
- Duplicate-hour replacement requires explicit confirmation.
- ZIP files are read in memory (not extracted to permanent disk). Hours are identified from hour folders (00–`23`, hour_00, etc.) or hour-bearing filenames.
- Validation checks required TOWC/PR/lock columns for the selected PRN, numeric data, duplicate or out-of-order TOWC, L5/S-band TOWC alignment, time gaps, and expected hourly row count.
- Uploaded bytes live in Streamlit session state only. There is no Supabase or permanent database.
ZIP layout
Recommended layout:
observation_day.zip
├── 00/
│   ├── SATB_L5.csv
│   └── SATB_S.csv
├── 01/
│   ├── SATB_L5.csv
│   └── SATB_S.csv
└── ...
A filename layout such as SATB_L5_07.csv and SATB_S_07.csv is also supported. The hour must be unambiguous.
Run locally
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
Important scientific notes
The notebook's training code calls process_single_hour() separately for each hourly file pair. Its 900-sample rolling mean and standard deviation are therefore recalculated independently for each hour. The dashboard must preserve that boundary behavior in the inference stage.

The notebook uses PRN 2 by default, a 60-sample model window, and stride 15. The current Phase 1 app deliberately stops after ingestion and validation; it does not run model inference or display synthetic physical diagnostics. In the notebook's window loop, range(0, n_epochs - window_len, stride) yields 236 windows for a complete 3,600-row hour (not 237), because the stop endpoint is exclusive.

The previous pasted dashboard code generated synthetic/fallback sTEC, S4, DOP, and position-error values and used a handcrafted score instead of the trained Gated DeltaNet. Those calculations are intentionally not carried forward as scientific results. Model integration and validated physical diagnostics are a later phase.
Temporary data lifecycle
Files are retained in Streamlit's per-session state so that adding another hour does not discard previously uploaded hours. They are not written to a database or permanent application folder. They are cleared when the user clicks Clear all uploaded hours; otherwise they remain associated with the live Streamlit session until that session ends or the hosting process restarts. A restart can discard unfinished uploads, so researchers should keep their original CSVs.
