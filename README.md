# NavIC Research Workbench — individual hourly uploads

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Upload one matching hourly `SATB_L5` and `SATB_S` CSV pair at a time. The app reads `Week no` and `TOWC`, resolves the receiver's 10-bit GPS week against the known 2015–2016 project period, and displays the inferred GPS date/time. No date or hour entry is normally required.

The app validates required PRN-2 fields, duplicate timestamps, strict ordering, exact L5/S TOWC equality, and missing epochs. It does not sort, deduplicate, or silently discard ambiguous records. It then reproduces the notebook's `process_single_hour()` preprocessing and runs the supplied Gated DeltaNet weights.

## Important

- Timestamp display is GPS time, not UTC. A UTC conversion must apply the correct leap-second offset for the inferred date.
- 10-bit GPS week resolution relies on the known 2015–2016 dataset period. If the week cannot be uniquely resolved, processing stops.
- The 2015 training / 2016 testing split is not changed. Uploading 2016 data to this inference dashboard does not itself constitute a benchmark evaluation unless ground-truth labels are available.
- Uploaded bytes and results are held in Streamlit session state only. They are not saved to a database or permanent directory. They disappear when the session expires, the app/server restarts, or the user clears session results.
- This is a local-first app. A Streamlit Cloud instance cannot access the user's local `D:` drive.
