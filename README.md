# NavIC / IRNSS Research Workbench — ZIP ingestion + Gated DeltaNet

## Files
- `app.py`: Streamlit interface for indexing dataset ZIPs, choosing date/weekday/hour folders, validating pairs and running inference.
- `navic_pipeline.py`: ZIP indexing, strict validation, notebook-faithful preprocessing and the notebook's StableGatedDeltaNet architecture.
- `requirements.txt`: runtime dependencies.
- `.streamlit/config.toml`: raises Streamlit's per-file upload limit to 500 MB.
- `gated_deltanet_weights.pth.zip`: your supplied trained Gated DeltaNet state_dict archive, included beside the app.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Commit all four files (including `.streamlit/config.toml`) to the same GitHub repository. The supplied `gated_deltanet_weights.pth.zip` is already included beside `app.py`. Keep it in the same folder when deploying; you can also upload a replacement weight file in the app sidebar.

## Dataset ZIP layout expected
The archive can contain additional parent folders. The indexer looks for:
`<DD_MM_YYYY>/IRNSS_Parameters/<WEEKDAY>/<0..23>/SATB_L5.csv`
and the matching `SATB_S.csv`.

The date folder is treated as the week anchor. Weekday offsets are Sunday=0 through Saturday=6. This matches the supplied sample where `15_03_2015` is a Sunday anchor and `MONDAY` corresponds to the following calendar day. The anchor year is used for the notebook's 2015 training / 2016 testing partition.

Only IRNSS SATB_L5/SATB_S files are read. Other CSVs in the ZIP are left untouched and are not fed to the model.

## Preprocessing reproduced from notebook cell 8
- PRN 2 by default; selectable PRN must have `PR-<n> (m)` and `Lock Time-<n> (s)` columns in both files.
- Frequencies 1176.45 MHz and 2492.028 MHz.
- Lock threshold >=30 seconds on both bands.
- Pseudorange difference, >50 m step filter, linear interpolation, backfill and forward fill.
- sTEC conversion using the notebook dispersion factor.
- 900-sample rolling mean/std, `min_periods=60`, reset independently for each hour.
- `delta_sTEC / (rolling_std + 1e-4)` and its first difference.
- 60-sample windows, stride 15, matching `np.arange(0, n_epochs - 60, 15)`.
- Strict state-dict loading of the notebook's StableGatedDeltaNet; sigmoid probability and 0.5 classification threshold.

## Important data-integrity behavior
- No automatic sorting, timestamp deduplication, TOWC interpolation, or choosing between duplicate files.
- TOWC duplicates, out-of-order values, L5/S row misalignment, non-contiguous one-second epochs, malformed headers, missing PRN columns, and ambiguous folder duplicates block inference.
- Files with a data row before the header are not auto-repaired: the notebook's original `read_csv(usecols=...)` parser rejects that format. The app reports the affected hour so it can be reconciled explicitly.
- Missing/blank PR and lock values are reported. Preprocessing follows the notebook's numeric conversion, lock fill, and PR-difference interpolation rules.

## Temporary data
Uploaded ZIP bytes and prediction results are kept in Streamlit session state only. `Clear temporary dataset`, session expiry, or a hosting process restart clears the in-session data. No Supabase or persistent database is used.

## Hosting note
The supplied sample ZIP is about 324 MB compressed and expands to about 1.39 GB. The configured upload limit is 500 MB, but the hosting service's RAM, request timeout and storage limits still apply. For cloud deployment, split a very large dataset into smaller week-level ZIPs if necessary. The app indexes archive entries and reads only the selected hour's two SATB files; it does not extract the full archive to persistent disk.
