# Phase 1 / inference smoke-test report

## Source materials inspected
- Current Streamlit app pasted in the upload.
- `Copy_of_cap (2)(1).ipynb`, especially cells 8, 13, 14, 15, 16 and 29.
- Supplied Gated DeltaNet, Bi-GRU and TCN weight archives.
- Supplied `15_03_2015.zip` sample and standalone SATB_L5/SATB_S CSV pair.

## Notebook facts reproduced
- Dataset split: paths containing 2015 feed training data; paths containing 2016 feed test data.
- Target PRN defaults to 2.
- Lock condition: both L5 and S-band lock times >= 30 s.
- Cycle-slip step rejection: > 50 m.
- Slant TEC conversion uses 1176.45 MHz, 2492.028 MHz and 40.3.
- Rolling mean/std: 900 samples, `min_periods=60`, reset inside each per-hour processing call.
- Features: scaled background-relative delta-sTEC and its first difference.
- Window: 60 epochs; stride 15; training loop uses `range(0, n_epochs - 60, 15)`.
- StableGatedDeltaNet architecture loaded with strict state-dict matching.

## Weight verification
- Gated DeltaNet state dict loaded successfully with strict=True.
- Parameter count: 788.
- Input tensor shape: `[batch, 60, 2]`.
- Actual model inference on supplied standalone hourly pair produced finite sigmoid probabilities.
- Bi-GRU and TCN archives were inspected; not wired into this first implementation.

## Supplied ZIP inspection
- 106 IRNSS hour folders and 106 L5/S file pairs indexed.
- All 106 folders contain one L5 and one S file.
- 100 hours: 3,600 aligned one-second rows, 236 windows each.
- 1 hour: 143 aligned rows, 6 windows (partial-hour support).
- 5 hours blocked by strict validation:
  - MONDAY hour 05: first measurement row occurs before the header; the notebook's own `read_csv(usecols=...)` parser rejects this file. The app intentionally does not auto-repair it.
  - WEDNESDAY hour 02: TOWC jump from 267315 to 267846.
  - WEDNESDAY hour 06: TOWC gaps from 281350 to 281438 and 283269 to 283323.
  - WEDNESDAY hour 12: TOWC jump from 303328 to 303456.
  - THURSDAY hour 03: TOWC gaps from 357523 to 357576 and 357576 to 357578.
- The folder date `15_03_2015` is treated as the Sunday week anchor. The MONDAY folder maps to 16_03_2015; this is consistent with the sample's TOWC progression.
- CSV `Week no` is 812, which is a 10-bit GPS week value. Resolved against the folder anchor, it becomes full GPS week 1836; `TOWC=86400` gives GPS time 2015-03-16 00:00:00. GPS time is not UTC.

## Exact preprocessing comparison
For a valid 3,600-row hour, the new pipeline's generated windows were compared with a direct reproduction of notebook cell 8. The arrays were exactly equal (`236 x 60 x 2`, maximum absolute difference 0.0). The packaged weight archive loaded strictly (788 parameters), and inference returned finite sigmoid probabilities for all 236 windows.

## Execution checks
- Python syntax compilation passed for `app.py` and `navic_pipeline.py`.
- Full Streamlit UI launch was not performed in this environment because Streamlit is not installed in the execution runtime.
- GitHub/Streamlit Cloud deployment and large-archive memory behavior remain to be tested in the user's repository.
