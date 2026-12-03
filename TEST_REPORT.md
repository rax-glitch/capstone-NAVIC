# Test report

- Confirmed supplied L5 and S CSVs each parse as 3,600 rows and 126 columns.
- Confirmed both contain `TOWC`, `Week no`, `PR-2 (m)`, and `Lock Time-2 (s)`.
- Confirmed supplied pair has constant receiver Week no 812 and TOWC 86400–89999.
- Confirmed TOWC arrays match exactly, are strictly increasing, and contain no duplicates.
- Confirmed 10-bit week 812 resolves uniquely to full GPS week 1836 within the known 2015–2016 project period; start is 2015-03-16 00:00:00 GPS time.
- Confirmed notebook preprocessing parameters are copied from `process_single_hour()` in the supplied notebook: PRN 2, lock ≥30 s, >50 m jump rejection, rolling 900/min_periods 60, 60-sample windows, stride 15.
- App and pipeline syntax compilation is tested separately. Runtime Streamlit UI test requires Streamlit installation.
