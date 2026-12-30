# Week 1 Report — Data Engineering, Feature Pipeline & Memory Audit

- **Rows Built:** `45,593` orders × `88` features in `6.77s` (< 90s SLA)
- **Time-Based Split (Zero Date Overlap):** Train `31,476` | Val `6,995` | Test `7,122`
- **Memory Optimisation:** `51.96 MB` → `16.68 MB` (**67.9% saving**, target ≥ 60%)
- **SLA Breach Rate (`delay_min > 10`):** `37.27%`
- **Leakage Guard:** All rolling windows (`kitchen_load_30m`, `zone_orders_60m`) use `closed='left'`; rider speed and 30-day refunds use `pd.merge_asof(..., direction='backward', allow_exact_matches=False)`.
- **Banned Pandas Patterns:** `0` (no `iterrows`, `itertuples`, or `apply(axis=1)`).