# Week 2 Report — OrderPulseNet, Calibration & Business Cost Optimisation

| Metric | PRD Target | Measured (Test Set) | Status |
| :--- | :---: | :---: | :---: |
| Delay MAE | <= 4.0 min | **2.0645 min** (29.3% better than LightGBM `2.9214`) | PASS |
| Delay RMSE | <= 6.0 min | **2.6092 min** | PASS |
| SLA-Breach PR-AUC | >= 0.70 | **0.9632** | PASS |
| F1 at Optimal tau* (`0.24`) | >= 0.65 | **0.8479** | PASS |
| Calibrated ECE (10 bins, `T=1.08`) | <= 0.05 | **0.0369** (was `0.0365`) | PASS |
| North Star Net Refund Cost Savings | >= 20% | **57.4%** (`₹18,945` / 1k orders) | PASS |
| Proactive Notification Rate | >= 70% | **97.3%** | PASS |
| Single-Order CPU Latency (P95) | < 40 ms | **6.235 ms** (`P50=1.75 ms`) | PASS |