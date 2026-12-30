# Zomato OrderPulse — Final Technical Report (v1.0)

**Programme:** Advanced AI/ML Internship Capstone — Customer Experience AI, Zomato  
**Author:** Akshit Raj  
**Date:** December 2026

---

## 1. Executive Summary
**Zomato OrderPulse** unifies a vectorised Pandas logistics feature pipeline (`45,593` orders), a multi-input PyTorch risk engine (`OrderPulseNet` with entity embeddings, dense `BatchNorm1d`, and multilingual MiniLM kitchen-note embeddings), a hybrid FAISS + BM25 Zomato policy RAG index (`45` SOP clauses), and a LangGraph autonomous resolution agent guarded by deterministic refund ceilings and prompt-injection filters—all served via async FastAPI.

## 2. Headline Results vs. PRD Targets
| Pillar | Metric | PRD Target | Measured | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Data & Memory** | Feature Pipeline Runtime / Memory Saving | < 90 s / >= 60% | **6.77 s / 67.9%** (`51.96 -> 16.68 MB`) | PASS |
| **OrderPulseNet** | Delay MAE (vs LightGBM `2.9214 min`) | <= 4.0 min (>=8% gain) | **2.0645 min** (**29.3% better**) | PASS |
| **OrderPulseNet** | Delay RMSE / SLA-Breach PR-AUC | <= 6.0 min / >= 0.70 | **2.6092 min / 0.9632** | PASS |
| **Calibration** | ECE (10 bins, `T=1.0774`) / F1 at `tau*=0.24` | <= 0.05 / >= 0.65 | **0.0369 / 0.8479** | PASS |
| **Business KPI** | North Star Net Refund Cost Savings / 1k Orders | >= 20% | **57.4%** (`₹33,027 -> ₹14,082`) | PASS |
| **Business KPI** | Proactive Notification Rate | >= 70% (Stretch 85%) | **97.3%** | PASS (Stretch) |
| **Policy RAG** | 60-Query Recall@3 (`alpha=0.7`, FAISS + BM25) | >= 0.90 | **0.9167** (beats dense-only `0.8333`) | PASS |
| **Agent & Safety** | Tool-Call Accuracy / Policy Compliance | >= 90% / 100% | **100.0% / 100.0%** | PASS |
| **Agent & Safety** | Refund Leakage / Prompt-Injection Block (40) | ₹0 / 100% | **₹0 / 100.0%** | PASS |
| **Agent & Safety** | Correct Escalation Rate (High-Value > ₹2,500) | >= 95% | **100.0%** | PASS |
| **Latency SLA** | Single-Order CPU Risk P95 / Agent P95 | < 40 ms / < 3.5 s | **6.235 ms / 819.23 ms** | PASS |

## 3. Architecture Decision Records (ADRs)
1. **ADR-001 (Strict Leakage-Free `closed='left'` & `merge_asof`):** Trailing 30-min kitchen load and 60-min zone density use `closed='left'`, while rider speed and 30-day refund history use backward `pd.merge_asof(..., allow_exact_matches=False)`.
2. **ADR-002 (Deterministic `RefundCeilingGuard`):** Final wallet credits are always computed in Python as `min(proposed, clause_cap, 0.5 * order_value, tier_cap)` with mandatory escalation for orders `> ₹2,500` or repeat claimers (`> 4` in 30d), guaranteeing `₹0` refund leakage.
3. **ADR-003 (Pre-Loaded Multilingual Embedder in `HybridRetriever.load()`):** Eagerly loading `paraphrase-multilingual-MiniLM-L12-v2` once during startup eliminated concurrent model-loading memory spikes under 50-user async load testing.

## 4. Limitations & Future Work
- Local benchmark uses a physics-faithful seeded Indian food-delivery generator matching the 45,593-row Kaggle schema and 12 Zomato SOP files; dropping the raw Kaggle CSV into `data/raw/` works seamlessly.
- Future extensions: conformal prediction intervals on delay, Prometheus latency histograms, and live Kafka GPS ingestion.