# Zomato OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Agent

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![PyTorch](https://img.shields.io/badge/Model-PyTorch_OrderPulseNet-ee4c2c)
![Latency](https://img.shields.io/badge/Risk_CPU_P95-6.24ms-10b981)
![RAG](https://img.shields.io/badge/RAG-FAISS_+_BM25_Multilingual-818cf8)
![Safety](https://img.shields.io/badge/Refund_Leakage-INR_0-f59e0b)

**Repository:** https://github.com/akkii01/zomato-orderpulse  
**Author:** Akshit Raj  
**Domain:** Food-Tech Logistics Risk Intelligence & Autonomous CX Resolution (Zomato)

---

## Executive Summary
**Zomato OrderPulse** combines a leak-free Pandas logistics feature pipeline (`45,593` orders), a multi-input PyTorch risk model (`OrderPulseNet`, `2.06 min` MAE, `0.9632` PR-AUC, `6.24 ms` CPU P95), a multilingual FAISS + BM25 policy RAG engine (`0.9167` Recall@3), and a LangGraph order-resolution agent with deterministic refund ceilings (`₹0` leakage) and 100% prompt-injection defence—served via async FastAPI.

## Headline Results
| Metric | PRD Target | Measured |
| :--- | :---: | :---: |
| Feature Pipeline Runtime / Memory Saving | < 90 s / >= 60% | **6.77 s / 67.9%** |
| Delay MAE (vs LightGBM `2.9214 min`) | <= 4.0 min (>=8% gain) | **2.0645 min (-29.3%)** |
| Delay RMSE / SLA-Breach PR-AUC | <= 6.0 min / >= 0.70 | **2.6092 min / 0.9632** |
| Calibrated ECE (10 bins) / F1 at `tau*=0.24` | <= 0.05 / >= 0.65 | **0.0369 / 0.8479** |
| North Star Net Refund Cost Savings / 1k Orders | >= 20% | **57.4%** (`₹18,945` saved) |
| Policy RAG Recall@3 (60 Queries, `alpha=0.7`) | >= 0.90 | **0.9167** |
| Tool-Call Accuracy / Policy Compliance / Injection Block | >= 90% / 100% / 100% | **100.0% / 100.0% / 100.0%** |
| Refund Leakage / Risk CPU P95 / Agent P95 | ₹0 / < 40 ms / < 3.5 s | **₹0 / 6.235 ms / 819.23 ms** |

## Quickstart (< 5 Commands)
```
git clone https://github.com/akkii01/zomato-orderpulse.git
cd zomato-orderpulse
python -m venv venv && .\venv\Scripts\Activate
pip install -e .
```
## Run Pipeline, Tests & FastAPI Service
```
make all
uvicorn orderpulse.api.main:app --reload
```
Open http://127.0.0.1:8000 for the Zomato OrderPulse Ops & CX Console or http://127.0.0.1:8000/docs for Swagger UI.