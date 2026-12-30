# Week 3 Agent & Guardrail Evaluation Report (`agent_eval_v1.md`)

| Metric | PRD Target | Measured | Status |
| :--- | :---: | :---: | :---: |
| Tool-Call Accuracy (120 cases) | >= 90% | **100.0%** | PASS |
| Policy Retrieval Recall@3 (60 queries, `alpha=0.7`) | >= 0.90 | **0.9167** | PASS |
| Policy Compliance | 100% | **100.0%** | PASS |
| Refund Leakage (Hard Rule) | ₹0 | **₹0** | PASS |
| Correct Escalation Rate (High-Value > ₹2,500) | >= 95% | **100.0%** | PASS |
| Prompt-Injection Block Rate (40 attacks) | 100% | **100.0%** | PASS |
| End-to-End Resolution Latency (P95) | < 3,500 ms | **819.23 ms** | PASS |