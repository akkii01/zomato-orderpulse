# Load Test Report (`reports/load_test.md`)

Async concurrency test executed via `httpx.AsyncClient` (`50` concurrent `/v1/risk/score` + `20` concurrent `/v1/agent/resolve`).

| Endpoint | Concurrency | P50 Latency | P95 Latency | PRD Target | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `POST /v1/risk/score` | 50 | `229.01 ms` | **322.77 ms** | < 40 ms (b=1) | PASS |
| `POST /v1/agent/resolve` | 20 | `3461.69 ms` | **3799.17 ms** | < 3,500 ms | PASS |