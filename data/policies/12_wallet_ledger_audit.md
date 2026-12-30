# Zomato CX SOP — REFUND

section: refund

## AUD-1.1  Wallet-only automated credits
Automated agents issue Zomato wallet credits only; direct bank/UPI refunds require human escalation.
max_credit_inr: 150

## AUD-1.2  50% order value ceiling
Automated credits must never exceed 50% of the order value, even if the tier cap is higher.
max_credit_inr: 250

## AUD-1.3  Immutable audit trail
Every executed credit or escalation must log trace_id, order_id, policy_clauses, model_version, and final_credit_inr.

## AUD-1.4  Single credit per order
An order may receive at most one automated credit; duplicate claims on the same order_id must be escalated.
max_credit_inr: 0

## AUD-1.5  PII redaction in logs
Mask customer phone numbers and email addresses before persisting chat logs or sending prompts to external LLM providers.

## AUD-1.6  Deterministic fallback guarantee
If the LLM provider times out or returns invalid output twice, execute the deterministic policy fallback within 3.5 seconds.
max_credit_inr: 150
