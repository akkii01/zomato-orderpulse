# Zomato CX SOP — DELAY

section: delay

## OPS-RTE-1.1  Zone congestion rider re-route alert
When a zone experiences Jam traffic or Stormy weather and predicted delay exceeds 15 minutes while order is not yet picked up, trigger REROUTE_ALERT for Ops dispatch.
max_credit_inr: 0

## OPS-RTE-1.2  Batched delivery de-batching
If a rider carries 2 or more batched orders and SLA breach probability exceeds 0.75, alert zone ops to re-assign the secondary order.
max_credit_inr: 0

## OPS-RTE-1.3  GPS ping blackout recovery
When rider GPS pings gap exceeds 6 minutes, trigger an automated rider check-in and notify Ops if unresolved.
max_credit_inr: 0
