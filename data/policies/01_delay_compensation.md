# Zomato CX SOP — DELAY

section: delay

## CX-REF-2.1  Minor delay notification (5-15 min)
If an order is delayed between 5 and 15 minutes past the promised ETA, send a proactive apology and revised ETA. No wallet credit is issued for delays under 15 minutes.
max_credit_inr: 0

## CX-REF-2.2  Proactive high-risk delay alert
When live SLA breach probability is at least 0.60 and predicted delay exceeds 12 minutes, notify the customer before the promised ETA with an updated arrival window.
max_credit_inr: 50

## CX-REF-2.3  Delay compensation
If an order is delivered more than 15 minutes after the promised ETA due to reasons not caused by the customer, the customer is eligible for a Zomato credit of up to 20% of the order value, capped at ₹150 per order.
max_credit_inr: 150

## CX-REF-2.4  Severe delay (>35 min)
For delays exceeding 35 minutes without customer fault, non-Gold customers may receive up to 35% of order value capped at ₹150; orders above ₹2,500 must be escalated to human CX Ops.
max_credit_inr: 150
