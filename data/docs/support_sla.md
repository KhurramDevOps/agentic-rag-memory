# Customer Support SLA & Escalation Matrix (Doc ID: SLA-305)

## 1. Severity Definitions & Response Times
- Severity 1 (`SEV-1` Critical Outage): Complete production service down. Initial response within 15 minutes; updates every 30 minutes.
- Severity 2 (`SEV-2` High Impact): Core feature degraded with no workaround. Initial response within 1 hour.
- Severity 3 (`SEV-3` Normal): Minor bug or billing question. Initial response within 4 business hours.

## 2. On-Call Escalation Path
If a `SEV-1` ticket (`INC-CRITICAL`) is unacknowledged for 10 minutes, PagerDuty automatically escalates to the Principal Site Reliability Engineer on duty.
