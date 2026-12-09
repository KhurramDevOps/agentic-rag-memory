# Production Deployment & Rollback Runbook (Doc ID: OPS-612)

## 1. Release Windows
Standard production deployments occur Tuesday through Thursday between 10:00 UTC and 15:00 UTC. Friday deployments are frozen unless authorized under emergency hotfix protocol `OPS-HOTFIX-9`.

## 2. Automated Rollback Triggers
Canary deployments route 5% of live traffic to the new build for 15 minutes. If HTTP 5xx error rates exceed 1.5% or p95 latency crosses 450 ms, ArgoCD triggers an automatic rollback.
