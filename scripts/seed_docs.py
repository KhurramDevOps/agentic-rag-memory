"""Generate 6 structured knowledge-base documents in data/docs/."""

from pathlib import Path

DOCS: dict[str, str] = {
    "security_policy.md": """# Enterprise Information Security Policy (Doc ID: SEC-901)

## 1. Access Control & Authentication
All production servers, cloud consoles, and internal databases require hardware-backed Multi-Factor Authentication (MFA). SSH access using static passwords is strictly prohibited under control SEC-901-A.

## 2. API Key & Credential Rotation
Service accounts and external API tokens (including Gemini, Stripe, and AWS IAM keys) must be rotated every 90 days using HashiCorp Vault. Emergency revocation must be completed within 15 minutes of a suspected leak.

## 3. Data Encryption Standards
All customer records stored at rest must use AES-256 encryption. Data in transit across public networks must enforce TLS 1.3 or higher.
""",
    "api_architecture.md": """# Nexus Core API & Rate Limit Specification (Doc ID: API-774)

## 1. Authentication & Headers
Every REST request to `https://api.nexuscore.internal/v2` must include the `X-Nexus-Client-ID` header and a Bearer JWT token expiring after 3600 seconds.

## 2. Tiered Rate Limits
- Starter Tier (`TIER-100`): 60 requests per minute, maximum payload 2 MB.
- Pro Tier (`TIER-200`): 600 requests per minute, maximum payload 10 MB.
- Enterprise Tier (`TIER-900`): 3,000 requests per minute with dedicated burst queues.

## 3. Error Codes & Retry Backoff
When receiving HTTP `429 Too Many Requests` or `ERR-RATE-88`, clients must apply exponential backoff starting at 2 seconds with jitter, up to 5 retry attempts.
""",
    "hr_remote_work.md": """# Remote Work & Leave Handbook (Doc ID: HR-402)

## 1. Hybrid & Remote Work Eligibility
Full-time employees who have completed their 90-day probation period may work remotely up to 3 days per week with direct manager approval. Fully remote exceptions require VP sign-off under policy HR-402-R.

## 2. Annual Paid Time Off (PTO)
Employees accrue 20 days of paid annual leave per calendar year, plus 10 public holidays. Unused PTO up to 5 days may carry over into Q1 of the following year.

## 3. Home Office Equipment Stipend
New hires receive a one-time stipend of $750 USD for ergonomic monitors, chairs, or keyboards, reimbursable within 60 days of start date.
""",
    "expense_reimbursement.md": """# Corporate Travel & Expense Guidelines (Doc ID: FIN-208)

## 1. Receipt & Approval Thresholds
Any business expense exceeding $75 USD requires an itemized vendor receipt. Expenses above $500 USD require pre-approval from a department director via code `FIN-DIR-500`.

## 2. Flight & Hotel Bookings
Domestic and international flights must be booked in Economy Class at least 14 days prior to departure through the corporate portal. Nightly hotel rates are capped at $220 USD in tier-1 cities and $150 USD elsewhere.

## 3. Per Diem Meal Allowance
Employees traveling overnight receive a flat meal per diem of $65 USD per day; alcohol purchases are non-reimbursable.
""",
    "support_sla.md": """# Customer Support SLA & Escalation Matrix (Doc ID: SLA-305)

## 1. Severity Definitions & Response Times
- Severity 1 (`SEV-1` Critical Outage): Complete production service down. Initial response within 15 minutes; updates every 30 minutes.
- Severity 2 (`SEV-2` High Impact): Core feature degraded with no workaround. Initial response within 1 hour.
- Severity 3 (`SEV-3` Normal): Minor bug or billing question. Initial response within 4 business hours.

## 2. On-Call Escalation Path
If a `SEV-1` ticket (`INC-CRITICAL`) is unacknowledged for 10 minutes, PagerDuty automatically escalates to the Principal Site Reliability Engineer on duty.
""",
    "deployment_runbook.md": """# Production Deployment & Rollback Runbook (Doc ID: OPS-612)

## 1. Release Windows
Standard production deployments occur Tuesday through Thursday between 10:00 UTC and 15:00 UTC. Friday deployments are frozen unless authorized under emergency hotfix protocol `OPS-HOTFIX-9`.

## 2. Automated Rollback Triggers
Canary deployments route 5% of live traffic to the new build for 15 minutes. If HTTP 5xx error rates exceed 1.5% or p95 latency crosses 450 ms, ArgoCD triggers an automatic rollback.
""",
}


def main() -> None:
    out_dir = Path("data/docs")
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in DOCS.items():
        (out_dir / filename).write_text(content.strip() + "\n", encoding="utf-8")
    print(f"Created {len(DOCS)} documents in {out_dir}/")


if __name__ == "__main__":
    main()