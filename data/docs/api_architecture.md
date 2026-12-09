# Nexus Core API & Rate Limit Specification (Doc ID: API-774)

## 1. Authentication & Headers
Every REST request to `https://api.nexuscore.internal/v2` must include the `X-Nexus-Client-ID` header and a Bearer JWT token expiring after 3600 seconds.

## 2. Tiered Rate Limits
- Starter Tier (`TIER-100`): 60 requests per minute, maximum payload 2 MB.
- Pro Tier (`TIER-200`): 600 requests per minute, maximum payload 10 MB.
- Enterprise Tier (`TIER-900`): 3,000 requests per minute with dedicated burst queues.

## 3. Error Codes & Retry Backoff
When receiving HTTP `429 Too Many Requests` or `ERR-RATE-88`, clients must apply exponential backoff starting at 2 seconds with jitter, up to 5 retry attempts.
