# Enterprise Information Security Policy (Doc ID: SEC-901)

## 1. Access Control & Authentication
All production servers, cloud consoles, and internal databases require hardware-backed Multi-Factor Authentication (MFA). SSH access using static passwords is strictly prohibited under control SEC-901-A.

## 2. API Key & Credential Rotation
Service accounts and external API tokens (including Gemini, Stripe, and AWS IAM keys) must be rotated every 90 days using HashiCorp Vault. Emergency revocation must be completed within 15 minutes of a suspected leak.

## 3. Data Encryption Standards
All customer records stored at rest must use AES-256 encryption. Data in transit across public networks must enforce TLS 1.3 or higher.
