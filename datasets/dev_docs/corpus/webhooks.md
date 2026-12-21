# Webhooks and Signatures

## Event Types
Acme emits signed JSON webhooks for `run.completed`, `gate.failed`, and `dataset.updated`. Webhook endpoints must respond with HTTP 2xx within 5 seconds to avoid timeout retries.

## HMAC Verification
Each delivery includes an `X-Acme-Signature` header computed using HMAC-SHA256 over `timestamp.raw_body`. Reject payloads whose timestamp drifts more than 300 seconds from server clock to prevent replay attacks.

## Retry Schedule
Failed webhook deliveries retry up to 6 times using exponential backoff over 24 hours before moving to the dead-letter queue (`dlq`).
