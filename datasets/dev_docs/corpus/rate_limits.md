# API Rate Limits

## Quota Tiers
Free tier keys allow 60 requests per minute, Pro keys allow 600 requests per minute, and Enterprise keys default to 3,000 requests per minute with burst allowances up to 5,000 RPM.

## Rate Limit Headers
Every API response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` headers (Unix epoch seconds).

## Handling HTTP 429
Exceeding quota returns HTTP 429 with error code `ERR_RATE_LIMIT` and a `Retry-After` header. Clients should apply exponential backoff with full jitter rather than tight retry loops.
