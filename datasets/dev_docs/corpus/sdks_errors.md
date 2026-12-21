# SDKs and Error Codes

## Standard Error Envelope
All 4xx and 5xx JSON errors include `error.code`, `error.message`, and `request_id` matching the `X-Request-Id` response header. Include `request_id` when escalating issues to support.

## Common Error Codes
`ERR_INVALID_CONFIG` (HTTP 400) indicates YAML schema validation failure. `ERR_NOT_FOUND` (HTTP 404) signals a missing run or dataset ID. `ERR_UPSTREAM_TIMEOUT` (HTTP 504) occurs when a configured model provider exceeds `timeout_seconds`.

## Official SDKs
Official clients are maintained for Python 3.11+ (`pip install evalgate-client`) and TypeScript (`npm install @evalgate/client`).
