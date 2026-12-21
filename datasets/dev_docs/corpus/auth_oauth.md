# OAuth 2.0 Authentication

## Access Token Flow
Clients authenticate using the OAuth 2.0 client credentials grant against `POST /v1/oauth/token`. Access tokens are signed JWTs valid for 3600 seconds (1 hour) and must be passed in the `Authorization: Bearer <token>` header.

## Token Rotation and Scopes
Refresh tokens rotate on every exchange and expire after 30 days of inactivity. Principle-of-least-privilege scopes include `eval:read`, `eval:write`, and `runs:delete`.

## Revocation
Compromised tokens can be invalidated immediately via `POST /v1/oauth/revoke`. Revoked token identifiers propagate across edge gateways within 60 seconds.
