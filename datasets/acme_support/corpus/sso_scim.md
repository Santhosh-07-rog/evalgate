# SSO and SCIM Provisioning

## Supported Identity Providers
Acme supports SAML 2.0 single sign-on (SSO) with Okta, Microsoft Entra ID, Google Workspace, and Ping Identity. SAML SSO is included in Pro and Enterprise plans.

## SCIM Automated Provisioning
SCIM 2.0 directory sync automatically creates, updates, and deprovisions workspace seats when group memberships change in your identity provider. Deprovisioned users lose active session tokens within 5 minutes.

## Break-Glass Admin Access
Workspace owners retain a single break-glass recovery credential guarded by hardware MFA (WebAuthn or TOTP) so administrators are never locked out during an identity provider outage.
