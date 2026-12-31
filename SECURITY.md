# Security policy

## Reporting a vulnerability

Email greg@burd.me.  Please do not open a public issue.

## Supported versions

Only the latest release gets fixes.

0.1.8-alpha and earlier let any database user crash the server, by registering
a malformed model or by scanning an `infer` index.  Upgrade to 0.1.9-alpha.
