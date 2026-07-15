# Ticket Routing Review

## Decision

`REVIEW`

## Summary

| Metric | Value |
| --- | ---: |
| Reviewed tickets | 5 |
| Auto-routed tickets | 4 |
| Human review tickets | 1 |
| Priority review tickets | 0 |

## Queue Counts

| Queue | Tickets |
| --- | ---: |
| billing-ops | 1 |
| general-support | 1 |
| identity-access | 1 |
| product-feedback | 1 |
| technical-support | 1 |

## Category Counts

| Category | Tickets |
| --- | ---: |
| account_access | 1 |
| billing | 1 |
| feature_request | 1 |
| other | 1 |
| technical_issue | 1 |

## Routed Tickets

| Ticket | Category | Confidence | Queue | Owner | SLA hours | Decision | Reason |
| --- | --- | ---: | --- | --- | ---: | --- | --- |
| SUP-1001 | billing | 0.934 | billing-ops | Revenue Support | 24 | auto_route | confidence and priority policy allow automatic routing |
| SUP-1002 | technical_issue | 0.577 | technical-support | Support Engineering | 8 | human_review | model confidence is below the auto-route threshold |
| SUP-1003 | account_access | 0.935 | identity-access | Account Operations | 4 | auto_route | confidence and priority policy allow automatic routing |
| SUP-1004 | feature_request | 0.723 | product-feedback | Product Operations | 72 | auto_route | confidence and priority policy allow automatic routing |
| SUP-1005 | other | 0.816 | general-support | Tier 1 Support | 48 | auto_route | confidence and priority policy allow automatic routing |

## Findings

- 1 ticket(s) need human review for low confidence

## Policy

| Setting | Value |
| --- | ---: |
| Minimum auto-route confidence | 0.620 |
| Priority review confidence | 0.780 |
