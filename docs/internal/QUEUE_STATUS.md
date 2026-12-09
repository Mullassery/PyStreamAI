# Queue status — 2026-10-19

This file records what was shipped, what is blocked/failed, and what is rejected for this repository. It complements `AUDIT_FINDINGS.md`.

## Shipped
- Portable BentoML model/API manifest generation and service template handoff.

## Blocked / failed
- Auth on the HTTP servers, a CLI, and finishing or removing the placeholder
  `llm_optimization`/`edge_deployment` modules and the disconnected Rust `_core`.

## Rejected / deferred
- Multi-cloud backends and dashboards.

## Policy

Any future feature or upgrade must check `AUDIT_FINDINGS.md` and this file before implementation. A blocked item is retried only when its external dependency is available; a rejected item needs new user evidence or a design change to reopen.
