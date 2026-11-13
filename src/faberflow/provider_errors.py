"""HTTP failures from model providers, with a redacted body for diagnosis.

Provider SDKs raise errors that carry the HTTP status and response body, but
the journal and gate only saw the exception class name. Surfacing the status
and body is what lets an operator tell a rejected request from a timeout.
"""

from __future__ import annotations

import re

BODY_LIMIT = 800
# Chains are short (SDK wrapper, then transport); the bound only guards cycles.
_MAX_CHAIN = 8
_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_API_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")


class ProviderRequestError(RuntimeError):
    """A provider call failed with an HTTP status and a redacted body."""

    def __init__(
        self, status_code: int, body: str, *, effects: bool = True
    ) -> None:
        detail = body or "no response body"
        super().__init__(f"provider returned HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.body = body
        # False only when no tool ran, so the worktree is unchanged.
        self.effects = effects


def redact_body(text: str) -> str:
    """Scrub credential-shaped tokens from a body and bound its length."""
    scrubbed = _BEARER.sub("Bearer [redacted]", text)
    scrubbed = _API_KEY.sub("[redacted]", scrubbed)
    return scrubbed[:BODY_LIMIT]


def http_failure(exc: BaseException) -> tuple[int, str] | None:
    """Return (status, redacted body) from an exception chain, if it has one."""
    status: int | None = None
    body = ""
    current: BaseException | None = exc
    for _ in range(_MAX_CHAIN):
        if current is None:
            break
        code = getattr(current, "status_code", None)
        if status is None and isinstance(code, int):
            status = code
        if not body:
            raw = getattr(current, "body", None)
            if raw is None:
                raw = getattr(getattr(current, "response", None), "text", None)
            if raw:
                body = str(raw)
        current = current.__cause__ or current.__context__
    if status is None:
        return None
    return status, redact_body(body)
