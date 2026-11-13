"""Provider HTTP failures carry status and a redacted body into the journal."""

from pathlib import Path
from typing import Any

import pytest

from faberflow import operations
from faberflow.provider_errors import (
    BODY_LIMIT,
    ProviderRequestError,
    http_failure,
    redact_body,
)

OP = "phase_green:task-1:attempt"


class _FakeAPIError(Exception):
    """Mimics an SDK error that exposes the HTTP status and parsed body."""

    def __init__(self, status_code: int, body: Any) -> None:
        super().__init__("Error code: 400")
        self.status_code = status_code
        self.body = body


def test_http_failure_reads_status_and_body() -> None:
    exc = _FakeAPIError(400, {"error": {"message": "reasoning is invalid"}})

    status, body = http_failure(exc) or (0, "")

    assert status == 400
    assert "reasoning is invalid" in body


def test_http_failure_walks_the_cause_chain() -> None:
    try:
        try:
            raise _FakeAPIError(400, "bad model")
        except _FakeAPIError as inner:
            raise RuntimeError("agent failed") from inner
    except RuntimeError as outer:
        failure = http_failure(outer)

    assert failure == (400, "bad model")


def test_http_failure_is_none_without_a_status() -> None:
    assert http_failure(ValueError("plain failure")) is None


def test_redaction_removes_credentials_and_bounds_length() -> None:
    text = "rejected Bearer abcdefgh12345678 and sk-or-v1-0123456789abcdef"

    redacted = redact_body(text + "x" * BODY_LIMIT)

    assert "abcdefgh12345678" not in redacted
    assert "0123456789abcdef" not in redacted
    assert "[redacted]" in redacted
    assert len(redacted) <= BODY_LIMIT


def test_provider_request_error_exposes_status_and_body() -> None:
    error = ProviderRequestError(400, "bad request")

    assert error.status_code == 400
    assert error.body == "bad request"
    assert "HTTP 400" in str(error)


def test_failed_operation_journals_status_and_body(git_repo: Path) -> None:
    events: list[tuple[str, dict[str, Any]]] = []

    def invoke() -> None:
        raise _FakeAPIError(400, "invalid reasoning effort")

    with pytest.raises(operations.UncertainOperation) as caught:
        operations.run_once(
            git_repo,
            OP,
            invoke,
            lambda _r: {},
            audit=lambda event, fields: events.append((event, fields)),
        )

    failed = [fields for event, fields in events if event == "operation_failed"]
    assert failed[0]["status_code"] == 400
    assert failed[0]["error_body"] == "invalid reasoning effort"
    assert "HTTP 400" in str(caught.value)
