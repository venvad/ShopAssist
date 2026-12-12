"""Tracing is on only with both the switch and a key; feedback reaches the turn's trace."""

from dataclasses import dataclass
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

from pydantic import SecretStr
from structlog.testing import capture_logs

from shopassist.config import Settings
from shopassist.infra.langsmith import create_client, record_feedback

PROJECT_ID = uuid4()


@dataclass
class Project:
    id: UUID


class FakeClient:
    def __init__(self) -> None:
        self.feedback: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.projects_read: list[str] = []

    def read_project(self, *, project_name: str) -> Project:
        self.projects_read.append(project_name)
        return Project(PROJECT_ID)

    def create_feedback(self, *args: Any, **kwargs: Any) -> None:
        self.feedback.append((args, kwargs))


async def test_a_thumb_is_recorded_as_thumbs_feedback_on_the_turns_trace() -> None:
    client = FakeClient()
    trace_id = uuid4()

    await record_feedback(client, "shop", trace_id, 0, "Too long")  # type: ignore[arg-type]

    assert client.projects_read == ["shop"]
    assert client.feedback == [
        (
            (trace_id, "thumbs"),
            {"score": 0, "comment": "Too long", "trace_id": trace_id, "session_id": PROJECT_ID},
        )
    ]


async def test_a_comment_alone_is_recorded_as_comment_feedback() -> None:
    client = FakeClient()
    trace_id = uuid4()

    await record_feedback(client, "shop", trace_id, None, "No price")  # type: ignore[arg-type]

    ((args, kwargs),) = client.feedback
    assert args == (trace_id, "comment")
    assert (kwargs["score"], kwargs["comment"]) == (None, "No price")


async def test_a_langsmith_failure_is_logged_not_raised() -> None:
    class DownClient(FakeClient):
        def read_project(self, *, project_name: str) -> Project:
            msg = "LangSmith is down"
            raise ConnectionError(msg)

    trace_id = uuid4()
    with capture_logs() as logs:
        await record_feedback(DownClient(), "shop", trace_id, 1, None)  # type: ignore[arg-type]

    [entry] = logs
    assert (entry["event"], entry["log_level"]) == ("feedback.failed", "error")
    assert (entry["trace_id"], entry["key"], entry["exc_info"]) == (str(trace_id), "thumbs", True)


@patch("shopassist.infra.langsmith.Client")
async def test_a_client_needs_both_the_tracing_switch_and_a_key(factory: Any) -> None:
    key = SecretStr("lsv2-test")
    cases = [
        Settings(_env_file=None, langsmith_tracing=True, langsmith_api_key=None),
        Settings(_env_file=None, langsmith_tracing=False, langsmith_api_key=key),
    ]
    for settings in cases:
        async with create_client(settings) as client:
            assert client is None

    factory.assert_not_called()
    on = Settings(_env_file=None, langsmith_tracing=True, langsmith_api_key=key)
    async with create_client(on) as client:
        factory.assert_called_once_with(api_key=key.get_secret_value())
        assert client is factory.return_value
    client.flush.assert_called_once_with()
