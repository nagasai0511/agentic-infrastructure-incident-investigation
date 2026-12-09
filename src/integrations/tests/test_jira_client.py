import io
import json
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from src.integrations import jira_client
from src.integrations.jira_client import (
    MAX_ATTACHMENT_BYTES,
    JiraCloudClient,
    JiraConfigurationError,
    JiraIssueContext,
    JiraRequestError,
    JiraSettings,
    _AtlassianRedirectHandler,
)


class FakeResponse:
    def __init__(self, content):
        self._content = content
        self.headers = {"Content-Length": str(len(content))}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, size=-1):
        return self._content[:size]


class FakeOpener:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeResponse(response)


def make_client(monkeypatch, responses):
    opener = FakeOpener(responses)
    monkeypatch.setattr(jira_client, "build_opener", lambda *_handlers: opener)
    client = JiraCloudClient(
        JiraSettings(
            site_url="https://example.atlassian.net",
            email="agent@example.com",
            api_token="test-token",
        )
    )
    return client, opener


def test_settings_require_atlassian_cloud_and_hide_token(monkeypatch):
    monkeypatch.setenv("JIRA_BASE_URL", "https://example.atlassian.net/")
    monkeypatch.setenv("JIRA_EMAIL", "agent@example.com")
    monkeypatch.setenv("JIRA_API_TOKEN", "private-token")
    settings = JiraSettings.from_environment()

    assert settings.site_url == "https://example.atlassian.net"
    assert "private-token" not in repr(settings)

    monkeypatch.setenv("JIRA_BASE_URL", "https://attacker.example")
    with pytest.raises(JiraConfigurationError, match="Atlassian Cloud"):
        JiraSettings.from_environment()


def test_get_issue_reads_adf_description_and_text_attachment(monkeypatch):
    issue = {
        "fields": {
            "summary": "Checkout service unavailable",
            "description": {
                "type": "doc",
                "content": [
                    {
                        "type": "paragraph",
                        "content": [{"type": "text", "text": "Pods cannot start."}],
                    }
                ],
            },
            "attachment": [
                {"id": "42", "filename": "events.log", "size": 6},
                {"id": "43", "filename": "screen.png", "size": 20},
            ],
        }
    }
    client, opener = make_client(monkeypatch, [json.dumps(issue).encode(), b"events"])

    result = client.get_issue("sup-17")

    assert result.issue_key == "SUP-17"
    assert result.summary == "Checkout service unavailable"
    assert result.description == "Pods cannot start."
    assert [(item.filename, item.text) for item in result.attachments] == [
        ("events.log", "events")
    ]
    assert result.attachment_notes == (
        "screen.png: skipped (unsupported file type).",
    )
    assert "Text attachment (events.log):\nevents" in (
        result.to_investigation_description()
    )
    assert len(opener.requests) == 2
    issue_request, attachment_request = [item[0] for item in opener.requests]
    assert issue_request.get_method() == attachment_request.get_method() == "GET"
    assert "/rest/api/3/issue/SUP-17?" in issue_request.full_url
    assert attachment_request.full_url.endswith("/attachment/content/42")
    assert issue_request.get_header("Authorization").startswith("Basic ")


def test_issue_key_is_restricted_to_sup_before_network_access(monkeypatch):
    client, opener = make_client(monkeypatch, [])

    with pytest.raises(JiraRequestError, match="SUP-123"):
        client.get_issue("OPS-1")

    assert opener.requests == []


def test_authentication_failure_is_reported_without_exposing_credentials(monkeypatch):
    failure = HTTPError(
        "https://example.atlassian.net/rest/api/3/issue/SUP-1",
        401,
        "Unauthorized",
        {},
        None,
    )
    client, _opener = make_client(monkeypatch, [failure])

    with pytest.raises(JiraRequestError, match="authentication failed") as error:
        client.get_issue("SUP-1")

    assert "test-token" not in str(error.value)


def test_attachment_count_and_size_limits_are_enforced(monkeypatch):
    attachments = [
        {
            "id": "1",
            "filename": "too-large.txt",
            "size": MAX_ATTACHMENT_BYTES + 1,
        },
        {"id": "2", "filename": "image.png", "size": 100},
        *[
            {"id": str(index), "filename": f"notes-{index}.txt", "size": 1}
            for index in range(3, 8)
        ],
    ]
    issue = {"fields": {"summary": "Incident", "attachment": attachments}}
    client, opener = make_client(
        monkeypatch,
        [json.dumps(issue).encode(), b"a", b"b", b"c", b"d"],
    )

    result = client.get_issue("SUP-1")

    assert len(result.attachments) == 4
    assert len(opener.requests) == 5
    assert any("larger than 1 MiB" in note for note in result.attachment_notes)
    assert any("unsupported file type" in note for note in result.attachment_notes)
    assert any("maximum of 5" in note for note in result.attachment_notes)


def test_cross_origin_redirect_drops_authorization_and_rejects_untrusted_hosts():
    handler = _AtlassianRedirectHandler("example.atlassian.net")
    request = Request(
        "https://example.atlassian.net/rest/api/3/attachment/content/42",
        headers={"Authorization": "Basic secret"},
        method="GET",
    )
    redirected = handler.redirect_request(
        request,
        io.BytesIO(),
        302,
        "Found",
        {},
        "https://api.media.atlassian.com/file/42",
    )

    assert redirected is not None
    assert redirected.get_method() == "GET"
    assert redirected.get_header("Authorization") is None

    with pytest.raises(JiraRequestError, match="unsafe attachment redirect"):
        handler.redirect_request(
            request,
            io.BytesIO(),
            302,
            "Found",
            {},
            "https://attacker.example/download",
        )


def test_issue_context_keeps_jira_source_separate_and_lists_attachment_status():
    context = JiraIssueContext(
        issue_key="SUP-9",
        summary="Pending checkout pod",
        description="The checkout pod cannot be scheduled.",
        attachments=(),
        attachment_notes=("dump.pdf: skipped (unsupported file type).",),
    )

    display_data = context.to_display_data()

    assert display_data["issue_key"] == "SUP-9"
    assert display_data["attachments"] == [
        {
            "filename": "dump.pdf: skipped (unsupported file type).",
            "status": "Skipped",
        }
    ]
    assert "Jira issue: SUP-9" in context.to_investigation_description()
