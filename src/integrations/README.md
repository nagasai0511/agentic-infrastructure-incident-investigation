# Jira Service Management Cloud intake

The Streamlit form can accept a `SUP-<number>` issue key instead of a manually
entered incident description. The Jira integration retrieves the issue summary
and description, then attempts to read eligible text attachments. That content
is passed as untrusted incident context to the existing Bedrock-backed
investigation workflow; it is not represented as Kubernetes evidence or RAG
knowledge. Live Kubernetes evidence remains the basis for confirmed findings.

## Configuration and read-only permissions

Set these variables in the repository `.env` for local use, or in the
deployment's protected environment file:

- `JIRA_BASE_URL`: the HTTPS Atlassian Cloud site URL, such as
  `https://example.atlassian.net`.
- `JIRA_EMAIL`: the Atlassian account email.
- `JIRA_API_TOKEN`: an Atlassian API token for that account, not its password.

Use a dedicated Atlassian account that can view the `SUP` project, issues, and
attachments but cannot edit issues, add comments, transition issues, or upload
attachments. Jira permissions come from the account; an API token does not
make a broadly privileged account read-only. The client itself has only fixed
GET operations, validates issue keys against the `SUP` project, and accepts no
user-supplied site URL or API path.

The issue summary, description, and extracted attachment text are sent to the
configured AWS Bedrock model as explicitly approved for this POC. Treat Jira
ticket and attachment text as untrusted content. Do not put credentials in
source control, logs, or chat. Store the API token only in protected local or
deployment configuration and rotate it according to your organization's
policy.

## Attachment handling

Only `.txt`, `.log`, `.md`, `.csv`, `.json`, `.yaml`, and `.yml` files are
eligible. Each download is bounded to 1 MiB, at most five eligible files are
processed, and their combined size is capped at 5 MiB. Files must decode as
UTF-8 text and contain no binary control characters. Unsupported, oversized,
unreadable, or excess attachments are skipped and their status is shown in the
UI; ticket retrieval and investigation continue with the content that was
available. Attachments are never saved or executed. Jira's issue response is
also bounded to 1 MiB.

## Tests

Run the mocked Jira client tests without Jira credentials or network access:

```bash
LANGSMITH_TRACING=false python -m pytest -q src/integrations/tests
```
