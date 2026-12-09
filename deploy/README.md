# Running the Streamlit app as a service

The deployment script copies the application to
`/home/azureuser/app/agentic-infrastructure-incident-investigation`, separate
from the `sai` and `subash` project folders. It copies the project and its
Python environment so the service does not depend on the checkout at runtime.
The application `.env` is copied on first install with owner-only permissions;
later deployments preserve the app copy and its settings.
Before each service start, systemd synchronizes the latest checkout files into
the app directory; the checkout is authoritative, and files removed from the
checkout are removed from the app copy. The sync preserves the app's `.env`,
private virtual environment, and existing `src/rag/db` knowledge database. If
the app database does not exist, the checkout's database is copied on first sync.
Subsequent knowledge-base updates must be applied to the deployed database.

Install or refresh the service from the project checkout:

```bash
bash deploy/install-service.sh
```

Edit the deployed settings in
`/home/azureuser/app/agentic-infrastructure-incident-investigation/.env`, then
restart the service. The installer deliberately does not overwrite that file
after its initial copy.

For Jira issue intake, add `JIRA_BASE_URL`, `JIRA_EMAIL`, and
`JIRA_API_TOKEN` to that protected `.env` file. Use a dedicated Atlassian
account with view-only access to the `SUP` project and attachments; Jira
permissions are determined by the account, not by the API token alone. Never
put the token in source control or chat. See
`src/integrations/README.md` for the supported intake and attachment limits.

The `agentic-investigator.service` systemd unit starts Streamlit at boot,
restarts it after failures, configures up to five AWS SDK attempts for Bedrock
requests, and binds to port 8501 on all interfaces. Manage it with:

```bash
sudo systemctl status agentic-investigator
sudo journalctl -u agentic-investigator -f
sudo systemctl restart agentic-investigator
```

Opening the port in the VM firewall/NSG is still required for network access.
This POC has no built-in authentication; use authenticated HTTPS and network
controls before exposing it to the public internet.
