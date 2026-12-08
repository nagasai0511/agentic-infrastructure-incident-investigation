# Feature and Investigation Summary

Date: 2026-12-08

This note summarizes the work completed in Sai's checkout for the Kubernetes
incident investigator.

## Implementation

- Added bounded startup, liveness, and readiness probe details to the existing
  read-only `get_pod_details` Kubernetes API tool. Probe evidence omits exec
  command contents, HTTP headers, and action hosts.
- Updated the planner guidance to collect relevant pod details, container logs,
  and events, and to avoid repeating checks already covered by successful live
  evidence.
- Updated diagnostic fallback behavior so it requests only checks that were
  missing or unsuccessful. It no longer asks engineers to repeat successful
  CrashLoopBackOff evidence reads.
- Added a cause-specific recommendation when successful evidence explicitly
  reports an intentional container failure and a nonzero termination exit
  code. The recommendation cites the logs and exit code, and advises reviewing
  the test container's startup command or application code, then rebuilding and
  redeploying through the normal review process. The application remains
  read-only and does not apply the change.
- Preserved and included Sai's repeated-planner-call recovery changes, related
  tests, and documentation updates.
- Fixed an invalid pytest fixture parameter in the analyst tests.

## Example Finding

For `Pod/incident-crashloop-test` in `online-boutique`, the successful live
evidence showed `Intentional test failure` in the container logs and exit code
`1`. This supports the conclusion that the test container's deliberate failure
is causing its repeated restarts. The suggested correction is to remove or
disable that deliberate failure in the test startup command or application
code, then rebuild and redeploy the test workload through the normal review
process.

The investigation does not execute `kubectl`, run commands inside the pod, or
change Kubernetes resources. It gathers evidence through the registered,
read-only Kubernetes Python client tools.

## Verification and Runtime

- Full test suite: **227 passed, 3 skipped**. The skipped tests are opt-in live
  Kubernetes and Bedrock checks.
- Streamlit is running on port `8502` from Sai's checkout and returned HTTP
  `200` when checked.
- No live Bedrock investigation was run to verify model behavior against the
  changed prompts.

## Branch and Commits

Branch: `feature/pod-diagnostic-evidence` (pushed to `origin`).

- `0ce11d9` — Improve Kubernetes diagnostic evidence collection
- `2c5b8c3` — Fix analyst test parameterization
- `fba464e` — Recommend fix for intentional test failures
