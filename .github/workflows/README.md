# GitHub Actions workflows

| Workflow | Trigger | Purpose |
|---|---|---|
| [`ci.yml`](ci.yml) | Every branch push, pull request, or manual run | Fast runtime tests and CLI smoke checks without PyTorch or ONNX model files. |
| [`e2e.yml`](e2e.yml) | Manual run or call from release | Fresh export and verification of all 12 checkpoints, full Russian model-dependent tests, and ZIP packaging. Never publishes a release. |
| [`release.yml`](release.yml) | Push of a `v*` tag or manual run with a version | Calls E2E, downloads its verified ZIPs, checks all 12 archives and publishes the release only after every job succeeds. |

Ordinary branch pushes (including merges to master) do **not** export models.

## Full E2E

Open **Actions → Full E2E (export + validate + test) → Run workflow** and
select the branch. Manual dispatch is available once the workflow is on
the default branch.

All 12 checkpoints run in the same independent export matrix (at most
four parallel jobs). Each job downloads and exports only its own checkpoint,
runs the applicable integrity, parity and runtime checks, and packages
one ZIP. Russian jobs run their selected model-dependent pytest tests
with `--require-models`; fixed-voice jobs compare waveform fixtures in
both memory modes. Shared Russian stress graphs are built separately in
each Russian job, not transferred between jobs. All jobs use the current
source, not previous release ZIPs. Export logs are retained as artifacts.

## Releases

A release invokes the same E2E jobs with `upload_bundles: true`, so all
12 ZIP files are generated and validated from the selected revision.
The publish job checks the exact archive inventory and ZIP integrity before
uploading. It never uses the historical contributor ZIPs or Google Drive.
Only the publish job has write permission.
