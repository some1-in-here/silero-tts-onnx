# GitHub Actions workflows

| Workflow | Trigger | Purpose |
|---|---|---|
| [`ci.yml`](ci.yml) | Push to master, pull request, or manual run | Build and install the wheel on Linux and Windows, check the installed package outside the checkout, and run runtime tests without PyTorch or ONNX model files. |
| [`e2e.yml`](e2e.yml) | Manual run or call from release | Fresh export and verification of all registered checkpoints, full Russian model-dependent tests, and ZIP packaging. Never publishes a release. |
| [`release.yml`](release.yml) | Push of a `v*` tag or manual run with a version | Calls E2E, downloads its verified ZIPs, checks all registered archives and publishes the release only after every job succeeds. |

Ordinary branch pushes (including merges to master) do **not** export models.

## Full E2E

Open **Actions → Full E2E (export + validate + test) → Run workflow** and
select the branch. Manual dispatch is available once the workflow is on
the default branch.

A prepare job reads the built-in ModelRegistry and publishes the checkpoint
IDs and expected ZIP names. Every registered checkpoint runs in the same
independent export matrix (at most four parallel jobs). Each job downloads and exports only its own checkpoint,
runs the applicable integrity, parity and runtime checks, and packages
one ZIP. Russian jobs run their selected model-dependent pytest tests
with `--require-models`; fixed-voice jobs compare waveform fixtures in
both memory modes. Shared Russian stress graphs are built separately in
each Russian job, not transferred between jobs. All jobs use the current
source, not previous release ZIPs. Export logs and build provenance (source and payload
SHA-256, versions) are retained as artifacts. The optional manual
`verify_reproducibility` input repeats each export and compares payload hashes;
ordinary runs do not repeat exports.

## Releases

A release invokes the same E2E jobs with `upload_bundles: true`, so every
registered checkpoint ZIP is generated and validated from the selected revision.
The publish job uses the reusable workflow's registry-derived output to check the exact archive inventory and ZIP integrity before
uploading. It never uses the historical contributor ZIPs or Google Drive.
Only the publish job has write permission.
