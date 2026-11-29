# scripts/ — one-off ONNX export (build-time only)

All 12 checkpoints can be exported through a single command:

```bash
python scripts/export.py --all-checkpoints
python scripts/export.py --v5_6_ru
python scripts/export.py --v3_en --v4_indic
python scripts/export.py --help
```

Run in the separate build environment described below. Each checkpoint is
written to `models/onnx/<checkpoint-id>/` by default; `--out-dir` overrides
the bundle root. Original checkpoints are downloaded automatically. The fixed-voice
exporter verifies the reviewed SHA-256 and caches sources in `models/torch/`;
its output directories must be new or empty.

The Russian checkpoints share two frontend graphs. When both are selected,
the exporter generates them once and copies them into the second bundle.
For compatibility with historical flat Russian directories, use
`python scripts/export.py --v5_ru --v5_6_ru --flat-russian` to produce the
historical combined directory, `models/onnx/`.

The combined Russian build produces nine binary assets the runtime needs (five for
`v5_ru`, four more for `v5_6_ru`; the stress/ngram models are shared). It is
**dormant after the first successful build**: daily inference never needs
it — only `silero_onnx/` + `models/onnx/` matter. The test suite only reads
the export tracks statically (no torch, no export run).

## Layout

- `export.py` is the public checkpoint export CLI. It selects and runs the
  existing strategy entry points in separate processes.
- `check_models.py` and `package_models.py` are shared deployment and
  packaging tools for every registered checkpoint. `bundle.py` provides
  common manifest and integrity checks.
- `strategies/_common.py` and `strategies/base.py` contain shared build helpers.
- `strategies/v5/` contains the v5 pipeline, fixture generator, shared Russian
  stress/ngram exporters and v5 parity check.
- `strategies/v5_6/` contains the v5.6 pipeline.
- `strategies/multilingual/` contains the fixed-voice pipeline, checkpoint
  source inventory, download helper and specialized parity checks.

## Start here: combined Russian build from zero (copy-paste)

Run from the **repo root** (`silero/`). Uses a separate build venv so
the runtime never sees torch:

```bash
cd silero
py -3.12 -m venv .venv-build
.venv-build\Scripts\activate        # source .venv-build/bin/activate on POSIX
pip install -r scripts/requirements-export.txt
# Windows cp1252 console: torch prints ✅/❌ and crashes without UTF-8 mode
# (_common.py also hardens stdout, this is belt-and-suspenders).
# Session-only: deactivate does NOT unset it; it lives until this shell
# closes (harmless — UTF-8 default). Unset manually if needed:
# Remove-Item Env:PYTHONUTF8
$env:PYTHONUTF8 = '1'               # export PYTHONUTF8=1 on POSIX
python scripts/export.py --v5_ru --v5_6_ru --flat-russian        # ~minutes, downloads sources on 1st run
python scripts/check_models.py --version v5_ru
python scripts/check_models.py --version v5_6_ru
```

That is the whole procedure: `models/onnx/` is now populated and `scripts/`
goes dormant. Details (per-script breakdown, custom `--out-dir`,
expected sizes, gate policy) are below.

## What each script does

| Script | Produces | Source |
|---|---|---|
| `strategies/v5/export_acoustic.py` | `acoustic_v5_ru.onnx` | v5 Tacotron side transplanted into `acoustic.py` (via `build_acoustic.py`, 224 tensors), dynamo exporter, opset 18 |
| `strategies/v5/export_vocoder.py` | `vocoder_v5_ru.onnx` | v5 vocoder submodule (`VocWrap`: mel → mag/x/y), `jit.trace` + classic exporter, opset 17 |
| `strategies/v5/export_istft.py` | `istft_48k.onnx` | `istft_model.py` (real-valued ISTFT port), dynamo exporter, opset 18 |
| `strategies/v5/export_stress.py` | `silero_stress.onnx` | `silero_stress` homosolver BERT-tiny (TorchScript upstream → classic exporter, opset 17), dynamic B+T |
| `strategies/v5/export_ngram.py` | `ngram_core.onnx` | `silero_stress` EmbeddingBag + 2 MLP heads, `jit.trace` + classic exporter, opset 17 |
| `export.py` | Selected checkpoints (or all 12) | dispatches the existing Russian and multilingual export strategies; stops at first failure |
| `strategies/v5/make_fixtures.py` | `models/onnx/fixtures/{stress_ref,spec_ref}.pt` | deterministic build inputs: 7 homo windows (vendored tokenizer, torch-free) + real spectrum (torch pipeline, fixed text); also validates the runtime tables (`speakers.json`, `symbols.json`) against the hub package (write-or-fail) |
| `check_models.py` | — | common manifest and graph I/O validation, with specialized robustness, smoke and parity gates |
| `strategies/v5/check_parity.py` | — | end-to-end torch-chain vs ONNX-chain parity (build env only; the `tests/`-forbidden twin of the L1 gates) |
| `package_models.py` | release ZIP | file list and archive name derived from ModelRegistry; missing or changed artifacts abort before publication (used by the release + E2E workflows) |
| `strategies/_common.py` | — | shared repo-root/out-dir resolution, checker+ORT gates, external-data inlining (single-file models) |
| `strategies/base.py` | — | `AbstractExportPipeline` (Template Method: prepare → export → validate/session-open → finalize) |
| `strategies/v5/{acoustic,build_acoustic,build,vocoder,stress,encoder,decoder,fftblock,slowmha,predictors,istft_model,layernorm}.py` | — | clean v5 torch ports; `build.py`/`vocoder.py`/`stress.py` are the canonical module names for the build and exporter entry points |
| `strategies/v5_6/{export,acoustic,dur_predictor,pitch_predictor,build,series,forward,vocoder}.py` | — | clean-room v5_6 ports + transplant + L0/L1/L2 and a hard e2e gate (reuses v5 blocks, never duplicates); `acoustic.py` holds `Tacotron_V56`/`Acoustic_V56`, `dur_predictor.py`/`pitch_predictor.py` re-export the series ports, and `forward.py` keeps the fused `Main_V56` parity port (the shared v5 helpers include `istft_model.py`, renamed from `istft.py` to avoid clashing with `export_istft.py`, and an export-safe `LayerNorm` spelling in `layernorm.py`, see `scripts/DEVELOPMENT.md` §2) |

Support modules are imported flat (`from decoder import ...` style):
each script puts its version dir (`strategies/v5/` or `v5_6/`, plus the
shared `strategies/v5/` blocks for v5_6) and
`strategies/` (`_common`, `base`) on `sys.path` via a header bootstrap.

## Build environment setup

Python 3.12, CPU is enough. Use a **separate venv** to keep the export
dependencies out of the runtime installation:

```bash
py -3.12 -m venv .venv-build
.venv-build\Scripts\activate        # source .venv-build/bin/activate on POSIX
pip install -r scripts/requirements-export.txt
```

The requirements file applies the reference export constraints and
selects CPU PyTorch on supported platforms.

Verify: `python -c "import torch, onnx, onnxscript, onnxruntime, silero_stress"`.

The unconstrained `pip install -e ".[export]"` is suitable for experimenting,
but not for reproducing the reference build.

## Generating the combined Russian .onnx files from scratch

Run from the **repo root** (`silero/`):

```bash
cd silero
python scripts/export.py --v5_ru --v5_6_ru --flat-russian              # fixtures + v5 (5 new) + v5_6 (4 new) into models/onnx/
# — or step by step —
python scripts/strategies/v5/make_fixtures.py           # fixtures refs + speakers/symbols.json validation
python scripts/strategies/v5/export.py    # all 5 v5_ru models (acoustic/vocoder/istft/stress/ngram)
python scripts/strategies/v5_6/export.py  # 4 v5_6-owned models (shared stress/ngram already built)
python scripts/check_models.py --version v5_ru
python scripts/check_models.py --version v5_6_ru
```

Custom destination (must then be passed explicitly everywhere):

```bash
python scripts/export.py --v5_ru --v5_6_ru --flat-russian --out-dir D:\models\silero\onnx
$env:SILERO_ONNX_MODELS = 'D:\models\silero\onnx'   # PowerShell
# export SILERO_ONNX_MODELS=D:\models\silero\onnx    # POSIX
```

Expected result in `models/onnx/` (~489 MB total, single files, no sidecars):

```
acoustic_v5_ru.onnx                  ~31 MB
vocoder_v5_ru.onnx                   ~58 MB
istft_48k.onnx                       ~92 MB
silero_stress.onnx                   ~117 MB
ngram_core.onnx                      ~8 MB
acoustic_v5_6_ru.onnx                ~26 MB
dur_predictor_v5_6_ru.onnx           ~2.5 MB
pitch_predictor_v5_6_ru.onnx         ~2.5 MB
vocoder_v5_6_ru.onnx                 ~151 MB
*_result.txt                         per-step gate logs
```

Notes:

- Downloads on first run: `torch.hub` pulls `snakers4/silero-models`
  (acoustic/vocoder/istft sources); `load_accentor()` pulls the stress
  models. Re-runs reuse the torch.hub / HF caches.
- Every exporter ends with numeric gates (`onnx.checker` + ORT-vs-torch
  `max_abs`; thresholds are printed). A gate failure aborts with
  non-zero exit and the log stays in the step's `*_result.txt` — do not
  ship models from a failed run.
- `models/` is git-ignored (see root `.gitignore`): models, gate logs and
  generated fixtures (`models/onnx/fixtures/*.pt`) are built locally, never
  committed. No binaries live in git — not even small ones.

## v5_6 track (isolated)

The `v5_6_ru` model set lives in `scripts/strategies/v5_6/`. It reuses
the proven v5 block implementations and shared `_common.py` helpers, but
never imports the v5 exporters above. File names come from
`ModelRegistry.get("v5_6_ru").model_files()`:

```bash
python scripts/strategies/v5_6/export.py  # 4 models + v5_6_export_result.txt
```

## Reproducible export environment

The reference build uses Ubuntu 26.04, Python 3.12.16 and
`scripts/constraints-export.txt` (versions observed in the successful
full checkpoint export). Install with
`python -m pip install -r scripts/requirements-export.txt` in a fresh
build venv, not the runtime environment. Direct `pip install -e ".[export]"`
is unconstrained and is not the reference build.

Russian torch.hub sources use a pinned repository revision; the original
Russian .pt file hashes are recorded in `build-info.json` by E2E and still
need to be reviewed and pinned separately. Multilingual checkpoints
already have reviewed SHA-256 values checked before loading.

Each E2E job records the source checkpoint, environment, and model payload
hashes. The manual `verify_reproducibility` option builds each checkpoint
twice and fails if its model payload is not byte-identical. This check is
opt-in; it does not run on regular pushes or releases. It compares model
payloads, not entire ZIP or wheel files, and does not guarantee identity
across different CPUs or operating systems.

## Validate and package any checkpoint

```bash
python scripts/export.py --v3_en
python scripts/check_models.py --version v3_en
python scripts/package_models.py --version v3_en
```

The same commands work with every registered checkpoint. By default, the
tools look under `models/onnx/<checkpoint>/` and write archives to
`models/<archive-name>.zip`; `--models` and `--zip` override those paths.
The default version is `v5_6_ru`, not a combined Russian ZIP.
`check_models.py --all-checkpoints` checks all registered bundles.
`--export-validation` requires the recorded export manifest and executes
the full applicable export-only gates (use the export environment with
dev dependencies). For older model directories without a manifest, the
ordinary check can still check graph contracts and synthesis; packaging
requires a recorded export manifest. The historical fixed-voice packaging
entry point can upgrade an older fixed-voice export with reviewed source and
graph hashes without re-exporting it. Historical
combined Russian directories remain supported as inputs, but each archive
contains exactly one checkpoint.
