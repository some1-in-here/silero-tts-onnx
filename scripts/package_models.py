"""Package any registered checkpoint from a verified export manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silero_onnx.models import ModelRegistry
from scripts.bundle import bundle_directory, validate_bundle
from scripts.build_info import identity
from silero_onnx.versions import DEFAULT_VERSION


def package(checkpoint, directory, output):
    spec = ModelRegistry.get(checkpoint).spec
    directory, output = Path(directory), Path(output)
    manifest = validate_bundle(checkpoint, directory)
    source = manifest["source"]
    license_file = ROOT / ("licenses/silero-LICENSE_CIS" if source["license"] == "MIT" else "LICENSE")
    notice = (ROOT / "MULTILINGUAL-NOTICES.md").read_text(encoding="utf-8") if spec.frontend_id == "fixed" else (
        "Original models: Silero Team (https://github.com/snakers4/silero-models). "
        "ONNX conversion and runtime: silero-tts-onnx contributors.\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        archive = Path(temp) / "bundle.zip"
        with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
            for name in sorted(spec.bundle_files):
                z.write(directory / name, name)
            z.writestr(spec.manifest_name, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            z.write(license_file, "MODEL-LICENSE.txt")
            z.writestr("ATTRIBUTION.md", notice)
            z.writestr("SOURCE.json", json.dumps(source, indent=2, sort_keys=True))
        with ZipFile(archive) as z:
            # Compare actual archived bytes, not just the pre-pack file hashes.
            # ZipExtFile also checks CRC while reading the complete entry.
            for name in z.namelist():
                with z.open(name) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if name in manifest["files"]:
                    record = manifest["files"][name]
                    if digest != record["sha256"] or z.getinfo(name).file_size != record["bytes"]:
                        raise ValueError(f"Archive payload changed during packaging: {name}")
        # No overwrite, including another packager racing for the same path.
        os.link(archive, output)
    print(json.dumps({"file": str(output), **identity(output)}, indent=2))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=ModelRegistry.list(), default=DEFAULT_VERSION)
    parser.add_argument("--models", type=Path, default=ROOT / "models/onnx")
    parser.add_argument("--zip", type=Path, help="output archive (default: models/<checkpoint ZIP>)")
    args = parser.parse_args(argv)
    spec = ModelRegistry.get(args.version).spec
    try:
        package(args.version, bundle_directory(args.models, args.version),
                args.zip or ROOT / "models" / spec.archive_name)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"package_models: {error}\n")


if __name__ == "__main__":
    main()
