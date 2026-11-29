"""Torch-free check of graph hashes and paired export fixtures.

Use --model-dir and --fixtures-dir from export.py. This is a
numeric gate, not a native pronunciation or screen-reader acceptance test.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import soundfile as sf
from silero_onnx.multilingual import MultilingualRuntime


def check(directory, fixtures_dir, lower_memory=False):
    """Preserve the paired reference-waveform gate."""
    directory, fixtures_dir = Path(directory), Path(fixtures_dir)
    data = json.loads((directory / "frontend.json").read_text(encoding="utf-8"))
    for name, identity in data["graphs"].items():
        if name not in {"acoustic.onnx", "vocoder.onnx", "istft.onnx"}:
            raise ValueError("Unexpected graph name in manifest")
        path = directory / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != identity["sha256"] or path.stat().st_size != identity["bytes"]:
            raise ValueError("Graph identity mismatch: " + name)
    cases = json.loads((fixtures_dir / "export-parity.json").read_text(encoding="utf-8"))["cases"]
    if not cases:
        raise ValueError("No parity cases: refusing a vacuous pass")
    tts = MultilingualRuntime(directory, lower_memory)
    results = []
    for index, case in enumerate(cases):
        audio, _ = tts.synthesize(case["text"], case["speaker"], case.get("lang"))
        reference, rate = sf.read(fixtures_dir / f"reference-{index}.wav", dtype="float32")
        if rate != 48000 or reference.shape != audio.shape or not audio.size:
            raise ValueError("Reference waveform format/length mismatch")
        if not np.isfinite(reference).all() or not np.isfinite(audio).all():
            raise ValueError("Non-finite reference or synthesized waveform")
        error = float(np.max(np.abs(audio - reference)))
        if error >= 0.005:
            raise ValueError(f"Reference waveform difference exceeds gate: {error}")
        results.append(dict(speaker=case["speaker"], lang=case.get("lang"),
                            samples=len(audio), max_wave_difference=error))
    print(json.dumps(dict(passed=True, lower_memory=lower_memory, cases=results), indent=2))



def smoke(checkpoint, directory, lower_memory=False):
    """Check installed bundles without export-only reference fixtures."""
    from silero_onnx.languages.fixed import language_for
    samples = json.loads(Path(__file__).with_name("multilingual-samples.json").read_text(encoding="utf-8"))
    tts = MultilingualRuntime(directory, lower_memory)
    for voice in tts.data["speaker_to_id"]:
        if voice == "random":
            continue
        lang = language_for(voice, checkpoint)
        if lang in samples:
            audio, durations = tts.synthesize(samples[lang]["text"], voice, lang)
            if (audio.size == 0 or durations.size == 0 or not np.isfinite(audio).all()
                    or not np.isfinite(durations).all()):
                raise ValueError("Invalid multilingual smoke synthesis")
            print(f"OK smoke synthesis {checkpoint} ({len(audio)} samples, lower_memory={lower_memory})")
            return
    raise ValueError(f"No reviewed smoke sample for {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--fixtures-dir", type=Path, required=True)
    parser.add_argument("--lower-memory", action="store_true")
    args = parser.parse_args()
    check(args.model_dir, args.fixtures_dir, args.lower_memory)


if __name__ == "__main__":
    main()
