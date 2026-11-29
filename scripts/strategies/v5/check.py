"""Russian v5/v5.6 robustness and smoke checks, including shared graphs."""
import json
import os
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])

ROBUST_SEED = 42


def _robustness(sessions, failures):
    """Seeded multi-shape ORT runs (numpy only): finite outputs, no hangs."""
    import numpy as np

    rng = np.random.RandomState(ROBUST_SEED)
    total, bad = 0, 0

    def run(sess, feeds, tag):
        nonlocal total, bad
        total += 1
        try:
            outs = sess.run(None, feeds)
        except Exception as e:
            failures.append(tag + " ORT run failed: " + str(e)[:200])
            bad += 1
            return
        shapes = ",".join(str(tuple(o.shape)) for o in outs)
        if not all(np.all(np.isfinite(o)) for o in outs):
            failures.append(tag + " non-finite output " + shapes)
            bad += 1
            return
        print("robust " + tag + " " + shapes, flush=True)

    if "acoustic_v5_ru.onnx" in sessions:
        # -- v5_ru sessions -------------------------------------------------
        for T in (12, 45, 130):
            run(sessions["acoustic_v5_ru.onnx"],
                {"sequence": rng.randint(0, 47, (1, T)).astype(np.int64),
                 "speaker_ids": np.array([3], dtype=np.int64),
                 "durs_rate": np.ones((1, T), dtype=np.float32),
                 "pitch_coefs": np.ones((1, T), dtype=np.float32)},
                "acoustic T=%d" % T)
        for T in (24, 200, 511):
            run(sessions["vocoder_v5_ru.onnx"],
                {"mel": (rng.randn(1, 192, T) * 0.5).astype(np.float32)},
                "vocoder T=%d" % T)
        for T in (16, 90, 300):
            run(sessions["istft_48k.onnx"],
                {"mag": (np.abs(rng.randn(1, 1201, T)) * 0.5).astype(np.float32),
                 "x": (rng.randn(1, 1201, T) * 0.5).astype(np.float32),
                 "y": (rng.randn(1, 1201, T) * 0.5).astype(np.float32)},
                "istft T=%d" % T)

    # -- shared frontend sessions ---------------------------------------
    with open(os.path.join(ROOT, "silero_onnx", "data", "tokenizer.json"),
              encoding="utf-8") as f:
        n_vocab = len(json.load(f)["vocab"])
    for B, T in ((1, 20), (3, 48), (2, 33)):
        st = [int(rng.randint(1, T - 1)) for _ in range(B)]
        en = [int(min(T - 1, s + rng.randint(1, 5))) for s in st]
        run(sessions["silero_stress.onnx"],
            {"input_ids": rng.randint(0, n_vocab, (B, T)).astype(np.int64),
             "homo_start_ids": np.array(st, dtype=np.int64),
             "homo_end_ids": np.array(en, dtype=np.int64)},
            "stress B=%d/T=%d" % (B, T))
    from silero_onnx.ngram_accentor import OnnxNgram
    probe = OnnxNgram.__new__(OnnxNgram)
    with open(os.path.join(ROOT, "silero_onnx", "data", "ngrams.json"),
              encoding="utf-8") as f:
        probe.ngram_dict = json.load(f)
    from silero_onnx.ngram_accentor import featurize
    pool = ["замок", "был", "открыт", "меня", "зовут", "лева", "королев",
            "и", "уже", "готов", "привет", "мир"]
    for W in (1, 5, 12):
        words = [pool[i % len(pool)] for i in rng.randint(0, len(pool), W)]
        ind, offs = featurize(words, probe.ngram_dict)
        run(sessions["ngram_core.onnx"], {"ind": ind, "offsets": offs},
            "ngram W=%d" % W)

    if "acoustic_v5_6_ru.onnx" in sessions:
        # -- v5_6_ru sessions -------------------------------------------------
        # Feeds mirror the engine operating point: type_ids < 12 for the dur
        # predictor, base ids (ti % 6) for pitch, gt_durs linear, gt_pitch raw,
        # per-token pitch_coefs, focus_mask in {0, 3} (see
        # scripts/strategies/v5_6/export.py).
        for T in (12, 45, 130):
            seq = rng.randint(0, 47, (1, T)).astype(np.int64)
            spk = np.array([3], dtype=np.int64)
            ti = rng.randint(0, 12, (1, T)).astype(np.int64)
            fm = rng.choice([0, 3], size=(1, T)).astype(np.int64)
            mask = seq == 0
            run(sessions["dur_predictor_v5_6_ru.onnx"],
                {"text": seq, "speaker_ids": spk, "mask": mask,
                 "type_ids": ti, "focus_mask": fm},
                "dur56 T=%d" % T)
            run(sessions["pitch_predictor_v5_6_ru.onnx"],
                {"text": seq, "speaker_ids": spk, "mask": mask,
                 "type_ids": ti % 6, "focus_mask": fm},
                "pitch56 T=%d" % T)
            run(sessions["acoustic_v5_6_ru.onnx"],
                {"sequence": seq, "speaker_ids": spk,
                 "durs_rate": np.ones((1, T), dtype=np.float32),
                 "gt_durs": rng.uniform(0.5, 4.0, (1, T)).astype(np.float32),
                 # rank 3, like the pitch predictor's own output (1, 1, T);
                 # non-unit coefficients exercise update_pitch_coef
                 "gt_pitch": rng.rand(1, 1, T).astype(np.float32),
                 "pitch_coefs": rng.uniform(0.75, 1.25, (1, T)).astype(
                     np.float32),
                 "type_ids": ti, "focus_mask": fm},
                "acoustic56 T=%d" % T)
        for T in (24, 200, 400):
            run(sessions["vocoder_v5_6_ru.onnx"],
                {"mel": (rng.randn(1, 192, T) * 0.5).astype(np.float32)},
                "vocoder56 T=%d" % T)

    print("robustness: %d runs (seed %d), %d bad"
          % (total, ROBUST_SEED, bad), flush=True)



def check(checkpoint, directory, sessions):
    failures = []
    _robustness(sessions, failures)
    if failures:
        raise ValueError("; ".join(failures))
    from silero_onnx import SileroTTS
    import numpy as np
    text = "Привет! Меня зовут **Ксения**." if checkpoint == "v5_6_ru" else "Привет."
    audio, _dur = SileroTTS(model_dir=str(directory), version=checkpoint).synthesize(text, speaker="xenia")
    if audio.dtype != np.float32 or not np.all(np.isfinite(audio)) or len(audio) <= 1000:
        raise ValueError("Invalid Russian smoke synthesis")
    print(f"OK smoke synthesis {checkpoint} ({len(audio)} samples)", flush=True)
