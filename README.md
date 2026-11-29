# silero-onnx-tts 🔊

Generate a 48 kHz WAV from text with Silero voices. All 12 checkpoints run on CPU through ONNX Runtime. Use the CLI for a quick recording or call the engine from Python.

[Quickstart](#quickstart) · [Features](#features) · [CLI](#cli) · [Models](#models) · [Python API](#python-api)

<a id="quickstart"></a>

## 🚀 Quickstart

**1. 🛠️ Install**

From the repository directory, using Python 3.12 or later:

```bash
python -m pip install .
```

<details>
<summary>🐍 Install in a virtual environment (recommended)</summary>

Use these commands instead of the installation above if you want an isolated
runtime environment or your system does not allow direct pip installation.

**🪟 Windows · PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
```

**🐚 Linux / macOS · bash or zsh**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Keep this environment active for everyday use (including steps 2 and 3).
Run `deactivate` when you are finished.

</details>

**2. 📦 Get the models**

<details open>
<summary>📥 Download a model automatically</summary>

```bash
# Download and verify the Russian checkpoint into your user model directory.
silero-onnx models download v5_6_ru

# List locally available checkpoints (no network access).
silero-onnx models list
```

The downloader selects the checkpoint ZIP from the latest stable
[GitHub Release](https://github.com/some1-in-here/silero-tts-onnx/releases),
checks its published SHA-256 and size, and installs it without overwriting
existing models. No release tag is hardcoded. All checkpoints use the same
asset naming convention. If a checkpoint ZIP is not available in the latest
stable release, use the local export option below.

To download from a fork or a renamed GitHub repository, set
`SILERO_ONNX_MODELS_REPOSITORY` to its `owner/repo` (not a URL).
The default is `some1-in-here/silero-tts-onnx`. This changes the source
of future downloads only; existing local models are not replaced.

**PowerShell**
```powershell
$env:SILERO_ONNX_MODELS_REPOSITORY = 'your-name/your-fork'
silero-onnx models download v5_6_ru
```

**bash / zsh**
```bash
SILERO_ONNX_MODELS_REPOSITORY=your-name/your-fork silero-onnx models download v5_6_ru
```

</details>

<details>
<summary>🏗️ Export ONNX locally from the original Silero checkpoints</summary>

Open a separate terminal in the repository directory (without the runtime
`.venv` active). Create a temporary build environment for PyTorch:

**🪟 PowerShell**
```powershell
py -3.12 -m venv .venv-build
.\.venv-build\Scripts\Activate.ps1
$env:PYTHONUTF8 = '1'
```

**🐚 bash / zsh**
```bash
python3 -m venv .venv-build
source .venv-build/bin/activate
```

Run these commands in the build environment:

```bash
# Install the export dependencies (including PyTorch).
python -m pip install -r scripts/requirements-export.txt

# Download and export the Russian v5_6_ru checkpoint.
python scripts/export.py --v5_6_ru

# Leave the build environment.
deactivate
```

To export other checkpoints, replace `--v5_6_ru` with their IDs (e.g. `--v3_en`),
or use `--all-checkpoints` to export all 12. Each bundle is saved to
`models/onnx/<checkpoint-id>/`. Run `python scripts/export.py --help` for all options.

Return to the original terminal from step 1 and continue with step 3.
If you chose the optional runtime `.venv`, it should still be active there.
You can delete `.venv-build` after a successful export; the ONNX models remain.
[Export guide](scripts/README.md)

</details>

**3. 🔊 Generate your first WAV.**

```bash
# Write hello.wav using the Russian voice xenia.
silero-onnx --model-version v5_6_ru --speaker xenia "Привет, мир!" -o hello.wav
```

Open `hello.wav` in your audio player. Keep each checkpoint in its own directory when you try another voice.

<a id="features"></a>

## ✨ Features

- 🎙️ **Choose a voice.** The Russian models include `aidar`, `baya`, `eugene`, `kseniya` and `xenia`. Ten more checkpoints cover English, German, Spanish, French and multilingual voice sets.
- 🧠 **Read Russian naturally.** Both Russian models expand numbers and abbreviations, place stress and resolve homographs. Write `з+амок` or `зам+ок` to choose the stressed vowel yourself.
- ✨ **Shape the delivery.** Use SSML for pauses, rate and pitch in Russian. With `v5_6_ru`, emphasize a word with `**важно**` or bring it into focus with `*важно*`.
- 📦 **Keep the runtime small.** Download just the checkpoint you want. PyTorch is only required when exporting models.

<a id="cli"></a>

## ⌨️ CLI

```bash
# Discover checkpoints and see the available options
silero-onnx --model-list
silero-onnx --help
silero-onnx models --help

# Download on demand before synthesis, if no local bundle is available.
silero-onnx --download --model-version v5_6_ru "Привет, мир!" -o hello.wav

# After obtaining v3_en: list the bundle’s languages and voices
silero-onnx --models-dir models/onnx/v3_en --model-version v3_en --language-list
silero-onnx --models-dir models/onnx/v3_en --model-version v3_en --language en --speaker-list

# Print ready-to-run examples for Russian voices, emphasis and SSML
silero-onnx --examples
```

<details>
<summary>📋 Full output of silero-onnx --examples</summary>

```text
📌 Basic
  silero-onnx "Привет! Меня зовут Ксения." -o out.wav

🎯 Versions (default is v5_6_ru)
  silero-onnx "Это версия по умолчанию. Вот слово с нажимом: **важно**." -o v56.wav
  silero-onnx --model-version v5_ru "Классическая версия: **звёздочки** здесь не работают." -o v5.wav
  silero-onnx --model-list

✨ Emphasis (**word** emphasized, *word* focused, <intensity=0..3> strength)
  silero-onnx "Сначала с нажимом: **важно**. Потом без нажима: важно." -o emph.wav
  silero-onnx "Сначала в фокусе: *важно*. Потом без фокуса: важно." -o focus.wav
  silero-onnx "<intensity=1>Фокус слабее: *важно*.</intensity>" -o focus1.wav
  silero-onnx "<intensity=3>Фокус сильнее: *важно*.</intensity>" -o focus3.wav

🎙️ Voices
  silero-onnx --speaker-list
  silero-onnx "Так звучит этот голос." -o voice-baya.wav --speaker baya

✍️ Stress marks (+) go BEFORE the stressed vowel and win
  silero-onnx "З+амок был открыт." -o castle.wav --speaker baya
  silero-onnx "Зам+ок был открыт." -o lock.wav --speaker baya

⏱️ Punctuation shapes delivery (measured, not decorative: '...' resculpts phrasing, '—' adds a beat)
  silero-onnx "Подожди... Продолжаю." -o dots.wav
  silero-onnx "Он — молодец." -o dash.wav

⚡ SSML (needs --ssml; <speak> root is mandatory)
  <break> — exact pauses (ms, whole seconds, strength):
  silero-onnx --ssml "<speak>Сейчас будет пауза. <break time='500ms'/> Вот она была.</speak>" -o pause-500ms.wav
  silero-onnx --ssml "<speak>Сейчас будет пауза. <break time='2s'/> Вот она была.</speak>" -o pause-2s.wav
  silero-onnx --ssml "<speak>Сейчас будет пауза. <break strength='weak'/> Вот она была.</speak>" -o pause-weak.wav
  silero-onnx --ssml "<speak>Первая часть. <break strength='x-strong'/> Вторая часть после очень длинной паузы.</speak>" -o pause-x-strong.wav
  silero-onnx --ssml "<speak>Раз. <break time='250ms'/> Два. <break strength='strong'/> Три.</speak>" -o pause-mixed.wav
  <prosody> — the speech announces itself:
  silero-onnx --ssml "<speak><prosody rate='fast'>Я говорю быстро-быстро!</prosody> <prosody rate='slow'>А теперь медленно и размеренно.</prosody>А теперь как обычно.</speak>" -o rate.wav
  silero-onnx --ssml "<speak><prosody pitch='high'>Здесь я говорю высоко.</prosody> <prosody pitch='low'>А здесь низко.</prosody></speak>" -o pitch.wav
  silero-onnx --ssml "<speak><prosody rate='slow' pitch='low'>Говорю медленно и низко.</prosody></speak>" -o slow-low.wav
  silero-onnx --ssml "<speak><prosody rate='slow'>Говорю медленно, <prosody pitch='high'>а это слово высоко</prosody> и снова ровно.</prosody></speak>" -o nested.wav
  <p> and <s> — paragraph/sentence breaks (x-strong/strong):
  silero-onnx --ssml "<speak><s>Это конец первого предложения.</s><s>А это начало второго.</s></speak>" -o sentences.wav
  NOTE: without --ssml, tags are plain text — <break .../> gets vocalized (numbers inside expand), it never pauses.
  NOTE: <intensity> and **/ * markers are v5_6_ru only.

📁 Custom models
  silero-onnx --models-dir D:\models\silero\onnx "Привет из указанной папки моделей!" -o models-dir.wav
```

</details>

Set `SILERO_ONNX_MODELS` to a checkpoint directory or a root containing checkpoint subdirectories to omit `--models-dir`. Both the CLI and Python API also look in the user model directory (`%LOCALAPPDATA%/silero-onnx/models` on Windows, `~/.local/share/silero-onnx/models` on Linux, `~/Library/Application Support/silero-onnx/models` on macOS), then in local `models/onnx/`. An explicit path or environment override never silently falls back. Downloads are opt-in: use `models download CHECKPOINT` or `--download` for synthesis. The former installs in the user model directory (or `--models-dir ROOT`), while the latter never overrides a configured path. Ordinary CLI and Python inference remain offline.

<a id="models"></a>

## 🗂️ Models

<details open>
<summary>🎙️ V5 · Russian checkpoints (default: v5_6_ru)</summary>

| Checkpoint | Languages | Capabilities |
|---|---|---|
| `v5_6_ru` | Russian | Automatic stress, homograph resolution, question intonation, emphasis and focus, SSML |
| `v5_ru` | Russian | Automatic stress, homograph resolution, SSML |

</details>

The ten fixed-voice checkpoints below take plain text. Expand numbers before synthesis. [Multilingual input guide](docs/multilingual.md)

<details>
<summary>🌐 V5 · Multilingual checkpoints</summary>

| Checkpoint | Languages | Capabilities |
|---|---|---|
| `v5_turkic` | Chuvash, Crimean Tatar, Gagauz, Karakalpak, Kyrgyz, Khakas, Sakha, Siberian Tatar, Tatar, Tajik, Turkmen, Tuvan, Uzbek, Kalmyk | Language-specific voices |
| `v5_caucasian` | Abaza, Adyghe, Aghul, Avar, Chechen, Dargin, Ingush, Kabardian, Karachay-Balkar, Kumyk, Lak, Lezgin, Ossetian, Tabasaran, Tsakhur | Language-specific voices |
| `v5_cis_base_nostress` | Azerbaijani, Bashkir, Belarusian, Chuvash, Erzya, Armenian, Georgian, Kazakh, Kabardian, Kyrgyz, Khakas, Moksha, Russian, Sakha, Tatar, Tajik, Udmurt, Ukrainian, Uzbek, Kalmyk | Supply stress for Slavic languages |
| `v5_cis_ext` | Chuvash, Kazakh, Tatar, Ukrainian, Uzbek, Kalmyk | Supply stress for every language |

</details>

<details>
<summary>🌐 V4 · Indic and Cyrillic checkpoints</summary>

| Checkpoint | Languages | Capabilities |
|---|---|---|
| `v4_indic` | Bengali, Gujarati, Hindi, Kannada, Malayalam, Manipuri, Rajasthani, Tamil, Telugu | Fixed voices with ISO-romanized input |
| `v4_cyrillic` | Avar, Bashkir, Bulgarian, Chechen, Chuvash, Erzya, Kazakh, Khakas, Komi-Zyrian, Karachay-Balkar, Lezgin, Meadow Mari, Hill Mari, Nogai, Ossetian, Russian, Sakha, Tatar, Tuvan, Udmurt, Uzbek, Kalmyk | Fixed voices with Cyrillic input |

</details>

<details>
<summary>🌐 V3 · English, German, Spanish and French</summary>

| Checkpoint | Languages | Capabilities |
|---|---|---|
| `v3_en` | English | 118 fixed voices |
| `v3_de` | German | 5 fixed voices |
| `v3_es` | Spanish | 3 fixed voices |
| `v3_fr` | French | 6 fixed voices |

</details>

Older releases bundle both Russian checkpoints in `silero_onnx_models.zip`.

<a id="python-api"></a>

## 🐍 Python API

Point `model_dir` at the extracted or exported checkpoint directory.

<details open>
<summary>🎙️ v5_6_ru · Russian with emphasis</summary>

```python
from silero_onnx import SileroTTS

tts = SileroTTS(version="v5_6_ru", model_dir="models/onnx/v5_6_ru")
tts.synthesize_to_file("Меня зовут **Ксения**.", "russian.wav", speaker="xenia")
```

</details>

<details>
<summary>🌍 v5_cis_ext · Ukrainian with explicit stress</summary>

```python
from silero_onnx import SileroTTS

tts = SileroTTS(version="v5_cis_ext", model_dir="models/onnx/v5_cis_ext")
voice = tts.speakers_for("ukr")[0]
tts.synthesize_to_file("Любл+ю сл+ухати к+азки.", "ukrainian.wav", speaker=voice, lang="ukr")
```

</details>

<details>
<summary>🗣️ v4_indic · Hindi with ISO-romanized text</summary>

```python
from silero_onnx import SileroTTS

tts = SileroTTS(version="v4_indic", model_dir="models/onnx/v4_indic")
audio, durations = tts.synthesize("prasidda kabīra adhyētā", speaker="hindi_female", lang="hindi")
print(f"{len(audio) / 48000:.2f} seconds")
```

</details>

[Export your own models](scripts/README.md) · [Development and tests](DEVELOPMENT.md) · [License (CC BY-NC-SA 4.0)](LICENSE) · [Model licenses and attribution](MULTILINGUAL-NOTICES.md)
