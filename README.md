# English and Telugu Speech-to-Text Starter

A small Python command-line application for transcribing English and Telugu
speech with `faster-whisper`. It can record from a microphone or transcribe an
existing audio file, and exports both UTF-8 `.txt` and formatted `.docx` files.

## Requirements

- Python 3.9 or later
- A working microphone and audio input device for microphone recording
- For GPU inference, a compatible CUDA setup; CPU inference is the default

## Installation

Create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The selected Whisper model is downloaded by `faster-whisper` the first time it
is used. The default model is `small`; model size affects download size,
transcription speed, and accuracy.

## Usage

Run from the project root. With no `--audio` argument, terminal mode waits for
Enter to start microphone recording and another Enter to stop and transcribe:

```powershell
python src\transcribe.py
```

Force a language (`en` or `te`), or omit `--language` for automatic detection:

```powershell
python src\transcribe.py --language te
python src\transcribe.py --language en
```

Open the optional desktop interface with a language selector, recording
controls, live status, and transcript preview:

```powershell
python src\transcribe.py --gui
```

Transcribe an existing audio file instead of recording:

```powershell
python src\transcribe.py --audio path\to\consultation.wav
python src\transcribe.py --audio path\to\consultation.wav --language te
```

By default, both exports are saved in `output\`. Choose another output
directory, model, or inference device with:

```powershell
python src\transcribe.py --audio path\to\consultation.wav --output-dir exports
python src\transcribe.py --audio path\to\consultation.wav --model medium --device cuda --compute-type float16
```

Voice activity detection is enabled by default to filter silent segments. Use
`--no-vad` to disable it.

## PyAV compatibility

The `av>=11,<19` requirement avoids a compatibility issue where installed
versions of `faster-whisper` pass an argument that PyAV 19 removed. If you
already installed dependencies before this constraint was added, update PyAV
in the active environment:

```powershell
python -m pip install --upgrade "av>=11,<19"
```

## Python functions

`src/transcribe.py` keeps recording, transcription, and `.txt`/`.docx` export
in separate functions. The `TranscriptionResult` includes recognized text,
the local timestamp, and the language reported by the model, making the result
straightforward to pass into later clinical extraction components.

This starter only transcribes speech. It does not interpret clinical content
or provide medical advice.
