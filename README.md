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

Models run locally through `faster-whisper`; no transcription API or paid
service is used. Model files must be downloaded or otherwise available in the
local cache before they can be used offline. English uses `small` by default;
Telugu uses the pre-converted `ukta-app/whisper-telugu-ct2` model. Both use
CPU inference with int8 compute by default.

## Usage

Run from the project root. With no `--audio` argument, terminal mode waits for
Enter to start microphone recording and another Enter to stop and transcribe:

```powershell
python src\transcribe.py
```

Run English or Telugu transcription from the microphone (press Enter to start
recording, then Enter again to stop):

```powershell
python src\transcribe.py --language en
python src\transcribe.py --language te
```

Omit `--language` for automatic detection. You can also transcribe an existing
audio file using either `--audio-file` or its `--audio` alias:

```powershell
python src\transcribe.py --audio-file path\to\consultation.wav --language en
python src\transcribe.py --audio-file path\to\consultation.wav --language te
```

By default, both exports are saved in `output\` as timestamped UTF-8 `.txt`
and `.docx` files containing the language and transcription.

Open the optional desktop interface with a language selector, recording
controls, live status, and transcript preview:

```powershell
python src\transcribe.py --gui
```

## Local browser interface

From the project root, install the requirements into the interpreter used for
the server, then launch it:

```powershell
& 'c:\Users\vanda\AppData\Local\Microsoft\WindowsApps\python3.12.exe' -m pip install -r requirements.txt
& 'c:\Users\vanda\AppData\Local\Microsoft\WindowsApps\python3.12.exe' -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser to record from
your microphone or upload an audio clip. The requested Whisper model loads on
first use and is reused for later requests in that language. Audio recordings
and timestamped `.txt` and `.docx` exports are saved in `output\`.

Choose another output directory or provide a custom model name/path with:

```powershell
python src\transcribe.py --audio-file path\to\consultation.wav --output-dir exports
python src\transcribe.py --language te --model models\whisper-telugu-medium-ct2
```

Voice activity detection is enabled by default to filter silent segments. Use
`--no-vad` to disable it. The elapsed transcription time is printed after
processing.

To optionally convert the original Telugu Transformers model to a local
CTranslate2 int8 model, run:

```powershell
ct2-transformers-converter --model vasista22/whisper-telugu-medium --output_dir models\whisper-telugu-medium-ct2 --quantization int8 --copy_files tokenizer.json preprocessor_config.json
```

Then pass the generated directory with `--model`, as shown above. The
converter and model files are free to use; downloading them initially requires
an internet connection, but inference can run offline once the files are
available locally.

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

Rule-based Telugu and English punctuation helpers are in
`src/telugu_punctuation.py`. Run their focused tests from the project root with:

```powershell
python -m unittest discover -s tests -v
```

This starter only transcribes speech. It does not interpret clinical content
or provide medical advice.
