"""English and Telugu speech-to-text utilities and command-line interface."""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence


@dataclass(frozen=True)
class TranscriptionResult:
    """A transcription and the metadata needed to export it."""

    text: str
    timestamp: datetime
    language: str


def record_audio(
    duration_seconds: float,
    output_path: Path,
    sample_rate: int = 16000,
) -> Path:
    """Record mono microphone audio and save it as a WAV file."""
    if duration_seconds <= 0:
        raise ValueError("Recording duration must be greater than zero.")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than zero.")

    import numpy as np
    import sounddevice as sd
    from scipy.io import wavfile

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Recording...")
    audio = sd.rec(
        int(duration_seconds * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    wavfile.write(
        str(output_path),
        sample_rate,
        np.asarray(audio, dtype=np.float32).reshape(-1),
    )
    print("Recording saved.")
    return output_path


def transcribe_audio(
    audio_path: Path,
    model: Any,
    language: Optional[str] = None,
    vad_filter: bool = True,
) -> TranscriptionResult:
    """Transcribe an audio file, optionally forcing English or Telugu."""
    if language not in (None, "en", "te"):
        raise ValueError("Language must be 'en', 'te', or None for auto-detection.")

    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError("Audio file not found: {}".format(audio_path))

    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=vad_filter,
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    detected_language = info.language
    return TranscriptionResult(
        text=text,
        timestamp=datetime.now().astimezone(),
        language=detected_language,
    )


def save_txt(result: TranscriptionResult, output_path: Path) -> Path:
    """Save a transcription and its metadata as UTF-8 text."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        output_file.write("Timestamp: {}\n".format(result.timestamp.isoformat(timespec="seconds")))
        output_file.write("Language: {}\n\n".format(result.language))
        output_file.write(result.text)
        output_file.write("\n")
    return output_path


def save_docx(result: TranscriptionResult, output_path: Path) -> Path:
    """Save a formatted transcription and its metadata as a Word document."""
    from docx import Document

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    document = Document()
    document.add_heading("Speech Transcription", level=1)
    document.add_paragraph(
        "Timestamp: {}".format(result.timestamp.isoformat(timespec="seconds"))
    )
    document.add_paragraph("Language: {}".format(result.language))
    document.add_heading("Transcription", level=2)
    document.add_paragraph(result.text)
    document.save(str(output_path))
    return output_path


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Transcribe English or Telugu speech from a file or microphone."
    )
    parser.add_argument(
        "--audio",
        type=Path,
        help="Existing audio file to transcribe; omit to record from the microphone.",
    )
    parser.add_argument(
        "--language",
        choices=("en", "te"),
        help="Force English or Telugu; omit to auto-detect.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Microphone recording duration in seconds (default: 10).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for generated .txt and .docx files (default: output).",
    )
    parser.add_argument(
        "--model",
        default="small",
        help="faster-whisper model name (default: small).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device, such as cpu or cuda (default: cpu).",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="faster-whisper compute type (default: int8).",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable voice activity detection filtering.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command-line transcription workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.audio is None and args.duration <= 0:
        parser.error("--duration must be greater than zero.")
    if args.audio is not None and not args.audio.is_file():
        parser.error("audio file not found: {}".format(args.audio))

    from faster_whisper import WhisperModel

    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
    )

    if args.audio is not None:
        audio_path = args.audio
        result = transcribe_audio(
            audio_path,
            model,
            language=args.language,
            vad_filter=not args.no_vad,
        )
        _save_exports(result, args.output_dir)
    else:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "recording.wav"
            record_audio(args.duration, audio_path)
            result = transcribe_audio(
                audio_path,
                model,
                language=args.language,
                vad_filter=not args.no_vad,
            )
            _save_exports(result, args.output_dir)

    print("Detected language: {}".format(result.language))
    print("Transcription: {}".format(result.text))
    return 0


def _save_exports(result: TranscriptionResult, output_directory: Path) -> None:
    """Write both supported export formats with a shared filename."""
    output_directory = Path(output_directory)
    filename_timestamp = result.timestamp.strftime("%Y%m%d_%H%M%S_%f")
    base_path = output_directory / "transcription_{}".format(filename_timestamp)
    txt_path = save_txt(result, base_path.with_suffix(".txt"))
    docx_path = save_docx(result, base_path.with_suffix(".docx"))
    print("Saved: {}".format(txt_path))
    print("Saved: {}".format(docx_path))


if __name__ == "__main__":
    raise SystemExit(main())
