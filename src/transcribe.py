"""English and Telugu speech-to-text utilities and command-line interface."""

from __future__ import annotations

import argparse
import queue
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

if __package__:
    from .telugu_punctuation import punctuate_segments
else:
    from telugu_punctuation import punctuate_segments


@dataclass(frozen=True)
class TranscriptionResult:
    """A transcription and the metadata needed to export it."""

    text: str
    timestamp: datetime
    language: str


def record_audio(
    output_path: Path,
    stop_event: threading.Event,
    sample_rate: int = 16000,
    on_started: Optional[Callable[[], None]] = None,
) -> Path:
    """Capture mono audio until stop_event is set, then save it as a WAV file."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than zero.")

    import numpy as np
    import sounddevice as sd
    from scipy.io import wavfile

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio_frames: list[Any] = []

    def capture_frame(
        indata: Any,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        audio_frames.append(indata.copy())

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        callback=capture_frame,
    ):
        if on_started is not None:
            on_started()
        while not stop_event.wait(0.1):
            pass

    if not audio_frames:
        raise RuntimeError("No audio was captured from the microphone.")

    audio = np.concatenate(audio_frames, axis=0).reshape(-1)
    wavfile.write(str(output_path), sample_rate, audio)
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

    started_at = time.perf_counter()
    initial_prompts = {
        "en": "Hello, how are you? This is a clear English conversation.",
        "te": "నమస్కారం. మీరు ఎలా ఉన్నారు? ఇది స్పష్టమైన తెలుగు సంభాషణ.",
    }
    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        task="transcribe",
        vad_filter=vad_filter,
        vad_parameters={
            "threshold": 0.35,
            "min_silence_duration_ms": 700,
            "speech_pad_ms": 400,
        },
        condition_on_previous_text=False,
        initial_prompt=initial_prompts.get(
            language,
            "Hello, how are you? నమస్కారం. మీరు ఎలా ఉన్నారు?",
        ),
    )
    text = punctuate_segments(segments)
    print("Transcription took {:.2f} seconds.".format(time.perf_counter() - started_at))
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
        "--audio-file",
        dest="audio",
        type=Path,
        help="Existing audio file to transcribe; omit to record from the microphone.",
    )
    parser.add_argument(
        "--language",
        choices=("en", "te"),
        help="Force English or Telugu; omit to auto-detect.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the recording interface.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for generated .txt and .docx files (default: output).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "faster-whisper model name or local path; defaults to the Telugu "
            "CT2 model for --language te, otherwise small."
        ),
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

    if args.gui:
        if args.audio is not None:
            parser.error("--audio cannot be used with --gui.")
        return run_gui(args)

    if args.audio is not None and not args.audio.is_file():
        parser.error("audio file not found: {}".format(args.audio))

    print("Loading Whisper model...")
    model = _create_model(args)

    if args.audio is not None:
        audio_path = args.audio
        result = transcribe_audio(
            audio_path,
            model,
            language=args.language,
            vad_filter=not args.no_vad,
        )
    else:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "recording.wav"
            audio_path = record_from_terminal(audio_path)
            result = transcribe_audio(
                audio_path,
                model,
                language=args.language,
                vad_filter=not args.no_vad,
            )

    txt_path, docx_path = _save_exports(result, args.output_dir)
    print("Detected language: {}".format(result.language))
    print("Transcription: {}".format(result.text))
    print("Saved: {}".format(txt_path))
    print("Saved: {}".format(docx_path))
    return 0


def _create_model(args: argparse.Namespace) -> Any:
    """Create the configured Whisper model."""
    from faster_whisper import WhisperModel

    model_name = args.model
    if model_name is None:
        model_name = (
            "ukta-app/whisper-telugu-ct2"
            if args.language == "te"
            else "small"
        )

    return WhisperModel(
        model_name,
        device=args.device,
        compute_type=args.compute_type,
    )


def record_from_terminal(output_path: Path) -> Path:
    """Record audio between two Enter presses in the terminal."""
    input("Press Enter to start recording...")
    stop_event = threading.Event()
    recording_started = threading.Event()

    def wait_for_stop() -> None:
        recording_started.wait()
        try:
            input("Press Enter again to stop recording...")
        except EOFError:
            print("Input closed; stopping recording.")
        finally:
            stop_event.set()

    def announce_recording() -> None:
        print("Recording...")
        recording_started.set()

    stop_thread = threading.Thread(target=wait_for_stop, daemon=True)
    stop_thread.start()
    try:
        recorded_path = record_audio(
            output_path,
            stop_event,
            on_started=announce_recording,
        )
    except Exception:
        stop_event.set()
        raise

    stop_thread.join()
    print("Recording saved.")
    return recorded_path


def run_gui(args: argparse.Namespace) -> int:
    """Run the Tkinter recorder with capture and inference on worker threads."""
    import tkinter as tk
    from tkinter import messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    events: queue.Queue[tuple[str, Any]] = queue.Queue()
    model_state: dict[Optional[str], Any] = {}
    window_closed = threading.Event()
    active_stop_event: Optional[threading.Event] = None

    root = tk.Tk()
    root.title("English and Telugu Speech-to-Text")
    root.geometry("640x480")

    language_options = {"Auto": None, "English": "en", "Telugu": "te"}
    initial_language = {
        None: "Auto",
        "en": "English",
        "te": "Telugu",
    }[args.language]
    language_var = tk.StringVar(value=initial_language)
    status_var = tk.StringVar(value="Idle")

    controls = ttk.Frame(root, padding=12)
    controls.pack(fill="x")
    ttk.Label(controls, text="Language:").pack(side="left")
    language_selector = ttk.Combobox(
        controls,
        textvariable=language_var,
        values=tuple(language_options),
        state="readonly",
        width=12,
    )
    language_selector.pack(side="left", padx=(8, 16))

    start_button = ttk.Button(controls, text="Start Recording")
    start_button.pack(side="left", padx=4)
    stop_button = ttk.Button(controls, text="Stop & Transcribe", state="disabled")
    stop_button.pack(side="left", padx=4)

    ttk.Label(root, textvariable=status_var, padding=(12, 4)).pack(anchor="w")
    ttk.Label(root, text="Transcript preview:", padding=(12, 4)).pack(anchor="w")
    preview = ScrolledText(root, wrap="word", height=18, state="disabled")
    preview.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    def set_preview(text: str) -> None:
        preview.configure(state="normal")
        preview.delete("1.0", "end")
        preview.insert("1.0", text)
        preview.configure(state="disabled")

    def start_recording() -> None:
        nonlocal active_stop_event
        if active_stop_event is not None:
            return

        stop_event = threading.Event()
        active_stop_event = stop_event
        language_selector.configure(state="disabled")
        start_button.configure(state="disabled")
        stop_button.configure(state="normal")
        set_preview("")
        selected_language = language_options[language_var.get()]

        def transcribe_worker() -> None:
            try:
                model = model_state.get(selected_language)
                if model is None:
                    events.put(("status", "Loading Whisper model..."))
                    model_args = argparse.Namespace(**vars(args))
                    model_args.language = selected_language
                    model = _create_model(model_args)
                    model_state[selected_language] = model

                with tempfile.TemporaryDirectory() as temporary_directory:
                    audio_path = Path(temporary_directory) / "recording.wav"
                    record_audio(
                        audio_path,
                        stop_event,
                        on_started=lambda: events.put(("status", "Recording...")),
                    )
                    if window_closed.is_set():
                        return

                    events.put(("status", "Transcribing..."))
                    result = transcribe_audio(
                        audio_path,
                        model,
                        language=selected_language,
                        vad_filter=not args.no_vad,
                    )
                    txt_path, docx_path = _save_exports(result, args.output_dir)
                    events.put(("done", (result, txt_path, docx_path)))
            except Exception as error:
                events.put(("error", error))

        threading.Thread(target=transcribe_worker, daemon=True).start()

    def stop_recording() -> None:
        if active_stop_event is not None:
            stop_button.configure(state="disabled")
            active_stop_event.set()

    start_button.configure(command=start_recording, state="disabled")
    stop_button.configure(command=stop_recording)

    def process_events() -> None:
        nonlocal active_stop_event
        while True:
            try:
                event_name, payload = events.get_nowait()
            except queue.Empty:
                break

            if event_name == "model_ready":
                language, model = payload
                model_state[language] = model
                status_var.set("Idle")
                set_preview("Ready to record.")
                start_button.configure(state="normal")
            elif event_name == "model_error":
                status_var.set("Idle")
                set_preview("Could not load the Whisper model: {}".format(payload))
                messagebox.showerror("Model error", str(payload), parent=root)
            elif event_name == "status":
                status_var.set(payload)
            elif event_name == "done":
                result, txt_path, docx_path = payload
                set_preview(result.text)
                status_var.set("Done")
                messagebox.showinfo(
                    "Transcription complete",
                    "Saved files:\n{}\n{}".format(txt_path, docx_path),
                    parent=root,
                )
                active_stop_event = None
                language_selector.configure(state="readonly")
                start_button.configure(state="normal")
                stop_button.configure(state="disabled")
            elif event_name == "error":
                set_preview("Transcription failed: {}".format(payload))
                status_var.set("Idle")
                active_stop_event = None
                language_selector.configure(state="readonly")
                start_button.configure(state="normal" if model_state else "disabled")
                stop_button.configure(state="disabled")
                messagebox.showerror("Recording error", str(payload), parent=root)

        if root.winfo_exists():
            root.after(100, process_events)

    def load_model_worker() -> None:
        try:
            events.put(("model_ready", (args.language, _create_model(args))))
        except Exception as error:
            events.put(("model_error", error))

    def close_window() -> None:
        window_closed.set()
        if active_stop_event is not None:
            active_stop_event.set()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_window)
    set_preview("Loading Whisper model...")
    threading.Thread(target=load_model_worker, daemon=True).start()
    root.after(100, process_events)
    root.mainloop()
    return 0


def _save_exports(
    result: TranscriptionResult,
    output_directory: Path,
) -> tuple[Path, Path]:
    """Write both supported export formats with a shared filename."""
    output_directory = Path(output_directory)
    filename_timestamp = result.timestamp.strftime("%Y%m%d_%H%M%S_%f")
    base_path = output_directory / "transcription_{}".format(filename_timestamp)
    txt_path = save_txt(result, base_path.with_suffix(".txt"))
    docx_path = save_docx(result, base_path.with_suffix(".docx"))
    return txt_path, docx_path


if __name__ == "__main__":
    raise SystemExit(main())
