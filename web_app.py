"""Local browser interface for the English and Telugu speech-to-text app."""

from __future__ import annotations

import argparse
import logging
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from src.transcribe import _create_model, _save_exports, transcribe_audio


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "output"
INDEX_PATH = ROOT_DIR / "templates" / "index.html"
SUPPORTED_AUDIO_SUFFIXES = {
    ".aac",
    ".flac",
    ".m4a",
    ".mp3",
    ".mp4",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}

app = FastAPI(title="Local Speech to Text")
logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, object] = {}
_MODEL_LOCK = threading.Lock()
_TRANSCRIPTION_LOCKS = {
    "en": threading.Lock(),
    "te": threading.Lock(),
}


def _get_model(language: str) -> object:
    """Load each requested Whisper model once and reuse it for later requests."""
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(language)
        if model is None:
            model_args = argparse.Namespace(
                model=None,
                language=language,
                device="cpu",
                compute_type="int8",
            )
            model = _create_model(model_args)
            _MODEL_CACHE[language] = model
    return model


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the browser interface."""
    return HTMLResponse(INDEX_PATH.read_text(encoding="utf-8"))


@app.post("/api/transcribe")
def api_transcribe(
    file: UploadFile = File(...),
    language: Literal["en", "te"] = Form(...),
) -> dict[str, object]:
    """Transcribe an uploaded recording and return its export links."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_AUDIO_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported audio file type. Use WAV, MP3, M4A, OGG, FLAC, or WebM.",
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    audio_path = OUTPUT_DIR / "audio_{}{}".format(timestamp, suffix)

    try:
        with audio_path.open("wb") as saved_audio:
            shutil.copyfileobj(file.file, saved_audio)
        if audio_path.stat().st_size == 0:
            audio_path.unlink()
            raise HTTPException(status_code=400, detail="The uploaded audio file is empty.")

        with _TRANSCRIPTION_LOCKS[language]:
            model = _get_model(language)
            started_at = time.perf_counter()
            result = transcribe_audio(audio_path, model, language=language)
            duration_sec = round(time.perf_counter() - started_at, 2)

        txt_path, docx_path = _save_exports(result, OUTPUT_DIR)
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Transcription request failed.")
        raise HTTPException(
            status_code=500,
            detail="Transcription failed. Check the server log for details.",
        ) from error
    finally:
        file.file.close()

    return {
        "transcript": result.text,
        "duration_sec": duration_sec,
        "language": result.language,
        "audio_filename": audio_path.name,
        "txt_filename": txt_path.name,
        "txt_url": "/api/download/{}".format(txt_path.name),
        "docx_filename": docx_path.name,
        "docx_url": "/api/download/{}".format(docx_path.name),
    }


@app.get("/api/download/{filename}")
def api_download(filename: str) -> FileResponse:
    """Download a file only when it is a direct child of the output folder."""
    if (
        filename in (".", "..")
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
    ):
        raise HTTPException(status_code=404, detail="File not found.")

    output_root = OUTPUT_DIR.resolve()
    file_path = (output_root / filename).resolve()
    if file_path.parent != output_root or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path=file_path, filename=filename)
