"""Lightweight rule-based punctuation for Telugu and English transcripts."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Optional


TELUGU_EXCLAMATION_WORDS = {
    "అయ్యో",
    "అబ్బా",
    "అబ్బో",
    "బాబోయ్",
    "భలే",
    "ఆహా",
    "వావ్",
    "ఛీ",
    "అరే",
    "హమ్మయ్య",
    "అద్భుతం",
    "సూపర్",
}
ENGLISH_EXCLAMATION_WORDS = {
    "wow",
    "ouch",
    "oh",
    "hey",
    "great",
    "awesome",
    "amazing",
}

_TELUGU_QUESTION_WORDS = {
    "ఏంటి",
    "ఏమిటి",
    "ఎలా",
    "ఎప్పుడు",
    "ఎక్కడ",
    "ఎందుకు",
    "ఎవరు",
    "కదా",
    "లేదా",
    "ఉందా",
}
_TELUGU_QUESTION_ENDINGS = ("ా", "వా", "దా", "నా", "రా", "లా")
_ENGLISH_QUESTION_STARTERS = {
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "which",
    "whose",
    "whom",
    "am",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
    "can",
    "could",
    "will",
    "would",
    "shall",
    "should",
}
_TELUGU_DISCOURSE_CONNECTORS = (
    "అయితే",
    "కానీ",
    "అందుకే",
    "అంటే",
    "తర్వాత",
    "మొదట",
    "ఇప్పుడు",
    "సరే",
)
_TERMINAL_PUNCTUATION = ".!?।॥…"
_PUNCTUATION_CHARACTERS = _TERMINAL_PUNCTUATION + ",;:"
_WORD_EDGE_PUNCTUATION = _PUNCTUATION_CHARACTERS + "()[]{}\"'“”‘’"


def preserve_script(text: str) -> str:
    """Remove replacement/control characters and normalize spacing."""
    characters: list[str] = []
    for character in text.replace("\ufffd", ""):
        if unicodedata.category(character) == "Cc":
            if character.isspace():
                characters.append(" ")
            continue
        characters.append(character)
    return " ".join("".join(characters).split())


def insert_basic_commas(text: str) -> str:
    """Add commas before Telugu ``అని`` clauses and after discourse connectors."""
    clean_text = preserve_script(text)
    if not clean_text:
        return ""

    def comma_before_ani(match: re.Match[str]) -> str:
        prefix = clean_text[: match.start()].rstrip()
        if prefix and prefix[-1] not in _PUNCTUATION_CHARACTERS:
            return ", " + match.group(1)
        return match.group(0)

    clean_text = re.sub(
        r"\s+(అని)(?=\s|$|[,;:.!?।॥…])",
        comma_before_ani,
        clean_text,
    )
    connectors = "|".join(
        re.escape(connector)
        for connector in sorted(_TELUGU_DISCOURSE_CONNECTORS, key=len, reverse=True)
    )
    connector_pattern = re.compile(
        r"(?<!\S)(" + connectors + r")(?=\s|[,;:.!?।॥…]|$)"
    )

    def comma_after_connector(match: re.Match[str]) -> str:
        remainder = clean_text[match.end() :].lstrip()
        if not remainder or remainder[0] in _PUNCTUATION_CHARACTERS:
            return match.group(1)
        return match.group(1) + ","

    return connector_pattern.sub(comma_after_connector, clean_text)


def is_question_clause(text: str) -> bool:
    """Detect common Telugu interrogatives/endings and English question starters."""
    clean_text = preserve_script(text)
    if not clean_text:
        return False
    if clean_text.endswith("?"):
        return True

    question_text = clean_text
    ani_matches = list(re.finditer(r"(?<!\S)అని(?=\s|$)", clean_text))
    if ani_matches:
        question_text = clean_text[ani_matches[-1].end() :].strip()
        if not question_text:
            return False

    words = _words(question_text)
    if not words:
        return False

    if words[0].casefold() in _ENGLISH_QUESTION_STARTERS:
        return True
    if any(word in _TELUGU_QUESTION_WORDS for word in words):
        return True
    return (
        words[-1].endswith(_TELUGU_QUESTION_ENDINGS)
        or words[-1].casefold()
        in {"who", "what", "when", "where", "why", "how", "which", "whose", "whom"}
    )


def is_exclamation_clause(text: str) -> bool:
    """Detect exclamation punctuation or common Telugu/English exclamations."""
    clean_text = preserve_script(text)
    if not clean_text:
        return False
    if clean_text.endswith("!"):
        return True
    words = _words(clean_text)
    return any(
        word in TELUGU_EXCLAMATION_WORDS
        or word.casefold() in ENGLISH_EXCLAMATION_WORDS
        for word in words
    )


def punctuate_clause(text: str) -> str:
    """Insert lightweight commas and terminate one clause by its detected intent."""
    clean_text = insert_basic_commas(text)
    if not clean_text:
        return ""

    clean_text = _insert_leading_exclamation_comma(clean_text)
    if is_question_clause(clean_text):
        return _terminate(clean_text, "?")
    if is_exclamation_clause(clean_text):
        return _terminate(clean_text, "!")
    return _terminate(clean_text, ".")


def punctuate_segments(segments: Iterable[Any]) -> str:
    """Join Whisper segments and punctuate clauses after pauses over 0.75 seconds."""
    lines: list[str] = []
    current_clause: list[str] = []
    previous_end: Optional[float] = None

    for segment in segments:
        segment_text = preserve_script(segment.text)
        if not segment_text:
            previous_end = segment.end
            continue

        if (
            current_clause
            and previous_end is not None
            and segment.start - previous_end > 0.75
        ):
            lines.append(punctuate_clause(" ".join(current_clause)))
            current_clause = []

        current_clause.append(segment_text)
        previous_end = segment.end

    if current_clause:
        lines.append(punctuate_clause(" ".join(current_clause)))
    return "\n".join(lines)


def punctuate_telugu_text(text: str) -> str:
    """Punctuate plain transcript text while retaining existing line breaks."""
    clean_text = text.replace("\ufffd", "")
    paragraphs: list[str] = []
    for raw_line in clean_text.split("\n"):
        line = preserve_script(raw_line)
        if not line:
            paragraphs.append("")
            continue
        clauses = re.split(r"(?<=[.!?।॥…])\s+", line)
        paragraphs.append(" ".join(punctuate_clause(clause) for clause in clauses if clause))
    return "\n".join(paragraphs)


def _insert_leading_exclamation_comma(text: str) -> str:
    first_word, separator, remainder = text.partition(" ")
    if not separator:
        return text
    word = first_word.strip(_WORD_EDGE_PUNCTUATION)
    is_exclamation = (
        word in TELUGU_EXCLAMATION_WORDS
        or word.casefold() in ENGLISH_EXCLAMATION_WORDS
    )
    if not is_exclamation or first_word.endswith((",", "，")):
        return text
    if first_word[-1:] in _TERMINAL_PUNCTUATION:
        return text
    return first_word + ", " + remainder


def _terminate(text: str, punctuation: str) -> str:
    clean_text = text.rstrip()
    if clean_text.endswith(punctuation):
        return clean_text
    clean_text = clean_text.rstrip(_PUNCTUATION_CHARACTERS).rstrip()
    return clean_text + punctuation


def _words(text: str) -> list[str]:
    return [
        word.strip(_WORD_EDGE_PUNCTUATION)
        for word in text.split()
        if word.strip(_WORD_EDGE_PUNCTUATION)
    ]
