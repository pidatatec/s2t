import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from src.transcribe import transcribe_audio
from src.telugu_punctuation import (
    ENGLISH_EXCLAMATION_WORDS,
    TELUGU_EXCLAMATION_WORDS,
    insert_basic_commas,
    is_exclamation_clause,
    is_question_clause,
    preserve_script,
    punctuate_clause,
    punctuate_segments,
    punctuate_telugu_text,
)


class TeluguPunctuationTests(unittest.TestCase):
    def test_preserve_script_removes_controls_without_losing_mixed_text(self) -> None:
        text = "  తెలుగు\ufffd \x00Medical\tcode 500 mg\n2.5  "
        self.assertEqual(
            preserve_script(text),
            "తెలుగు Medical code 500 mg 2.5",
        )

    def test_insert_basic_commas_around_ani_and_connectors(self) -> None:
        text = "అయితే మందు తీసుకోండి కానీ నీరు తాగండి"
        self.assertEqual(
            insert_basic_commas(text),
            "అయితే, మందు తీసుకోండి కానీ, నీరు తాగండి",
        )
        self.assertEqual(
            insert_basic_commas("ఎలా వచ్చాడా అని అడిగారు"),
            "ఎలా వచ్చాడా, అని అడిగారు",
        )
        self.assertEqual(
            insert_basic_commas("అయితే, తర్వాత విశ్రాంతి"),
            "అయితే, తర్వాత, విశ్రాంతి",
        )

    def test_detects_telugu_and_english_questions(self) -> None:
        for text in (
            "ఇది ఏంటి",
            "అది ఏమిటి",
            "ఎలా ఉన్నారు",
            "ఎప్పుడు వస్తారు",
            "ఎక్కడ ఉన్నారు",
            "ఎందుకు వచ్చారు",
            "ఎవరు వచ్చారు",
            "కదా",
            "వస్తారా",
            "ఉందా",
            "Could you help",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_question_clause(text))
        self.assertFalse(is_question_clause("మందు తీసుకోండి"))

    def test_question_and_exclamation_terminal_priority(self) -> None:
        self.assertEqual(punctuate_clause("మీరు ఎలా ఉన్నారు"), "మీరు ఎలా ఉన్నారు?")
        self.assertEqual(punctuate_clause("అయ్యో ఎలా ఉన్నారు"), "అయ్యో, ఎలా ఉన్నారు?")
        self.assertEqual(punctuate_clause("అయ్యో నొప్పిగా ఉంది"), "అయ్యో, నొప్పిగా ఉంది!")
        self.assertEqual(punctuate_clause("Wow that is amazing"), "Wow, that is amazing!")
        self.assertEqual(punctuate_clause("మందు తీసుకోండి"), "మందు తీసుకోండి.")
        self.assertEqual(punctuate_clause("ఎలా వచ్చాడా అని అడిగారు"), "ఎలా వచ్చాడా, అని అడిగారు.")

    def test_exclamation_word_sets_and_detection(self) -> None:
        self.assertEqual(
            TELUGU_EXCLAMATION_WORDS,
            {
                "అయ్యో", "అబ్బా", "అబ్బో", "బాబోయ్", "భలే", "ఆహా",
                "వావ్", "ఛీ", "అరే", "హమ్మయ్య", "అద్భుతం", "సూపర్",
            },
        )
        self.assertEqual(
            ENGLISH_EXCLAMATION_WORDS,
            {"wow", "ouch", "oh", "hey", "great", "awesome", "amazing"},
        )
        self.assertTrue(is_exclamation_clause("అబ్బో ఎంత బాగుంది"))
        self.assertTrue(is_exclamation_clause("That was awesome"))
        self.assertFalse(is_exclamation_clause("ఇది సాధారణ వాక్యం"))

    def test_punctuate_segments_splits_only_after_long_pauses(self) -> None:
        segments = [
            SimpleNamespace(start=0.0, end=1.0, text="మందు"),
            SimpleNamespace(start=1.5, end=2.0, text="తీసుకోండి"),
            SimpleNamespace(start=2.76, end=3.0, text="ఎలా ఉన్నారు"),
        ]
        self.assertEqual(
            punctuate_segments(segments),
            "మందు తీసుకోండి.\nఎలా ఉన్నారు?",
        )

    def test_punctuate_telugu_text_preserves_paragraphs_and_mixed_words(self) -> None:
        self.assertEqual(
            punctuate_telugu_text("మొదట 500 mg తీసుకోండి\n\nఅయితే ఎలా ఉన్నారు"),
            "మొదట, 500 mg తీసుకోండి.\n\nఅయితే, ఎలా ఉన్నారు?",
        )

    def test_transcribe_audio_uses_rule_based_segment_punctuation(self) -> None:
        class FakeModel:
            def transcribe(self, audio_path: str, **kwargs: object):
                segments = [
                    SimpleNamespace(start=0.0, end=1.0, text="మీరు"),
                    SimpleNamespace(start=1.8, end=2.2, text="ఎలా ఉన్నారు"),
                ]
                return iter(segments), SimpleNamespace(language="te")

        with TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "recording.wav"
            audio_path.touch()
            result = transcribe_audio(audio_path, FakeModel(), language="te")

        self.assertEqual(result.text, "మీరు.\nఎలా ఉన్నారు?")
        self.assertEqual(result.language, "te")


if __name__ == "__main__":
    unittest.main()
