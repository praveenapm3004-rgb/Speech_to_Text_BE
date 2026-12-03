import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import wave

import numpy as np
from fastapi import HTTPException

from audio_storage import remove_audio_file, store_audio_file
from config import settings
from crud import get_dashboard_stats
from schemas import DashboardStats, TranscriptionCreate, TranscriptionUpdate
from translation_service import (
    MAX_INPUT_TOKENS,
    NllbTranslationService,
    TranslationError,
    UnsupportedLanguageError,
)
from routers.translation import TranslationRequest, translate_transcription
from whisper_service import decode_audio_bytes_to_pcm16k, is_supported_whisper_language
from websocket_manager import handle_transcription_websocket
from websocket_manager import (
    _process_remaining_audio,
    _remove_duplicate_prefix,
    _resolve_session_language,
    _transcribe_pcm,
)


class TranscriptionServiceTests(unittest.TestCase):
    def test_backend_env_file_path_is_independent_of_working_directory(self):
        env_file = Path(settings.__config__.env_file)
        self.assertTrue(env_file.is_absolute())
        self.assertEqual(env_file.parent, Path(__file__).resolve().parents[1])

    def test_language_codes_include_multilingual_whisper_options(self):
        for language in ("ta", "kn", "te", "ml", "ur", "ja", "zh", "es"):
            with self.subTest(language=language):
                self.assertTrue(is_supported_whisper_language(language))
        self.assertFalse(is_supported_whisper_language("not-a-language"))

    def test_english_only_checkpoint_is_limited_to_its_supported_language(self):
        with patch.object(settings, "whisper_model", "small.en"):
            self.assertTrue(is_supported_whisper_language("en"))
            self.assertFalse(is_supported_whisper_language("ta"))

    def test_manual_source_language_is_preserved(self):
        self.assertEqual(_resolve_session_language("ta", {"en"}), "ta")

    def test_auto_language_reports_any_observed_language_switch_as_mixed(self):
        self.assertEqual(
            _resolve_session_language("auto", {"en", "ur"}),
            "mixed",
        )

    def test_auto_language_uses_whisper_detection_for_one_language(self):
        self.assertEqual(_resolve_session_language("auto", {"ta"}), "ta")

    def test_duplicate_chunk_prefix_is_removed(self):
        self.assertEqual(
            _remove_duplicate_prefix("We are testing audio", "testing audio now"),
            "now",
        )

    def test_pyav_decodes_pcm_wav_to_16khz_float(self):
        source = io.BytesIO()
        with wave.open(source, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(np.zeros(16000, dtype=np.int16).tobytes())
        decoded = decode_audio_bytes_to_pcm16k(source.getvalue())
        self.assertEqual(decoded.dtype, np.float32)
        self.assertEqual(len(decoded), 16000)

    def test_auto_transcription_leaves_language_undetermined_and_manual_is_explicit(self):
        class FakeModel:
            def __init__(self):
                self.language_args = []

            def transcribe(self, audio, **kwargs):
                self.language_args.append(kwargs["language"])
                return iter([SimpleNamespace(text="mixed transcript")]), SimpleNamespace(language="ur")

        model = FakeModel()

        async def run_test():
            await _transcribe_pcm(np.ones(16000, dtype=np.float32), model, "auto", "")
            await _transcribe_pcm(np.ones(16000, dtype=np.float32), model, "ta", "")

        asyncio.run(run_test())
        self.assertEqual(model.language_args, [None, "ta"])

    def test_final_transcription_processes_only_unprocessed_audio(self):
        pcm = np.ones(16000 * 3, dtype=np.float32)
        expected = {"text": "remaining transcript", "language": "ta"}

        async def run_test():
            with (
                patch("websocket_manager.decode_audio_bytes_to_pcm16k", return_value=pcm),
                patch(
                    "websocket_manager._transcribe_pcm",
                    new=AsyncMock(return_value=expected),
                ) as transcribe,
            ):
                result, duration = await _process_remaining_audio(
                    b"complete encoded recording",
                    object(),
                    "auto",
                    16000 * 2,
                    "already transcribed",
                )
                self.assertEqual(result, expected)
                self.assertEqual(duration, 3.0)
                self.assertEqual(
                    len(transcribe.await_args.args[0]),
                    16000 + int(16000 * 0.6),
                )
                self.assertEqual(
                    transcribe.await_args.kwargs["prev_text"],
                    "already transcribed",
                )
                self.assertEqual(transcribe.await_args.kwargs["beam_size"], 5)

        asyncio.run(run_test())

    def test_websocket_preserves_audio_received_around_pause_and_finalizes(self):
        class FakeWebSocket:
            def __init__(self):
                self.messages = [
                    {"text": '{"type":"config","language":"ta"}'},
                    {"text": '{"type":"pause"}'},
                    {"bytes": b"audio while pause flushes"},
                    {"text": '{"type":"resume"}'},
                    {"bytes": b"audio after resume"},
                    {"text": '{"type":"stop"}'},
                ]
                self.responses = []

            async def accept(self):
                return None

            async def receive(self):
                return self.messages.pop(0)

            async def send_json(self, message):
                self.responses.append(message)

            async def close(self):
                return None

        websocket = FakeWebSocket()
        model = object()

        async def run_test():
            with (
                patch("websocket_manager.get_whisper_async", new=AsyncMock(return_value=model)),
                patch(
                    "websocket_manager._process_incremental",
                    new=AsyncMock(
                        side_effect=[
                            ({"type": "segment", "text": "first", "language": "ta"}, 16000),
                            ({"type": "segment", "text": "second", "language": "ta"}, 32000),
                        ]
                    ),
                ) as process_incremental,
                patch(
                    "websocket_manager._process_remaining_audio",
                    new=AsyncMock(
                        return_value=(
                            {
                                "type": "segment",
                                "text": "third",
                                "language": "ta",
                            },
                            2.5,
                        )
                    ),
                ) as process_remaining_audio,
            ):
                await handle_transcription_websocket(websocket)
                self.assertEqual(process_incremental.await_count, 2)
                process_remaining_audio.assert_awaited_once_with(
                    b"audio while pause flushesaudio after resume",
                    model,
                    "ta",
                    32000,
                    "first second",
                )

        asyncio.run(run_test())
        self.assertTrue(
            any(
                message.get("type") == "status"
                and message.get("status") == "finalizing"
                for message in websocket.responses
            )
        )
        final_message = next(message for message in websocket.responses if message["type"] == "final")
        self.assertEqual(final_message["full_text"], "first second third")
        self.assertEqual(final_message["language"], "ta")
        self.assertEqual(final_message["detected_languages"], ["ta"])

    def test_websocket_finalizes_decodable_full_audio_before_returning_transcript(self):
        source = io.BytesIO()
        with wave.open(source, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(np.zeros(16000, dtype=np.int16).tobytes())

        class FakeModel:
            def __init__(self):
                self.audio_length = 0
                self.options = None

            def transcribe(self, audio, **kwargs):
                self.audio_length = len(audio)
                self.options = kwargs
                return iter([SimpleNamespace(text="final full-audio transcript")]), SimpleNamespace(
                    language="en"
                )

        class FakeWebSocket:
            def __init__(self):
                self.messages = [
                    {"text": '{"type":"config","language":"auto"}'},
                    {"bytes": source.getvalue()},
                    {"text": '{"type":"stop"}'},
                ]
                self.responses = []

            async def accept(self):
                return None

            async def receive(self):
                return self.messages.pop(0)

            async def send_json(self, message):
                self.responses.append(message)

            async def close(self):
                return None

        model = FakeModel()
        websocket = FakeWebSocket()

        async def run_test():
            with (
                patch("websocket_manager.get_whisper_async", new=AsyncMock(return_value=model)),
                patch(
                    "websocket_manager._process_incremental",
                    new=AsyncMock(return_value=(None, 0)),
                ),
            ):
                await handle_transcription_websocket(websocket)

        asyncio.run(run_test())
        final_message = next(message for message in websocket.responses if message["type"] == "final")
        self.assertEqual(final_message["full_text"], "final full-audio transcript")
        self.assertEqual(final_message["duration_sec"], 1.0)
        self.assertEqual(model.audio_length, 16000)
        self.assertIsNone(model.options["language"])
        self.assertEqual(model.options["beam_size"], 5)

    def test_translate_endpoint_returns_actual_text_fields_and_source_hint(self):
        request = TranslationRequest(
            text="Tamil English mixed sentence",
            source_language="AUTO",
            detected_language="ta",
            target_language="jpn_Jpan",
        )
        with patch(
            "routers.translation.translate_text",
            return_value=("こんにちは", "tam_Taml, eng_Latn"),
        ) as translate:
            result = asyncio.run(translate_transcription(request))
        translate.assert_called_once_with(
            "Tamil English mixed sentence",
            "auto",
            "jpn_Jpan",
            "ta",
        )
        self.assertTrue(result.success)
        self.assertEqual(result.original_text, "Tamil English mixed sentence")
        self.assertEqual(result.translated_text, "こんにちは")
        self.assertEqual(result.source_language, "auto")
        self.assertEqual(result.detected_source_languages, "tam_Taml, eng_Latn")

    def test_translation_catalog_is_static_and_loads_no_model(self):
        service = NllbTranslationService()
        catalog = service.supported_languages()
        self.assertTrue(
            {"eng_Latn", "tam_Taml", "hin_Deva"}.issubset(
                {item["code"] for item in catalog}
            )
        )
        names = {item["code"]: item["name"] for item in catalog}
        self.assertEqual(names["eng_Latn"], "English")
        self.assertEqual(names["tam_Taml"], "Tamil")
        self.assertEqual(names["hin_Deva"], "Hindi")
        # Serving the catalog must not download or initialize the tokenizer/model.
        self.assertIsNone(service._tokenizer)
        self.assertIsNone(service._model)

    def test_mixed_script_runs_resolve_languages_independently(self):
        service = NllbTranslationService()
        codes = {"eng_Latn", "tam_Taml", "hin_Deva", "urd_Arab"}
        runs = service._language_runs(
            "Hello, வணக்கம் नमस्ते السلام",
            None,
            codes,
            force_source=False,
        )
        self.assertEqual(
            [language for _, language in runs],
            ["eng_Latn", "tam_Taml", "hin_Deva", "urd_Arab"],
        )

    def test_manual_source_language_is_used_for_latin_transliteration(self):
        service = NllbTranslationService()
        codes = {"eng_Latn", "hin_Deva"}
        hint = service._resolve_language_code("hi", codes)
        runs = service._language_runs(
            "mera naam",
            hint,
            codes,
            force_source=True,
        )
        self.assertEqual(runs, [("mera naam", "hin_Deva")])

    def test_unsupported_target_language_is_rejected(self):
        service = NllbTranslationService()
        service._tokenizer = SimpleNamespace(lang_code_to_id={"eng_Latn": 0})
        with self.assertRaisesRegex(UnsupportedLanguageError, "Target language"):
            service.translate("Hello", "auto", "not_a_language")

    def test_long_text_splits_below_model_input_limit(self):
        class FakeTokenizer:
            @staticmethod
            def encode(text, add_special_tokens=False):
                return text.split()

            @staticmethod
            def decode(tokens, **kwargs):
                return " ".join(tokens)

        source_text = " ".join(f"word{index}" for index in range(1200))
        chunks = NllbTranslationService._split_long_run(
            source_text,
            FakeTokenizer(),
            max_tokens=MAX_INPUT_TOKENS,
        )
        self.assertGreater(len(chunks), 2)
        self.assertTrue(
            all(
                len(FakeTokenizer.encode(chunk)) <= MAX_INPUT_TOKENS
                for chunk in chunks
            )
        )

    def test_empty_translation_input_is_rejected(self):
        with self.assertRaises(ValueError):
            TranslationRequest(text="   ", target_language="eng_Latn")

    def test_translation_model_errors_are_reported_as_service_unavailable(self):
        request = TranslationRequest(
            text="Hello",
            source_language="auto",
            target_language="eng_Latn",
        )
        with (
            patch(
                "routers.translation.translate_text",
                side_effect=TranslationError("Could not load NLLB model."),
            ),
            self.assertRaises(HTTPException) as raised,
        ):
            asyncio.run(translate_transcription(request))
        self.assertEqual(raised.exception.status_code, 503)

    def test_transcription_schemas_accept_translation_fields(self):
        create = TranscriptionCreate(
            original_text="வணக்கம்",
            language="ta",
            target_language="kn",
            translated_text="ನಮಸ್ಕಾರ",
            translations=[
                {"target_language": "kn", "translated_text": "ನಮಸ್ಕಾರ"},
                {"target_language": "en", "translated_text": "Hello"},
            ],
        )
        update = TranscriptionUpdate(
            target_language="ja",
            translated_text="こんにちは",
            translations=[
                {"target_language": "ja", "translated_text": "こんにちは"},
                {"target_language": "en", "translated_text": "Hello"},
            ],
        )
        self.assertEqual(create.target_language, "kn")
        self.assertEqual(
            [item.target_language for item in create.translations],
            ["kn", "en"],
        )
        self.assertEqual(update.translated_text, "こんにちは")
        self.assertEqual(len(update.translations), 2)

    def test_dashboard_recording_and_transcription_counts_use_database_total(self):
        class FakeResult:
            def __init__(self, row=None, rows=None):
                self.row = row
                self.rows = rows or []

            def one(self):
                return self.row

            def all(self):
                return self.rows

        db = SimpleNamespace(
            execute=AsyncMock(
                side_effect=[
                    FakeResult(
                        row=SimpleNamespace(total=3, total_words=24, total_duration=45.0)
                    ),
                    FakeResult(rows=[]),
                    FakeResult(rows=[]),
                ]
            )
        )
        stats = asyncio.run(get_dashboard_stats(db))

        self.assertEqual(stats["total_recordings"], 3)
        self.assertEqual(stats["total_transcriptions"], 3)
        self.assertEqual(DashboardStats(**stats).total_recordings, 3)

    def test_audio_storage_uses_random_safe_names_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(settings, "audio_storage_dir", directory):
                key = store_audio_file(b"audio", "../../user-input.wav")
                stored_path = Path(directory) / key
                self.assertTrue(stored_path.is_file())
                self.assertNotIn("user-input", key)
                remove_audio_file(key)
                self.assertFalse(stored_path.exists())
                with self.assertRaises(ValueError):
                    remove_audio_file("../outside.wav")


if __name__ == "__main__":
    unittest.main()
