import asyncio
import json
import os
import unittest
from uuid import uuid4
from unittest.mock import patch

import crud
from database import (
    AsyncSessionLocal,
    create_database_if_not_exists,
    create_tables,
    engine,
)
from schemas import TranscriptionCreate, TranscriptionUpdate


@unittest.skipUnless(
    os.getenv("RUN_MYSQL_INTEGRATION_TESTS") == "1",
    "Set RUN_MYSQL_INTEGRATION_TESTS=1 to run against the configured MySQL database.",
)
class MySQLTranscriptionIntegrationTests(unittest.TestCase):
    def test_create_read_update_stats_and_delete_only_test_record(self):
        async def run_test():
            try:
                await create_database_if_not_exists()
                await create_tables()
                async with AsyncSessionLocal() as db:
                    record = None
                    try:
                        record = await crud.create_transcription(
                            db,
                            TranscriptionCreate(
                                title=f"Integration test {uuid4()}",
                                original_text="வணக்கம் MySQL",
                                language="ta",
                                target_language="kn",
                                translated_text="ನಮಸ್ಕಾರ MySQL",
                                duration_sec=2.5,
                                translations=[
                                    {
                                        "target_language": "kn",
                                        "translated_text": "ನಮಸ್ಕಾರ MySQL",
                                    },
                                    {
                                        "target_language": "en",
                                        "translated_text": "Hello MySQL",
                                    },
                                ],
                            ),
                        )
                        record_id = record.id
                        saved = await crud.get_transcription(db, record_id)
                        self.assertEqual(saved.language, "ta")
                        self.assertEqual(saved.target_language, "kn")
                        self.assertEqual(saved.translated_text, "ನಮಸ್ಕಾರ MySQL")
                        self.assertEqual(
                            {
                                item.target_language: item.translated_text
                                for item in saved.translations
                            },
                            {"kn": "ನಮಸ್ಕಾರ MySQL", "en": "Hello MySQL"},
                        )
                        self.assertEqual(saved.word_count, 2)

                        updated = await crud.update_transcription(
                            db,
                            record_id,
                            TranscriptionUpdate(
                                title="Updated integration test",
                                translated_text="ಹೊಸ ಅನುವಾದ",
                                translations=[
                                    {
                                        "target_language": "kn",
                                        "translated_text": "ಹೊಸ ಅನುವಾದ",
                                    },
                                    {
                                        "target_language": "en",
                                        "translated_text": "Hello MySQL",
                                    },
                                    {
                                        "target_language": "ta",
                                        "translated_text": "வணக்கம் MySQL",
                                    },
                                ],
                            ),
                        )
                        self.assertEqual(updated.title, "Updated integration test")
                        self.assertEqual(updated.translated_text, "ಹೊಸ ಅನುವಾದ")
                        self.assertEqual(
                            {item.target_language for item in updated.translations},
                            {"kn", "en", "ta"},
                        )

                        stats = await crud.get_dashboard_stats(db)
                        self.assertGreaterEqual(stats["total_transcriptions"], 1)
                        self.assertGreaterEqual(stats["language_breakdown"].get("ta", 0), 1)

                        self.assertTrue(await crud.delete_transcription(db, record_id))
                        self.assertIsNone(await crud.get_transcription(db, record_id))
                    finally:
                        if record is not None:
                            remaining = await crud.get_transcription(db, record.id)
                            if remaining is not None:
                                await crud.delete_transcription(db, record.id)
            finally:
                await engine.dispose()

        asyncio.run(run_test())

    def test_rest_routes_list_edit_stats_and_delete_a_new_record(self):
        from fastapi.testclient import TestClient

        from main import app

        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["database"], "connected")
            languages = client.get("/api/languages")
            self.assertEqual(languages.status_code, 200)
            supported_codes = {item["code"] for item in languages.json()["source_languages"]}
            self.assertTrue({"ta", "kn", "ja", "es"}.issubset(supported_codes))

            title = f"API integration test {uuid4()}"
            created = client.post(
                "/api/transcriptions",
                json={
                    "title": title,
                    "original_text": "தமிழ் speech sample",
                    "language": "ta",
                    "target_language": "ja",
                    "translated_text": "日本語 translation",
                    "translations": [
                        {
                            "target_language": "ja",
                            "translated_text": "日本語 translation",
                        },
                        {
                            "target_language": "en",
                            "translated_text": "English translation",
                        },
                    ],
                    "duration_sec": 3.25,
                },
            )
            self.assertEqual(created.status_code, 201, created.text)
            record_id = created.json()["id"]
            try:
                fetched = client.get(f"/api/transcriptions/{record_id}")
                self.assertEqual(fetched.status_code, 200)
                self.assertEqual(fetched.json()["translated_text"], "日本語 translation")
                self.assertEqual(
                    {
                        item["target_language"]: item["translated_text"]
                        for item in fetched.json()["translations"]
                    },
                    {
                        "ja": "日本語 translation",
                        "en": "English translation",
                    },
                )

                listing = client.get(
                    "/api/transcriptions",
                    params={"search": title, "language": "ta"},
                )
                self.assertEqual(listing.status_code, 200)
                self.assertEqual(listing.json()["total"], 1)

                updated = client.patch(
                    f"/api/transcriptions/{record_id}",
                    json={
                        "title": "Updated API integration test",
                        "target_language": "es",
                        "translations": [
                            {
                                "target_language": "ja",
                                "translated_text": "更新された翻訳",
                            },
                            {
                                "target_language": "en",
                                "translated_text": "English translation",
                            },
                            {
                                "target_language": "es",
                                "translated_text": "Traducción española",
                            },
                        ],
                    },
                )
                self.assertEqual(updated.status_code, 200)
                self.assertEqual(updated.json()["target_language"], "es")
                self.assertEqual(
                    {item["target_language"] for item in updated.json()["translations"]},
                    {"ja", "en", "es"},
                )

                stats = client.get("/api/stats")
                self.assertEqual(stats.status_code, 200)
                self.assertGreaterEqual(stats.json()["language_breakdown"].get("ta", 0), 1)
            finally:
                deleted = client.delete(f"/api/transcriptions/{record_id}")
                self.assertEqual(deleted.status_code, 204)
                self.assertEqual(client.get(f"/api/transcriptions/{record_id}").status_code, 404)

            with patch("routers.audio.settings.save_audio_files", True):
                audio_saved = client.post(
                    "/api/audio/save",
                    data={
                        "title": f"Audio save integration test {uuid4()}",
                        "original_text": "தமிழ் audio sample",
                        "language": "ta",
                        "target_language": "en",
                        "translated_text": "Tamil audio sample",
                        "translations_json": json.dumps(
                            [
                                {
                                    "target_language": "en",
                                    "translated_text": "Tamil audio sample",
                                },
                                {
                                    "target_language": "hi",
                                    "translated_text": "तमिल ऑडियो नमूना",
                                },
                            ],
                            ensure_ascii=False,
                        ),
                        "duration_sec": "1.0",
                    },
                    files={"file": ("sample.webm", b"test audio bytes", "audio/webm")},
                )
            self.assertEqual(audio_saved.status_code, 201, audio_saved.text)
            audio_record_id = audio_saved.json()["id"]
            try:
                self.assertEqual(
                    {
                        item["target_language"]
                        for item in audio_saved.json()["translations"]
                    },
                    {"en", "hi"},
                )
            finally:
                deleted_audio_record = client.delete(
                    f"/api/transcriptions/{audio_record_id}"
                )
                self.assertEqual(deleted_audio_record.status_code, 204)


if __name__ == "__main__":
    unittest.main()
