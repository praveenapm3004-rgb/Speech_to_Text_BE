"""Local, cached NLLB-200 translation service."""
import logging
import os
import re
import threading
from typing import Optional

from config import settings
from language_catalog import NLLB_LANGUAGE_CODES

logger = logging.getLogger("speech_to_text.translation")

MODEL_ID = "facebook/nllb-200-distilled-600M"
MAX_INPUT_TOKENS = 220
MAX_OUTPUT_TOKENS = 512
MAX_BEAMS = 2
_WORD_OR_SPACE = re.compile(r"\s+|\S+")


class TranslationError(RuntimeError):
    """Raised when local translation cannot complete."""


class UnsupportedLanguageError(TranslationError):
    """Raised when a source or target language is unsupported by the model."""


def _script_for_char(char: str) -> Optional[str]:
    codepoint = ord(char)
    if 0x0041 <= codepoint <= 0x024F or 0x1E00 <= codepoint <= 0x1EFF:
        return "Latn"
    if 0x0600 <= codepoint <= 0x06FF or 0x0750 <= codepoint <= 0x077F:
        return "Arab"
    if 0x0900 <= codepoint <= 0x097F:
        return "Deva"
    if 0x0980 <= codepoint <= 0x09FF:
        return "Beng"
    if 0x0A00 <= codepoint <= 0x0A7F:
        return "Guru"
    if 0x0A80 <= codepoint <= 0x0AFF:
        return "Gujr"
    if 0x0B00 <= codepoint <= 0x0B7F:
        return "Orya"
    if 0x0B80 <= codepoint <= 0x0BFF:
        return "Taml"
    if 0x0C00 <= codepoint <= 0x0C7F:
        return "Telu"
    if 0x0C80 <= codepoint <= 0x0CFF:
        return "Knda"
    if 0x0D00 <= codepoint <= 0x0D7F:
        return "Mlym"
    if 0x0E00 <= codepoint <= 0x0E7F:
        return "Thai"
    if 0x0E80 <= codepoint <= 0x0EFF:
        return "Laoo"
    if 0x1000 <= codepoint <= 0x109F:
        return "Mymr"
    if 0x10A0 <= codepoint <= 0x10FF:
        return "Geor"
    if 0x1200 <= codepoint <= 0x137F:
        return "Ethi"
    if 0x1780 <= codepoint <= 0x17FF:
        return "Khmr"
    if 0x3040 <= codepoint <= 0x30FF:
        return "Jpan"
    if 0x3100 <= codepoint <= 0x312F:
        return "Bopo"
    if 0x3130 <= codepoint <= 0x318F or 0xAC00 <= codepoint <= 0xD7AF:
        return "Hang"
    if 0x3400 <= codepoint <= 0x9FFF:
        return "Hans"
    if 0x0590 <= codepoint <= 0x05FF:
        return "Hebr"
    if 0x0400 <= codepoint <= 0x052F:
        return "Cyrl"
    if 0x0370 <= codepoint <= 0x03FF:
        return "Grek"
    if 0x0530 <= codepoint <= 0x058F:
        return "Armn"
    if 0x0D80 <= codepoint <= 0x0DFF:
        return "Sinh"
    return None


def _default_code_for_script(script: str, language_codes: set[str]) -> Optional[str]:
    defaults = {
        "Latn": "eng_Latn",
        "Arab": "arb_Arab",
        "Deva": "hin_Deva",
        "Beng": "ben_Beng",
        "Guru": "pan_Guru",
        "Gujr": "guj_Gujr",
        "Orya": "ory_Orya",
        "Taml": "tam_Taml",
        "Telu": "tel_Telu",
        "Knda": "kan_Knda",
        "Mlym": "mal_Mlym",
        "Thai": "tha_Thai",
        "Laoo": "lao_Laoo",
        "Mymr": "mya_Mymr",
        "Geor": "kat_Geor",
        "Ethi": "amh_Ethi",
        "Khmr": "khm_Khmr",
        "Jpan": "jpn_Jpan",
        "Bopo": "zho_Hant",
        "Hang": "kor_Hang",
        "Hans": "zho_Hans",
        "Hebr": "heb_Hebr",
        "Cyrl": "rus_Cyrl",
        "Grek": "ell_Grek",
        "Armn": "hye_Armn",
        "Sinh": "sin_Sinh",
    }
    preferred = defaults.get(script)
    if preferred in language_codes:
        return preferred
    return next(
        (code for code in sorted(language_codes) if code.endswith(f"_{script}")),
        None,
    )


class NllbTranslationService:
    """Loads tokenizer and model lazily and serializes access to model inference."""

    def __init__(self):
        self._tokenizer = None
        self._language_code_ids = None
        self._model = None
        self._device = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def _load_tokenizer(self):
        if self._tokenizer is not None:
            return self._tokenizer
        with self._load_lock:
            if self._tokenizer is None:
                logger.info(
                    "Loading NLLB tokenizer %s (cache_dir=%s).",
                    MODEL_ID,
                    settings.nllb_cache_dir,
                )
                try:
                    from transformers import AutoTokenizer

                    os.makedirs(settings.nllb_cache_dir, exist_ok=True)
                    self._tokenizer = AutoTokenizer.from_pretrained(
                        MODEL_ID,
                        cache_dir=settings.nllb_cache_dir,
                        src_lang="eng_Latn",
                        use_fast=True,
                    )
                    self._language_code_ids = self._extract_language_code_ids(
                        self._tokenizer
                    )
                    logger.info(
                        "NLLB tokenizer ready (%d language codes).",
                        len(self._language_code_ids),
                    )
                except Exception as exc:
                    logger.exception(
                        "Could not load the NLLB tokenizer %s (cache_dir=%s). "
                        "Check Hugging Face access, network connectivity, and "
                        "free disk space.",
                        MODEL_ID,
                        settings.nllb_cache_dir,
                    )
                    raise TranslationError(
                        "Could not load the NLLB tokenizer. Check model-cache disk space "
                        "and access to Hugging Face."
                    ) from exc
        return self._tokenizer

    @staticmethod
    def _extract_language_code_ids(tokenizer) -> dict[str, int]:
        language_code_ids = getattr(tokenizer, "lang_code_to_id", None)
        if language_code_ids is not None:
            return language_code_ids
        return {
            code: tokenizer.convert_tokens_to_ids(code)
            for code in tokenizer.additional_special_tokens
            if re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", code)
        }

    def _language_ids(self) -> dict[str, int]:
        if self._language_code_ids is None:
            self._language_code_ids = self._extract_language_code_ids(
                self._load_tokenizer()
            )
        return self._language_code_ids

    def supported_languages(self) -> list[dict]:
        """Return the static NLLB-200 catalog without loading the tokenizer.

        The catalog is intentionally static so the ``/api/languages`` endpoint
        never triggers a Hugging Face download or model initialization.
        """
        return [
            {"code": code, "name": _language_name(code)}
            for code in sorted(NLLB_LANGUAGE_CODES)
        ]

    def _resolve_language_code(self, language: str, language_codes: set[str]) -> Optional[str]:
        normalized = (language or "auto").strip()
        if normalized.lower() in {"", "auto", "mixed", "unknown"}:
            return None
        if normalized in language_codes:
            return normalized
        try:
            import langcodes

            parsed = langcodes.Language.get(normalized)
            alpha3 = parsed.to_alpha3()
            script = parsed.maximize().script
        except (LookupError, ValueError, TypeError) as exc:
            raise UnsupportedLanguageError(
                f"Source language '{normalized}' is not supported by NLLB-200."
            ) from exc

        if script:
            candidate = f"{alpha3}_{script}"
            if candidate in language_codes:
                return candidate
        candidates = sorted(
            code for code in language_codes if code.startswith(f"{alpha3}_")
        )
        if candidates:
            return candidates[0]
        raise UnsupportedLanguageError(
            f"Source language '{normalized}' is not supported by NLLB-200."
        )

    @staticmethod
    def _source_for_run(
        run: str,
        source_hint: Optional[str],
        language_codes: set[str],
        force_source: bool,
    ) -> str:
        if force_source and source_hint:
            return source_hint
        script_counts: dict[str, int] = {}
        for char in run:
            script = _script_for_char(char)
            if script:
                script_counts[script] = script_counts.get(script, 0) + 1
        if not script_counts:
            if source_hint:
                return source_hint
            if any(char.isalpha() for char in run):
                raise UnsupportedLanguageError(
                    "Could not detect the script for this text. Select its source language manually."
                )
            raise TranslationError("Enter text containing translatable words.")

        script = max(script_counts, key=script_counts.get)
        if source_hint and source_hint.endswith(f"_{script}"):
            return source_hint
        if script == "Hans" and source_hint == "jpn_Jpan":
            return source_hint
        code = _default_code_for_script(script, language_codes)
        if code:
            return code
        if source_hint:
            return source_hint
        raise UnsupportedLanguageError(
            f"NLLB-200 does not provide a language mapping for script '{script}'."
        )

    def _language_runs(
        self,
        text: str,
        source_hint: Optional[str],
        language_codes: set[str],
        force_source: bool,
    ) -> list[tuple[str, str]]:
        runs: list[tuple[str, str]] = []
        pending_whitespace = ""
        for token in _WORD_OR_SPACE.findall(text):
            if token.isspace():
                pending_whitespace += token
                continue
            if not any(char.isalpha() for char in token):
                if runs:
                    previous_text, previous_source = runs[-1]
                    runs[-1] = (
                        previous_text + pending_whitespace + token,
                        previous_source,
                    )
                else:
                    pending_whitespace += token
                continue
            source = self._source_for_run(
                token,
                source_hint,
                language_codes,
                force_source,
            )
            if runs and runs[-1][1] == source:
                previous_text, _ = runs[-1]
                runs[-1] = (previous_text + pending_whitespace + token, source)
            else:
                runs.append((pending_whitespace + token, source))
            pending_whitespace = ""
        if pending_whitespace and runs:
            text_run, source = runs[-1]
            runs[-1] = (text_run + pending_whitespace, source)
        return runs

    @staticmethod
    def _split_long_run(text: str, tokenizer, max_tokens: int = MAX_INPUT_TOKENS) -> list[str]:
        pieces: list[str] = []
        current = ""
        for token in _WORD_OR_SPACE.findall(text):
            candidate = current + token
            if len(tokenizer.encode(candidate, add_special_tokens=False)) <= max_tokens:
                current = candidate
                continue
            if current.strip():
                pieces.append(current)
                current = ""
            if len(tokenizer.encode(token, add_special_tokens=False)) <= max_tokens:
                current = token
                continue
            token_ids = tokenizer.encode(token, add_special_tokens=False)
            for start in range(0, len(token_ids), max_tokens):
                decoded = tokenizer.decode(
                    token_ids[start:start + max_tokens],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                if decoded:
                    pieces.append(decoded)
        if current.strip():
            pieces.append(current)
        return pieces

    def _load_model(self):
        if self._model is not None:
            return self._model
        # Guarded by _load_lock so simultaneous first requests cannot each
        # start a duplicate (memory-heavy) model download/initialization.
        with self._load_lock:
            if self._model is None:
                self._initialize_model()
        return self._model

    def _initialize_model(self):
        logger.info(
            "Loading NLLB model %s (device=%s, cache_dir=%s).",
            MODEL_ID,
            settings.nllb_device,
            settings.nllb_cache_dir,
        )
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM

            if settings.nllb_device == "cuda":
                if not torch.cuda.is_available():
                    raise TranslationError(
                        "NLLB_DEVICE is set to cuda, but CUDA is unavailable. "
                        "Set NLLB_DEVICE=cpu or install a CUDA-enabled PyTorch build."
                    )
                self._device = "cuda"
            elif settings.nllb_device == "auto":
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self._device = "cpu"

            if self._device == "cpu":
                torch.set_num_threads(settings.nllb_cpu_threads)
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            model = AutoModelForSeq2SeqLM.from_pretrained(
                MODEL_ID,
                cache_dir=settings.nllb_cache_dir,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            ).to(self._device)
            model.eval()
            self._model = model
            logger.info("NLLB model ready on %s.", self._device)
        except TranslationError:
            raise
        except Exception as exc:
            logger.exception(
                "Could not load NLLB model %s (device=%s, cache_dir=%s).",
                MODEL_ID,
                settings.nllb_device,
                settings.nllb_cache_dir,
            )
            if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
                detail = "The system ran out of memory while loading NLLB-200."
            else:
                detail = "Could not load NLLB-200. Check dependencies, model cache, and available memory."
            raise TranslationError(detail) from exc

    def _translate_chunk(self, text: str, source: str, target: str) -> str:
        import torch

        tokenizer = self._load_tokenizer()
        tokenizer.src_lang = source
        inputs = tokenizer(text, return_tensors="pt", truncation=False)
        if inputs["input_ids"].shape[-1] > 512:
            raise TranslationError("An internal text chunk exceeded the NLLB input limit.")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        target_id = self._language_ids()[target]
        try:
            with torch.inference_mode():
                output_ids = self._model.generate(
                    **inputs,
                    forced_bos_token_id=target_id,
                    max_new_tokens=MAX_OUTPUT_TOKENS,
                    num_beams=MAX_BEAMS,
                    do_sample=False,
                )
        except RuntimeError as exc:
            logger.exception(
                "NLLB inference failed (source=%s, target=%s).", source, target
            )
            if "out of memory" in str(exc).lower():
                raise TranslationError(
                    "The system ran out of memory during NLLB translation."
                ) from exc
            raise TranslationError("NLLB inference failed.") from exc
        if (
            output_ids.shape[-1] >= MAX_OUTPUT_TOKENS + 1
            and output_ids[0, -1].item() != tokenizer.eos_token_id
        ):
            raise TranslationError(
                "NLLB output reached its token limit. Shorten this text and retry "
                "to avoid returning an incomplete translation."
            )
        translated = tokenizer.batch_decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0].strip()
        if not translated:
            raise TranslationError("NLLB-200 returned an empty translation.")
        return translated

    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
        detected_language: str = "auto",
    ) -> tuple[str, str]:
        logger.info(
            "Translation requested (source=%s, target=%s, chars=%d).",
            source_language or "auto",
            target_language,
            len(text),
        )
        tokenizer = self._load_tokenizer()
        language_codes = set(self._language_ids())
        if target_language not in language_codes:
            raise UnsupportedLanguageError(
                f"Target language '{target_language}' is not supported by NLLB-200."
            )
        manual_source = (source_language or "auto").strip().lower() not in {
            "",
            "auto",
            "mixed",
            "unknown",
        }
        source_hint = self._resolve_language_code(
            source_language if manual_source else detected_language,
            language_codes,
        )
        runs = self._language_runs(
            text,
            source_hint,
            language_codes,
            force_source=manual_source,
        )
        if not runs:
            raise TranslationError("Enter text containing translatable characters.")

        with self._inference_lock:
            self._load_model()
            translated_runs = []
            used_sources = []
            for run, source in runs:
                for chunk in self._split_long_run(run, tokenizer):
                    translated_runs.append(
                        self._translate_chunk(chunk, source, target_language)
                    )
                    if source not in used_sources:
                        used_sources.append(source)
        return " ".join(translated_runs), ", ".join(used_sources)


def _language_name(nllb_code: str) -> str:
    alpha3 = nllb_code.split("_", 1)[0]
    try:
        import langcodes

        return langcodes.Language.get(alpha3).display_name()
    except (LookupError, ValueError, TypeError):
        return alpha3


_service = NllbTranslationService()


def get_supported_target_languages() -> list[dict]:
    return _service.supported_languages()


def translate_text(
    text: str,
    source: str,
    target: str,
    detected_language: str = "auto",
) -> tuple[str, str]:
    return _service.translate(text, source, target, detected_language)
