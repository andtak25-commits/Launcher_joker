import os
import queue
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np
import requests
from deep_translator import GoogleTranslator
from faster_whisper import WhisperModel

from text_utils import split_into_lines

# Patch requests.Session.request to enforce a default timeout of 10 seconds.
# This prevents deep-translator from hanging indefinitely on network hiccups or rate limits.
_original_session_request = requests.Session.request

def patched_session_request(self, method, url, **kwargs):
    if 'timeout' not in kwargs or kwargs['timeout'] is None:
        kwargs['timeout'] = 10.0
    return _original_session_request(self, method, url, **kwargs)

requests.Session.request = patched_session_request


@dataclass
class StreamSegment:
    english: str
    russian: str


class SpeechPipeline:
    def __init__(
        self,
        on_line: Callable[[StreamSegment], None],
        on_status: Callable[[str], None],
        model_size: str = "base",
        max_pending_chunks: int = 1,
    ) -> None:
        self.on_line = on_line
        self.on_status = on_status
        self.model_size = model_size
        self._audio_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max_pending_chunks)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._model: WhisperModel | None = None
        self._translator = GoogleTranslator(source="en", target="ru")

    @property
    def is_busy(self) -> bool:
        return self._audio_queue.full()

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._audio_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def try_enqueue(self, audio: np.ndarray) -> bool:
        if self.is_busy:
            return False
        try:
            self._audio_queue.put_nowait(audio)
            return True
        except queue.Full:
            return False

    def _ensure_model(self) -> WhisperModel:
        if self._model is None:
            self.on_status("Загрузка модели распознавания речи...")
            threads = min(4, os.cpu_count() or 4)
            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
            )
            self.on_status("Модель загружена. Слушаю абзацами...")
        return self._model

    def _translate(self, english: str) -> str:
        return self._translator.translate(english)

    def _transcribe_paragraph(self, audio: np.ndarray) -> str:
        model = self._ensure_model()
        segments, _ = model.transcribe(
            audio,
            language="en",
            vad_filter=True,
            beam_size=3,
            condition_on_previous_text=True,
        )
        return " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()

    def _emit_paragraph_lines(self, paragraph: str) -> bool:
        lines = split_into_lines(paragraph)
        if not lines:
            return False

        self.on_status(f"Перевожу {len(lines)} строк...")
        for index, english in enumerate(lines, start=1):
            try:
                russian = self._translate(english)
            except Exception as exc:
                self.on_status(f"Ошибка перевода строки {index}: {exc}")
                russian = ""

            self.on_line(StreamSegment(english=english, russian=russian))

        return True

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                audio = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if audio is None:
                break

            try:
                self.on_status("Расшифровываю абзац...")
                paragraph = self._transcribe_paragraph(audio)
                if not paragraph:
                    self.on_status("Речь не обнаружена, продолжаю слушать...")
                    continue

                if self._emit_paragraph_lines(paragraph):
                    self.on_status("Абзац готов. Слушаю дальше...")
            except Exception as exc:
                self.on_status(f"Ошибка: {exc}")
