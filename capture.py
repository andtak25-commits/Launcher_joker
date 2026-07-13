import queue
import threading
from typing import Callable

import numpy as np
import pyaudiowpatch as pyaudio

from audio_utils import StreamBuffer, bytes_to_float32, resample, rms


class LoopbackCapture:
    def __init__(
        self,
        on_paragraph: Callable[[np.ndarray], bool],
        silence_threshold: float = 0.008,
        silence_pause_seconds: float = 1.2,
        min_paragraph_seconds: float = 3.0,
        max_paragraph_seconds: float = 18.0,
        max_buffer_seconds: float = 24.0,
    ) -> None:
        self.on_paragraph = on_paragraph
        self.silence_threshold = silence_threshold
        self.silence_pause_seconds = silence_pause_seconds
        self.min_paragraph_seconds = min_paragraph_seconds
        self.max_paragraph_seconds = max_paragraph_seconds
        self.max_buffer_seconds = max_buffer_seconds
        self._audio = pyaudio.PyAudio()
        self._stream = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._queue = queue.Queue()
        self.sample_rate = 16000
        self.channels = 1
        self._device_name = ""

    def _find_loopback_device(self) -> dict:
        wasapi_info = self._audio.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = self._audio.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

        if default_speakers.get("isLoopbackDevice"):
            return default_speakers

        for loopback in self._audio.get_loopback_device_info_generator():
            if default_speakers["name"] in loopback["name"]:
                return loopback

        raise RuntimeError("Не найдено WASAPI loopback-устройство для захвата звука с компьютера.")

    def start(self) -> None:
        device = self._find_loopback_device()
        self.sample_rate = int(device["defaultSampleRate"])
        self.channels = int(device["maxInputChannels"])
        self._device_name = device["name"]

        self._queue = queue.Queue()

        def callback(in_data, frame_count, time_info, status):
            self._queue.put(in_data)
            return (None, pyaudio.paContinue)

        self._stream = self._audio.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            frames_per_buffer=1024,
            input=True,
            input_device_index=device["index"],
            stream_callback=callback,
        )
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._stream is not None:
            self._stream.stop_stream()
            self._stream.close()
            self._stream = None

    def close(self) -> None:
        self.stop()
        self._audio.terminate()

    @property
    def device_name(self) -> str:
        return self._device_name

    def _emit_paragraph(self, buffer: StreamBuffer) -> bool:
        if buffer._size == 0:
            return True

        min_samples = int(self.sample_rate * self.min_paragraph_seconds)
        if buffer._size < min_samples:
            return True

        window = buffer._data[: buffer._size].copy()
        buffer._size = 0
        audio_16k = resample(window, self.sample_rate)
        return self.on_paragraph(audio_16k)

    def _capture_loop(self) -> None:
        assert self._stream is not None

        max_buffer_size = int(self.sample_rate * self.max_buffer_seconds)
        min_paragraph_samples = int(self.sample_rate * self.min_paragraph_seconds)
        max_paragraph_samples = int(self.sample_rate * self.max_paragraph_seconds)
        silence_pause_samples = int(self.sample_rate * self.silence_pause_seconds)

        buffer = StreamBuffer(max_buffer_size)
        speech_detected = False
        silence_samples = 0

        while not self._stop_event.is_set():
            try:
                raw = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            chunk = bytes_to_float32(raw, self.channels)
            buffer.extend(chunk)
            chunk_rms = rms(chunk)

            if chunk_rms >= self.silence_threshold:
                speech_detected = True
                silence_samples = 0
            elif speech_detected:
                silence_samples += len(chunk)

            should_flush = False
            if speech_detected and silence_samples >= silence_pause_samples and buffer._size >= min_paragraph_samples:
                should_flush = True
            elif buffer._size >= max_paragraph_samples:
                should_flush = True

            if should_flush:
                accepted = self._emit_paragraph(buffer)
                speech_detected = False
                silence_samples = 0
                if not accepted:
                    continue
