import numpy as np

WHISPER_SAMPLE_RATE = 16000


def bytes_to_float32(audio_bytes: bytes, channels: int) -> np.ndarray:
    audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


def resample(audio: np.ndarray, source_rate: int, target_rate: int = WHISPER_SAMPLE_RATE) -> np.ndarray:
    if source_rate == target_rate or len(audio) == 0:
        return audio
    duration = len(audio) / source_rate
    target_length = max(1, int(duration * target_rate))
    source_times = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    target_times = np.linspace(0.0, duration, num=target_length, endpoint=False)
    return np.interp(target_times, source_times, audio).astype(np.float32)


def rms(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


class StreamBuffer:
    """Fixed-size ring buffer to avoid unbounded memory growth during long capture."""

    def __init__(self, capacity: int) -> None:
        self._data = np.zeros(capacity, dtype=np.float32)
        self._capacity = capacity
        self._size = 0

    def extend(self, chunk: np.ndarray) -> None:
        if len(chunk) == 0:
            return

        if len(chunk) >= self._capacity:
            self._data[:] = chunk[-self._capacity :]
            self._size = self._capacity
            return

        overflow = self._size + len(chunk) - self._capacity
        if overflow > 0:
            keep = self._size - overflow
            if keep > 0:
                self._data[:keep] = self._data[overflow : overflow + keep]
            self._size = keep

        end = self._size + len(chunk)
        self._data[self._size : end] = chunk
        self._size = end

    def take_window(self, window_size: int, hop_size: int) -> np.ndarray | None:
        if self._size < window_size:
            return None

        window = self._data[:window_size].copy()
        remaining = self._size - hop_size
        if remaining > 0:
            self._data[:remaining] = self._data[hop_size : hop_size + remaining]
        self._size = max(0, remaining)
        return window
