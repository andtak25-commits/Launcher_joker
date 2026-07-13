import re


def split_into_lines(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []

    parts = re.split(r"(?<=[.!?])\s+", text)
    lines = [part.strip() for part in parts if part.strip()]

    if len(lines) <= 1 and len(text) > 120:
        parts = re.split(r"(?<=[,;])\s+", text)
        lines = [part.strip() for part in parts if part.strip()]

    return lines if lines else [text]
