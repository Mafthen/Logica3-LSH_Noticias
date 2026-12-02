
import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normaliza el texto de una noticia."""

    text = unicodedata.normalize("NFC", text).lower()

    words = re.findall(r"\w+", text)

    return " ".join(words)


def tokenize(text: str) -> list[str]:
    """Divide el texto normalizado en palabras."""

    return normalize_text(text).split()


def shingle_windows(
    text: str, k: int = 3
) -> list[tuple[str, ...]]:
    """Genera todas las ventanas de k palabras."""

    if k < 1:
        raise ValueError("k debe ser mayor o igual a 1")

    words = tokenize(text)

    return [
        tuple(words[i:i + k])
        for i in range(len(words) - k + 1)
    ]


def get_shingles(
    text: str, k: int = 3
) -> set[tuple[str, ...]]:
    """Genera el conjunto de shingles únicos."""

    return set(shingle_windows(text, k))
