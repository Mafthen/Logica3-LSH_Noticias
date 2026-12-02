
import hashlib
import random


class MinHasher:
    """Genera firmas MinHash reproducibles."""

    PRIME = 2**61 - 1

    def __init__(
        self,
        num_hashes: int = 100,
        seed: int = 42
    ):

        if num_hashes < 1:
            raise ValueError(
                "num_hashes debe ser positivo"
            )

        self.num_hashes = num_hashes

        rng = random.Random(seed)

        self.coefficients = [
            (
                rng.randrange(1, self.PRIME),
                rng.randrange(self.PRIME)
            )
            for _ in range(num_hashes)
        ]

    def base_hash(
        self,
        shingle: tuple[str, ...]
    ) -> int:
        """Convierte un shingle en un entero estable."""

        text = " ".join(shingle)

        digest = hashlib.sha256(
            text.encode("utf-8")
        ).digest()

        return (
            int.from_bytes(digest, "big")
            % self.PRIME
        )

    def _hash(
        self,
        x: int,
        index: int
    ) -> int:

        a, b = self.coefficients[index]

        return (a * x + b) % self.PRIME

    def signature(
        self,
        shingles: set[tuple[str, ...]]
    ) -> tuple[int, ...]:
        """Conserva el mínimo de cada función hash."""

        if not shingles:
            raise ValueError(
                "No se puede firmar un conjunto vacío"
            )

        values = [
            self.base_hash(s)
            for s in shingles
        ]

        return tuple(
            min(
                self._hash(x, i)
                for x in values
            )
            for i in range(self.num_hashes)
        )

    def hash_values(
        self,
        shingles: set[tuple[str, ...]],
        index: int
    ):
        """Muestra los valores hash para el laboratorio."""

        if not 0 <= index < self.num_hashes:
            raise ValueError(
                "Índice de función hash inválido"
            )

        return [
            (
                shingle,
                self._hash(
                    self.base_hash(shingle),
                    index
                )
            )
            for shingle in sorted(shingles)
        ]


def estimate_similarity(
    sig_a: tuple[int, ...],
    sig_b: tuple[int, ...]
) -> float:
    """Estima Jaccard mediante las posiciones iguales."""

    if not sig_a or len(sig_a) != len(sig_b):
        raise ValueError(
            "Las firmas deben tener igual longitud positiva"
        )

    matches = sum(
        a == b
        for a, b in zip(sig_a, sig_b)
    )

    return matches / len(sig_a)
