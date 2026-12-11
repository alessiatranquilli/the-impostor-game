"""Read the requested English Numberbatch vectors from the release archive."""

import gzip
from pathlib import Path

import numpy as np


def load_numberbatch(path: Path, words: set[str]) -> dict[str, np.ndarray]:
    """Look up words and space-delimited compounds without substituting missing terms."""
    labels = {"_".join(word.split()): word for word in words}
    embeddings = {}
    with gzip.open(path, "rt", encoding="utf-8") as source:
        _, dimensions = map(int, next(source).split())
        for line in source:
            label, _, values = line.partition(" ")
            word = labels.get(label.removeprefix("/c/en/"))
            if word is None:
                continue
            vector = np.fromstring(values, sep=" ", dtype=np.float64)
            norm = np.linalg.norm(vector)
            if vector.size != dimensions or not np.isfinite(norm) or norm == 0:
                raise ValueError(f"Invalid Numberbatch vector for {word!r}")
            embeddings[word] = vector / norm
    return embeddings
