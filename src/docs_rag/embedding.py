"""Embedders return L2-normalised float32 rows, so a dot product is a cosine similarity."""

import re
from hashlib import blake2b
from typing import Protocol

import numpy as np

DEFAULT_EMBEDDER = "fastembed:BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    spec: str
    """Identifies the model; stored in the index."""

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """A local ONNX model. fastembed downloads it on first use."""

    def __init__(self, model: str):
        from fastembed import TextEmbedding  # Slow import, not needed for the hash embedder.

        self.spec = f"fastembed:{model}"
        self._model = TextEmbedding(model)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return _normalised(np.array(list(self._model.passage_embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalised(np.array(list(self._model.query_embed(text))))[0]


class HashEmbedder:
    """Hashed bag of words: deterministic and offline, but with no notion of meaning."""

    def __init__(self, dimensions: int = 512):
        if dimensions < 1:
            raise ValueError("dimensions must be positive")
        self.spec = f"hash:{dimensions}"
        self._dimensions = dimensions

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        rows = np.zeros((len(texts), self._dimensions))
        for row, text in zip(rows, texts, strict=True):
            for token in re.findall(r"\w+", text.lower()):
                digest = int.from_bytes(blake2b(token.encode(), digest_size=8).digest())
                row[(digest >> 1) % self._dimensions] += 1 if digest & 1 else -1
        return _normalised(rows)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([text])[0]


def make_embedder(spec: str) -> Embedder:
    kind, _, argument = spec.partition(":")
    if kind == "fastembed" and argument:
        return FastEmbedder(argument)
    if kind == "hash" and (not argument or argument.isdecimal()):
        return HashEmbedder(int(argument)) if argument else HashEmbedder()
    raise ValueError(f"invalid embedder {spec!r}, expected fastembed:MODEL or hash[:DIMENSIONS]")


def _normalised(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return (rows / np.where(norms == 0, 1, norms)).astype(np.float32)
