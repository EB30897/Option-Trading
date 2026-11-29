"""
Embedders. All return L2-normalised float32 matrices, so cosine similarity is a dot product.

* ``HashingEmbedder`` (default, offline, no dependencies): signed feature hashing of
  word unigrams + bigrams with sublinear TF. It is a *lexical* embedding: robust and
  free, but it won't match synonyms ("headcount reduction" vs "layoffs"). Hybrid
  retrieval with BM25 covers exact terms either way.
* ``VoyageEmbedder``: semantic embeddings via the Voyage AI API (Anthropic's
  recommended embeddings provider). ``voyage-finance-2`` is tuned for financial text.
  Needs ``VOYAGE_API_KEY`` and network access to api.voyageai.com. Not exercised in
  this repo's tests.
"""

from __future__ import annotations

import os
import re
import zlib
from typing import Literal, Protocol

import httpx
import numpy as np
from numpy.typing import NDArray

Kind = Literal["document", "query"]
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    def embed(self, texts: list[str], kind: Kind) -> NDArray[np.float32]: ...


def _normalise(m: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    out: NDArray[np.float32] = (m / np.where(norms > 0, norms, 1.0)).astype(np.float32)
    return out


def _stem(tok: str) -> str:
    for suf in ("ings", "ing", "ies", "ed", "es", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)] + ("y" if suf == "ies" else "")
    return tok


class HashingEmbedder:
    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim

    @property
    def name(self) -> str:
        return f"hashing-{self.dim}"

    def embed(self, texts: list[str], kind: Kind = "document") -> NDArray[np.float32]:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = [_stem(x) for x in _TOKEN.findall(t.lower())]
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            counts: dict[int, float] = {}
            for f in feats:
                h = zlib.crc32(f.encode())
                idx, sign = h % self.dim, 1.0 if (h >> 31) & 1 else -1.0
                counts[idx] = counts.get(idx, 0.0) + sign
            for idx, c in counts.items():
                m[i, idx] = np.sign(c) * (1.0 + np.log(abs(c))) if c else 0.0
        return _normalise(m)


class VoyageEmbedder:
    URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, model: str = "voyage-finance-2", batch: int = 64, timeout: float = 60.0) -> None:
        key = os.environ.get("VOYAGE_API_KEY")
        if not key:
            raise RuntimeError("VOYAGE_API_KEY is not set")
        self.model = model
        self.batch = batch
        self._c = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {key}"})

    @property
    def name(self) -> str:
        return f"voyage:{self.model}"

    def embed(self, texts: list[str], kind: Kind = "document") -> NDArray[np.float32]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch):
            r = self._c.post(self.URL, json={"input": texts[start:start + self.batch], "model": self.model,
                                             "input_type": kind})
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
        return _normalise(np.array(out, dtype=np.float32))


def build_embedder(kind: str, model: str | None = None) -> Embedder:
    if kind == "voyage":
        return VoyageEmbedder(model or "voyage-finance-2")
    return HashingEmbedder()
