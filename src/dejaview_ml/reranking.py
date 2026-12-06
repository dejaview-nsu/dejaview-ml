"""Optional, local cross-encoder for text candidates. Qdrant vectors remain unchanged."""

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
from qdrant_client import models

from dejaview_ml.config import Settings
from dejaview_ml.errors import MlError

MODEL_ID = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 512
logger = logging.getLogger(__name__)


def vector_hash(vector: list[float]) -> str:
    return hashlib.sha256(np.asarray(vector, dtype="<f4").tobytes()).hexdigest()


class DocumentCatalog:
    """Optional deployment artifact for older points without payload.text.

    A stable point ID is insufficient: reindexing may change its vector and text. Bind each
    fallback passage to the stored vector as well, rejecting a stale catalog explicitly.
    """

    def __init__(self, path: Path, text_revision: str):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1 or data.get("text_revision") != text_revision:
            raise ValueError("text document catalog has an incompatible schema or E5 revision")
        self.documents = {}
        for entry in data["documents"]:
            key = entry["id"]
            if (
                not isinstance(key, str)
                or key in self.documents
                or type(entry.get("movie_id")) is not int
                or not isinstance(entry.get("vector_sha256"), str)
                or len(entry["vector_sha256"]) != 64
                or not isinstance(entry["text"], str)
                or not entry["text"].strip()
            ):
                raise ValueError("invalid or duplicate text document")
            self.documents[key] = entry

    def get(self, point: models.ScoredPoint) -> str:
        entry = self.documents.get(str(point.id))
        payload = point.payload or {}
        if (
            entry is None
            or entry["movie_id"] != payload.get("movie_id")
            or not isinstance(point.vector, list)
            or entry["vector_sha256"] != vector_hash(point.vector)
        ):
            raise MlError(503, "NOT_READY", "text reranking context is unavailable")
        return entry["text"]


class TextReranker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.state = "loading"
        self.catalog: DocumentCatalog | None = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.settings.text_rerank_documents_path is not None:
            self.catalog = DocumentCatalog(
                self.settings.text_rerank_documents_path, self.settings.text_revision
            )
        self.device = self.settings.device
        if self.device == "auto":
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        options = {
            "revision": self.settings.text_rerank_revision,
            "cache_dir": str(self.settings.cache_dir),
            "local_files_only": self.settings.local_files_only,
            "trust_remote_code": False,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                **options,
            )
            .to(self.device)
            .eval()
        )
        self._score_pairs([["test", "warm up text reranking"]])
        self.state = "ready"
        logger.info(
            "reranker ready model=%s revision=%s device=%s",
            MODEL_ID,
            self.settings.text_rerank_revision,
            self.device,
        )

    def _score_pairs(self, pairs: list[list[str]]) -> list[float]:
        import torch

        # Sort by token length before padding. The model sees the same tokens, but short
        # overviews/metadata do not pay for padding to a long plot's 512 tokens in every batch.
        encoded = self.tokenizer(pairs, padding=False, truncation=True, max_length=MAX_LENGTH)
        order = sorted(range(len(pairs)), key=lambda i: len(encoded["input_ids"][i]), reverse=True)
        result = [0.0] * len(pairs)
        for start in range(0, len(order), self.settings.text_rerank_batch_size):
            indices = order[start : start + self.settings.text_rerank_batch_size]
            batch = {key: [values[i] for i in indices] for key, values in encoded.items()}
            inputs = self.tokenizer.pad(batch, padding=True, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                scores = (
                    self.model(**inputs, return_dict=True).logits.reshape(-1).float().cpu().numpy()
                )
            if not np.isfinite(scores).all():
                raise RuntimeError("reranker produced invalid scores")
            for i, score in zip(indices, scores, strict=True):
                result[i] = float(score)
        return result

    def rank(self, query: str, points: list[models.ScoredPoint]) -> list[int]:
        if not points:
            return []
        started = time.monotonic()
        pairs = []
        for point in points:
            text = (point.payload or {}).get("text")
            if not isinstance(text, str) or not text.strip():
                if self.catalog is None:
                    raise MlError(503, "NOT_READY", "text reranking context is unavailable")
                text = self.catalog.get(point)
            pairs.append([query, text])
        scores = self._score_pairs(pairs)
        films: dict[int, float] = {}
        for point, score in zip(points, scores, strict=True):
            mid = (point.payload or {}).get("movie_id")
            if type(mid) is not int:
                raise RuntimeError("Qdrant point has invalid movie_id")
            films[mid] = max(films.get(mid, float("-inf")), score)
        logger.info(
            "text rerank films=%d passages=%d duration_ms=%.1f",
            len(films),
            len(points),
            (time.monotonic() - started) * 1000,
        )
        return sorted(films, key=lambda mid: (-films[mid], mid))[:10]
