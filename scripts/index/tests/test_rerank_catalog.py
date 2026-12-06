import json
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import models

from dejaview_ml.reranking import DocumentCatalog
from scripts.index.rerank_catalog import main


def export_inputs(tmp_path: Path, cosine: float = 1.0):
    docs = tmp_path / "documents.json"
    docs.write_text(json.dumps([{"id": "1", "movie_id": 603, "text": "test passage", "vector_cosine": cosine}]))
    vectors = tmp_path / "vectors.npz"
    np.savez_compressed(vectors, vectors=np.array([[1.0] + [0.0] * 767], dtype=np.float32))
    out = tmp_path / "catalog.json"
    return ["--documents", str(docs), "--vectors", str(vectors), "--text-revision", "e5", "--out", str(out)], out


def test_catalog_export_can_be_used_by_the_service(tmp_path):
    args, out = export_inputs(tmp_path)
    main(args)
    catalog = DocumentCatalog(out, "e5")
    point = models.ScoredPoint(id=1, version=0, score=1.0, payload={"movie_id": 603}, vector=[1.0] + [0.0] * 767)
    assert catalog.get(point) == "test passage"


def test_unverified_export_preserves_the_previous_artifact(tmp_path):
    args, out = export_inputs(tmp_path, cosine=0.8)
    out.write_text("old catalog")
    with pytest.raises(ValueError, match="unverified"):
        main(args)
    assert out.read_text() == "old catalog"
