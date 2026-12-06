"""Build a portable fallback catalog from the verified offline experiment; no server writes."""

import argparse
import json
from pathlib import Path

import numpy as np

from dejaview_ml.reranking import DocumentCatalog, vector_hash

MIN_VERIFIED_COSINE = 0.999


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path, help="verified_documents.json")
    parser.add_argument("--vectors", required=True, type=Path, help="corresponding vectors.npz")
    parser.add_argument("--text-revision", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    documents = json.loads(args.documents.read_text(encoding="utf-8"))
    with np.load(args.vectors, allow_pickle=False) as archive:
        vectors = archive["vectors"]
    if len(documents) != len(vectors) or vectors.shape != (len(documents), 768):
        raise ValueError("documents and text vectors do not match")
    rows = []
    for doc, vector in zip(documents, vectors, strict=True):
        if doc.get("vector_cosine", -1) < MIN_VERIFIED_COSINE or not np.isfinite(vector).all():
            raise ValueError("unverified source text or invalid vector")
        rows.append(
            {"id": doc["id"], "movie_id": doc["movie_id"], "text": doc["text"], "vector_sha256": vector_hash(vector)}
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(
        json.dumps({"schema_version": 1, "text_revision": args.text_revision, "documents": rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    DocumentCatalog(temp, args.text_revision)  # validate before replacing a deployment artifact
    temp.replace(args.out)
    print(f"Saved {len(rows)} passages to {args.out}")


if __name__ == "__main__":
    main()
