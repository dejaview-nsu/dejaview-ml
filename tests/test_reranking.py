import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from qdrant_client import models
from test_api import TestEncoders

from dejaview_ml.app import create_app
from dejaview_ml.config import Settings
from dejaview_ml.errors import MlError
from dejaview_ml.reranking import DocumentCatalog, TextReranker, vector_hash
from dejaview_ml.storage import SchemaMismatch, VectorStore


def hit(mid=1, score=0.9, text="source passage", vector=None):
    payload = {"movie_id": mid, "source": "overview", "type": "text"}
    if text is not None:
        payload["text"] = text
    return models.ScoredPoint(id=mid, version=0, score=score, payload=payload, vector=vector)


def test_catalog_is_bound_to_point_and_vector(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "text_revision": "e5",
                "documents": [
                    {
                        "id": "1",
                        "movie_id": 1,
                        "text": "original text",
                        "vector_sha256": vector_hash([1.0, 0.0]),
                    }
                ],
            }
        )
    )
    catalog = DocumentCatalog(path, "e5")
    assert catalog.get(hit(text=None, vector=[1.0, 0.0])) == "original text"
    for point in (
        hit(text=None, vector=[0.0, 1.0]),
        hit(2, text=None, vector=[1.0, 0.0]),
        hit(text=None),
    ):
        with pytest.raises(MlError) as error:
            catalog.get(point)
        assert error.value.status == 503
    with pytest.raises(ValueError, match="incompatible"):
        DocumentCatalog(path, "other revision")


def test_rerank_uses_passage_max_not_fragment_count():
    ranker = TextReranker(Settings(_env_file=None))
    ranker._score_pairs = Mock(return_value=[-2.0, -3.0, -1.0])
    assert ranker.rank("query", [hit(1), hit(1), hit(2)]) == [2, 1]
    assert ranker._score_pairs.call_args.args[0] == [["query", "source passage"]] * 3


def test_missing_passage_is_explicit_not_a_guessed_context():
    ranker = TextReranker(Settings(_env_file=None))
    ranker._score_pairs = Mock()
    with pytest.raises(MlError):
        ranker.rank("query", [hit(text=None)])
    ranker._score_pairs.assert_not_called()
    assert ranker.rank("query", []) == []


def test_payload_text_takes_precedence_over_optional_legacy_catalog():
    ranker = TextReranker(Settings(_env_file=None))
    ranker.catalog = Mock()
    ranker._score_pairs = Mock(return_value=[1.0])
    assert ranker.rank("query", [hit()]) == [1]
    ranker.catalog.get.assert_not_called()


@pytest.mark.parametrize("quoted", [None, [603]])
def test_api_reranks_descriptions_but_preserves_quote_route(quoted):
    settings = Settings(_env_file=None, text_rerank_enabled=True)
    store = AsyncMock()
    store.healthy.return_value = True
    store.text_rerank_candidates.return_value = ([hit()], quoted)
    ranker = SimpleNamespace(state="ready", load=Mock(), rank=Mock(return_value=[550]))
    with TestClient(create_app(settings, TestEncoders(), store, ranker)) as client:
        response = client.post("/v1/search/text", json={"query": "a description"})
    assert response.status_code == 200
    assert response.json()["movie_ids"] == ([603] if quoted is not None else [550])
    if quoted is not None:
        ranker.rank.assert_not_called()
    else:
        ranker.rank.assert_called_once()
    store.search_text.assert_not_called()


def test_disabled_flag_restores_old_path_without_loading_reranker():
    settings = Settings(_env_file=None, text_rerank_enabled=False)
    store = AsyncMock()
    store.healthy.return_value = True
    store.search_text.return_value = [603]
    ranker = SimpleNamespace(state="failed", load=Mock(side_effect=RuntimeError()), rank=Mock())
    with TestClient(create_app(settings, TestEncoders(), store, ranker)) as client:
        response = client.post("/v1/search/text", json={"query": "a description"})
    assert response.json() == {"movie_ids": [603]}
    ranker.load.assert_not_called()
    ranker.rank.assert_not_called()
    store.text_rerank_candidates.assert_not_called()


def test_reranker_failure_is_visible_as_text_not_ready():
    settings = Settings(_env_file=None, text_rerank_enabled=True)
    store = AsyncMock()
    store.healthy.return_value = True
    ranker = SimpleNamespace(
        state="failed", load=Mock(side_effect=FileNotFoundError()), rank=Mock()
    )
    with TestClient(create_app(settings, TestEncoders(), store, ranker)) as client:
        assert client.get("/health").json()["models"]["text"] == "failed"
        assert client.post("/v1/search/text", json={"query": "test"}).status_code == 503
    ranker.rank.assert_not_called()


@pytest.mark.parametrize("quote", [False, True])
async def test_storage_groups_candidates_and_gates_quotes(quote):
    client = AsyncMock()
    client.query_points_groups.return_value = SimpleNamespace(
        groups=[SimpleNamespace(hits=[hit()])]
    )
    line = hit(603, 0.95, "зеленый крокодил прыгает")
    client.query_points.return_value = SimpleNamespace(points=[line] if quote else [])
    store = VectorStore(Settings(_env_file=None, text_rerank_documents_path="catalog.json"), client)
    points, ranking = await store.text_rerank_candidates([1.0], "зеленый крокодил прыгает")
    kwargs = client.query_points_groups.call_args.kwargs
    assert (kwargs["limit"], kwargs["group_size"], kwargs["with_vectors"]) == (40, 2, True)
    if quote:
        assert ranking[0] == 603 and not points
    else:
        assert points[0].payload["movie_id"] == 1 and ranking is None


async def test_validation_only_startup_never_creates_collections():
    client = AsyncMock()
    client.collection_exists.return_value = False
    store = VectorStore(Settings(_env_file=None, qdrant_manage_collections=False), client)
    with pytest.raises(SchemaMismatch):
        await store.ensure_collections()
    client.create_collection.assert_not_called()
    client.create_payload_index.assert_not_called()


def test_padding_optimization_restores_original_passage_order():
    import torch
    from transformers import BatchEncoding

    class Tokenizer:
        shapes = []

        def __call__(self, pairs, **kwargs):
            assert len(pairs) == 4
            ids = [[1], [2] * 5, [3] * 2, [4] * 4]
            return {"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]}

        def pad(self, batch, **kwargs):
            width = max(map(len, batch["input_ids"]))
            self.shapes.append(width)
            return BatchEncoding(
                {
                    key: torch.tensor([row + [0] * (width - len(row)) for row in values])
                    for key, values in batch.items()
                }
            )

    ranker = TextReranker(Settings(_env_file=None, text_rerank_batch_size=2))
    ranker.device = "cpu"
    ranker.tokenizer = Tokenizer()
    ranker.model = lambda input_ids, **kwargs: SimpleNamespace(logits=input_ids.sum(dim=1).float())
    assert ranker._score_pairs([["q", "doc"]] * 4) == [1.0, 10.0, 6.0, 16.0]
    assert ranker.tokenizer.shapes == [5, 2]


async def test_dropped_qdrant_read_reconnects_once():
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException

    request = AsyncMock(
        side_effect=[ResponseHandlingException(httpx.RemoteProtocolError("closed")), "ok"]
    )
    assert await VectorStore._read(request) == "ok"
    assert request.call_count == 2


async def test_timeouts_are_not_repeated_beyond_request_deadline():
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException

    request = AsyncMock(side_effect=ResponseHandlingException(httpx.ReadTimeout("timeout")))
    with pytest.raises(ResponseHandlingException):
        await VectorStore._read(request)
    assert request.call_count == 1


async def test_validation_only_startup_never_creates_payload_indexes():
    client = AsyncMock()
    client.collection_exists.return_value = True
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=models.VectorParams(size=768, distance=models.Distance.COSINE)
            )
        ),
        payload_schema={},
    )
    store = VectorStore(Settings(_env_file=None, qdrant_manage_collections=False), client)
    with pytest.raises(SchemaMismatch, match="movie_id index missing"):
        await store.ensure_collections()
    client.create_payload_index.assert_not_called()
    client.create_collection.assert_not_called()
