import logging
from collections.abc import Callable
from typing import TypeVar

from qdrant_client import QdrantClient, models

from dejaview_ml.config import COLLECTIONS, DIMENSIONS, SPEECH_COLLECTION
from dejaview_ml.storage import CARD_TEXT_SOURCES, point_id, point_payload
from scripts.index.embedding import Fragment
from scripts.index.errors import IndexingError

UPSERT_BATCH_SIZE = 256

T = TypeVar("T")

logger = logging.getLogger(__name__)


class VectorWriter:
    def __init__(self, client: QdrantClient, url: str) -> None:
        self._client = client
        self._url = url

    def check_collections(self, names: tuple[str, ...] = tuple(DIMENSIONS)) -> None:
        for name in names:
            size = DIMENSIONS[name]
            if not self._call(f"проверка коллекции {name}", lambda name=name: self._client.collection_exists(name)):
                raise IndexingError(
                    f"В Qdrant ({self._url}) нет коллекции «{name}». Коллекции создаёт ML-сервис при старте: "
                    "запустите его или проверьте ML_QDRANT_URL"
                )
            info = self._call(f"проверка коллекции {name}", lambda name=name: self._client.get_collection(name))
            vectors = info.config.params.vectors
            if not isinstance(vectors, models.VectorParams) or (
                vectors.size != size or vectors.distance != models.Distance.COSINE
            ):
                raise IndexingError(
                    f"Коллекция «{name}» не совпадает с моделью: нужно {size} измерений и Cosine, в Qdrant {vectors}"
                )
            index = info.payload_schema.get("movie_id")
            if index is None:
                logger.warning(
                    "В коллекции «%s» нет индекса payload по movie_id, удаление по фильму будет медленным", name
                )
            elif index.data_type != models.PayloadSchemaType.INTEGER:
                raise IndexingError(
                    f"Индекс movie_id в коллекции «{name}» должен быть integer, в Qdrant {index.data_type}"
                )

    def replace_movie(self, movie_id: int, fragments: dict[str, list[Fragment]]) -> dict[str, int]:
        # Заменяются только переданные коллекции: индексация одного текста не трогает кадры, видео и звук.
        # В text заменяются только точки карточки: сюжет пишет scripts.index.plot, и он остаётся.
        counts = {}
        for name, movie_fragments in fragments.items():
            if name == "text":
                counts[name] = self.update_text(movie_id, movie_fragments)
                continue
            self._call(f"удаление старых точек из {name}", lambda name=name: self._delete_movie(name, movie_id))
            counts[name] = self._write(name, movie_id, movie_fragments)
        return counts

    def delete_movie(self, movie_id: int) -> None:
        """Удалить все точки фильма, включая модальности, выключенные в ML-сервисе."""
        for name in COLLECTIONS:
            exists = self._call(f"проверка коллекции {name}", lambda name=name: self._client.collection_exists(name))
            if not exists:
                logger.info("%s: коллекция отсутствует, точек фильма %d нет", name, movie_id)
                continue
            result = self._call(
                f"удаление фильма {movie_id} из {name}", lambda name=name: self._delete_movie(name, movie_id)
            )
            if result.status != models.UpdateStatus.COMPLETED:
                raise IndexingError(
                    f"Qdrant не подтвердил завершение удаления фильма {movie_id} из {name}: {result.status}"
                )
            logger.info("%s: точки фильма %d удалены", name, movie_id)

    def update_text(self, movie_id: int, fragments: list[Fragment]) -> int:
        """Точки text без удаления фильма (contracts/backend-ml.md, «Коллекция text», «Индексация»): upsert
        по ID, затем удаление по ID точек, которых больше нет. Если запись упадёт, у фильма останутся прежние
        или уже новые точки, а не пустота."""
        count = self._write("text", movie_id, fragments)
        present = {fragment.source or "overview" for fragment in fragments}
        stale = [point_id("text", movie_id, source=source) for source in CARD_TEXT_SOURCES if source not in present]
        if stale:
            selector = models.PointIdsList(points=stale)
            self._call("удаление устаревших точек text", lambda: self._client.delete("text", selector, wait=True))
        return count

    def update_video(self, movie_id: int, fragments: list[Fragment]) -> int:
        """Перезаписать video по стабильным ID, после успешной записи убрать старый хвост."""
        if not fragments:
            raise IndexingError("Нет видеофрагментов: прежний видеоиндекс оставлен")
        count = self._write("video", movie_id, fragments)
        stale = models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="movie_id", match=models.MatchValue(value=movie_id))],
                must_not=[models.HasIdCondition(has_id=[point_id("video", movie_id, f.offset_sec) for f in fragments])],
            )
        )
        self._call("удаление устаревших точек video", lambda: self._client.delete("video", stale, wait=True))
        return count

    def _write(self, name: str, movie_id: int, fragments: list[Fragment]) -> int:
        points = [
            models.PointStruct(
                id=point_id(name, movie_id, fragment.offset_sec, fragment.source, fragment.chunk),
                vector=fragment.vector,
                payload={
                    **point_payload(name, movie_id, fragment.offset_sec, fragment.source, fragment.chunk),
                    **({"text": fragment.text} if name == "text" and fragment.text is not None else {}),
                },
            )
            for fragment in fragments
        ]
        for start in range(0, len(points), UPSERT_BATCH_SIZE):
            batch = points[start : start + UPSERT_BATCH_SIZE]
            self._call(f"запись в {name}", lambda name=name, batch=batch: self._client.upsert(name, batch, wait=True))
        logger.info("%s: записано %d точек", name, len(points))
        return len(points)

    def replace_plot(self, movie_id: int, fragments: list[Fragment]) -> int:
        """Точки сюжета фильма: сначала запись по стабильным ID, затем удаление его прежних кусков,
        которых больше нет. Пустой список удаляет сюжет фильма. Описание и метаданные не трогаются."""
        if any(fragment.source != "plot" for fragment in fragments):
            raise ValueError("replace_plot writes plot fragments only")
        count = self._write("text", movie_id, fragments) if fragments else 0
        ids = [point_id("text", movie_id, source="plot", chunk=fragment.chunk) for fragment in fragments]
        stale = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(key="movie_id", match=models.MatchValue(value=movie_id)),
                    models.FieldCondition(key="source", match=models.MatchValue(value="plot")),
                ],
                must_not=[models.HasIdCondition(has_id=ids)] if ids else [],
            )
        )
        self._call("удаление устаревших кусков сюжета", lambda: self._client.delete("text", stale, wait=True))
        return count

    def replace_speech(self, movie_id: int, windows: list[tuple[int, str, list[float]]]) -> int:
        """windows: (offset_sec, text, vector). Points are written by stable IDs first; only then the
        film's points that are no longer produced are deleted. If a batch fails, the film keeps its
        previous or already new lines instead of an empty or partial index."""
        name = SPEECH_COLLECTION
        if not windows:
            raise IndexingError(f"Нет реплик фильма {movie_id}: прежние реплики в {name} оставлены")
        if not self._call(f"проверка коллекции {name}", lambda: self._client.collection_exists(name)):
            raise IndexingError(
                f"В Qdrant ({self._url}) нет коллекции «{name}». Её создаёт ML-сервис новой версии при старте: "
                "перезапустите его или проверьте ML_QDRANT_URL"
            )
        points = [
            models.PointStruct(
                id=point_id(name, movie_id, offset),
                vector=vector,
                payload={**point_payload(name, movie_id, offset), "text": text},
            )
            for offset, text, vector in windows
        ]
        for start in range(0, len(points), UPSERT_BATCH_SIZE):
            batch = points[start : start + UPSERT_BATCH_SIZE]
            self._call(f"запись в {name}", lambda batch=batch: self._client.upsert(name, batch, wait=True))
        stale = models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="movie_id", match=models.MatchValue(value=movie_id))],
                must_not=[models.HasIdCondition(has_id=[point.id for point in points])],
            )
        )
        self._call(f"удаление устаревших точек из {name}", lambda: self._client.delete(name, stale, wait=True))
        logger.info("%s: записано %d точек", name, len(points))
        return len(points)

    def _delete_movie(self, collection: str, movie_id: int) -> models.UpdateResult:
        return self._client.delete(
            collection_name=collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="movie_id", match=models.MatchValue(value=movie_id))]
                )
            ),
            wait=True,
        )

    def _call(self, action: str, request: Callable[[], T]) -> T:
        try:
            return request()
        except Exception as error:
            raise IndexingError(
                f"Сбой Qdrant ({self._url}), {action}: {describe_qdrant_error(error)}. Проверьте ML_QDRANT_URL, "
                "ML_QDRANT_API_KEY и SSH-туннель (портов два: 6333 и 6334 для gRPC, иначе ML_QDRANT_PREFER_GRPC=false)"
            ) from error

    def close(self) -> None:
        self._client.close()


def describe_qdrant_error(error: Exception) -> str:
    details = getattr(error, "details", None)
    text = details() if callable(details) else str(error)
    return " ".join(str(text or type(error).__name__).split())


def connect(url: str, grpc_port: int, *, api_key: str | None, prefer_grpc: bool, timeout_seconds: int) -> VectorWriter:
    client = QdrantClient(
        url=url, api_key=api_key, grpc_port=grpc_port, prefer_grpc=prefer_grpc, timeout=timeout_seconds
    )
    return VectorWriter(client, url)
