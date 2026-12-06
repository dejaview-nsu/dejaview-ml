import asyncio
import re
from collections import defaultdict
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid5

import httpx
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from dejaview_ml.config import COLLECTIONS, DIMENSIONS, SPEECH_COLLECTION, Settings
from dejaview_ml.embeddings import AudioQuery
from dejaview_ml.errors import MlError
from dejaview_ml.video_sampling import VIDEO_SEGMENT_SEC

# Text points of a film: one per card field (overview, metadata), and the plot from Wikipedia
# split into numbered chunks (plot), see scripts/index/wiki.py.
CARD_TEXT_SOURCES = ("overview", "metadata")
TEXT_SOURCES = (*CARD_TEXT_SOURCES, "plot")
METADATA_ACTORS = 10


class SchemaMismatch(RuntimeError):
    pass


def point_payload(
    modality: str,
    movie_id: int,
    offset_sec: int | None = None,
    source: str | None = None,
    chunk: int | None = None,
) -> dict:
    if modality not in COLLECTIONS or type(movie_id) is not int:
        raise ValueError("invalid modality or movie_id")
    if not -(2**63) <= movie_id < 2**63:
        raise ValueError("movie_id must fit int64")
    result = {"movie_id": movie_id, "type": modality}
    if modality == "text":
        if offset_sec is not None:
            raise ValueError("text must not have offset_sec")
        source = source or "overview"
        if source not in TEXT_SOURCES:
            raise ValueError(f"text source must be one of {TEXT_SOURCES}")
        result["source"] = source
        if source == "plot":
            if type(chunk) is not int or chunk < 0:
                raise ValueError("plot chunk must be a nonnegative integer")
            result["chunk"] = chunk
        elif chunk is not None:
            raise ValueError("only plot has chunk")
    else:
        if type(offset_sec) is not int or offset_sec < 0:
            raise ValueError("offset_sec must be a nonnegative integer")
        if source is not None or chunk is not None:
            raise ValueError("only text has source and chunk")
        result["offset_sec"] = offset_sec
    return result


def point_id(
    modality: str,
    movie_id: int,
    offset_sec: int | None = None,
    source: str | None = None,
    chunk: int | None = None,
) -> str:
    payload = point_payload(modality, movie_id, offset_sec, source, chunk)
    if modality != "text":
        suffix = f":{offset_sec}"
    elif payload["source"] == "plot":
        suffix = f":plot:{chunk}"
    else:
        suffix = ":metadata" if payload["source"] == "metadata" else ""
    return str(uuid5(NAMESPACE_URL, f"dejaview:{modality}:{movie_id}{suffix}"))


def metadata_passage(movie: Any) -> str | None:
    """Строка точки metadata без префикса: `passage: ` добавляет Encoders.encode_text."""
    parts = []
    if movie.genres:
        parts.append("Жанр: " + ", ".join(g.name for g in movie.genres) + ".")
    if movie.release_date:
        year = movie.release_date.year
        parts.append(f"Год: {year}, {year // 10 * 10}-е.")
    if movie.countries:
        parts.append("Страна: " + ", ".join(c.name for c in movie.countries) + ".")
    directors = [member.name for member in movie.crew if member.role == "director"]
    if directors:
        parts.append("Режиссёр: " + ", ".join(directors) + ".")
    actors = [
        f"{a.name} ({a.character})" if a.character else a.name
        for a in movie.actors[:METADATA_ACTORS]
    ]
    if actors:
        parts.append("В ролях: " + "; ".join(actors) + ".")
    return " ".join(parts) or None


def aggregate(
    points: list[models.ScoredPoint], limit: int = 1, combine: Literal["sum", "max"] = "sum"
) -> list[int]:
    unique: dict[str, models.ScoredPoint] = {}
    for point in points:
        key = str(point.id)
        if key not in unique or point.score > unique[key].score:
            unique[key] = point
    totals: dict[int, float] = defaultdict(float)
    for point in unique.values():
        movie_id = (point.payload or {}).get("movie_id")
        if type(movie_id) is not int:
            raise RuntimeError("Qdrant point has invalid movie_id")
        if combine == "max":
            totals[movie_id] = max(totals.get(movie_id, point.score), point.score)
        else:
            totals[movie_id] += point.score
    return sorted(totals, key=lambda movie_id: (-totals[movie_id], movie_id))[:limit]


# Matches of consecutive query windows must land at consecutive moments of the same film.
# Tolerance covers the index grid: a query window rarely starts exactly on an indexed offset.
TEMPORAL_TOLERANCE_SEC = {"video": float(VIDEO_SEGMENT_SEC), "audio": 10.0}
TEMPORAL_CANDIDATES = 100

# Audio search scores every film twice: by CLAP (how well the query windows line up in time with
# the film's sound) and by its dialogue (the transcript among the film's transcribed lines) -
# and adds them.
CLAP_WEIGHT = 2.0
# A text query may be a quote. Its policy is separate from the audio one (speech_scores): a query
# in Russian, the language of the dub, counts its line by shared meaningful words, and only if the
# line is at least as close to the query as the film's best description or the text threshold.
# Tested on 291 queries over 117 films (26 with dialogue): quotes from subtitles in another
# translation than the dub are found first in 51/72 instead of 4/72, while descriptions,
# directors and taglines keep 102 of 179 first answers, as without dialogue. Without the
# closeness condition, generic words ("фильм", "работа", "человек") pulled 44 of them to random
# lines.
# A query in another language (an English quote, #17152) shares no words with the Russian lines,
# and is closer to junk lines (credits, names) than to descriptions. Its film counts only if its
# best line is ahead of every other film's best line by FOREIGN_QUOTE_GAP: on 59 English queries
# 7 of 26 quotes are found first, none of 12 quotes from films without dialogue nor of 21
# descriptions is taken over (0.02 took one).
FOREIGN_QUOTE_GAP = 0.025
TEXT_LIMIT = 10
SPEECH_CANDIDATES = 50

SPEECH_WORD_WEIGHT = 0.5
SPEECH_MIN_SHARED_WORDS = 0.34
SPEECH_MIN_WORDS = 2
STEM_LENGTH = 5
STOP_WORDS = frozenset(
    """что это как так вот ещё еще уже там тут где кто чем чего тебя тебе меня мне его ему её она
    они оно мы вы ты он нас вас них ним нам вам был была было были быть есть нет да не ни но или
    если когда тоже только даже ведь ваш ваша мой моя моё мое твой твоя наш наша свой этот эта эти
    тот того той тем всё все всех весь вся всем очень может можно надо нужно будет буду будем
    хорошо ладно ну ага пока хватит знаю знаешь думаю хочу хочешь давай почему зачем сейчас здесь
    теперь потом тогда просто всегда никогда ничего сам сама себя себе него неё нее этого этом
    этой""".replace("ё", "е").split()
)


def temporal_scores(
    windows: list[tuple[float, list[models.ScoredPoint]]], tolerance: float
) -> dict[int, float]:
    """windows: (query offset, hits) per query window.

    A film scores the best sum of one hit per window whose film offset minus query offset
    agrees within tolerance. Scattered look-alike fragments add up only if they line up in time.
    """
    hits: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for window, (query_offset, points) in enumerate(windows):
        for point in points:
            payload = point.payload or {}
            movie_id, offset = payload.get("movie_id"), payload.get("offset_sec")
            if type(movie_id) is not int or type(offset) is not int:
                raise RuntimeError("Qdrant point has invalid movie_id or offset_sec")
            hits[movie_id].append((window, offset - query_offset, point.score))
    totals = {}
    for movie_id, film_hits in hits.items():
        best = 0.0
        for _, anchor, _ in film_hits:
            per_window: dict[int, float] = {}
            for window, shift, score in film_hits:
                if abs(shift - anchor) <= tolerance and score > per_window.get(window, -1.0):
                    per_window[window] = score
            best = max(best, sum(per_window.values()))
        totals[movie_id] = best
    return totals


def temporal_aggregate(
    windows: list[tuple[float, list[models.ScoredPoint]]],
    tolerance: float,
    limit: int = 1,
) -> list[int]:
    totals = temporal_scores(windows, tolerance)
    return sorted(totals, key=lambda movie_id: (-totals[movie_id], movie_id))[:limit]


def word_stems(text: str) -> set[str]:
    """Meaningful words, crudely stemmed: Russian endings change with case and tense, the first
    letters rarely do. Common words and words shorter than 3 letters are dropped. "ё" is read as
    "е": Whisper and people write it either way."""
    return {
        word[:STEM_LENGTH]
        for word in re.findall(r"\w+", text.lower().replace("ё", "е"))
        if len(word) >= 3 and word not in STOP_WORDS
    }


def shared_words(transcript: str, line: str) -> float:
    query = word_stems(transcript)
    return len(query & word_stems(line)) / len(query) if query else 0.0


def speech_scores(hits: list[models.ScoredPoint], transcript: str) -> dict[int, float]:
    """Best dialogue match per film: text similarity plus shared words. Lines sharing too few
    meaningful words with the transcript, and transcripts with too few of them, give nothing."""
    if len(word_stems(transcript)) < SPEECH_MIN_WORDS:
        return {}
    totals: dict[int, float] = {}
    for hit in hits:
        payload = hit.payload or {}
        movie_id = payload.get("movie_id")
        if type(movie_id) is not int:
            raise RuntimeError("Qdrant point has invalid movie_id")
        words = shared_words(transcript, str(payload.get("text", "")))
        if words < SPEECH_MIN_SHARED_WORDS:
            continue
        score = hit.score + SPEECH_WORD_WEIGHT * words
        totals[movie_id] = max(totals.get(movie_id, score), score)
    return totals


def foreign_query(query: str) -> bool:
    """Not in Russian, the language of the dialogue: more Latin letters than Cyrillic."""
    latin = len(re.findall(r"[a-z]", query, re.IGNORECASE))
    return latin > len(re.findall(r"[а-яё]", query, re.IGNORECASE))


def quote_scores(
    lines: list[models.ScoredPoint], query: str, gate: float, limit: int
) -> dict[int, float]:
    """Films whose dialogue line the text query quotes; gate: the least similarity a line needs
    (the best description, or the text threshold if higher); limit: how many lines were asked
    for. See FOREIGN_QUOTE_GAP."""
    if not foreign_query(query):
        return speech_scores([line for line in lines if line.score >= gate], query)
    best: dict[int, float] = {}
    for line in lines:
        movie_id = (line.payload or {}).get("movie_id")
        if type(movie_id) is not int:
            raise RuntimeError("Qdrant point has invalid movie_id")
        best[movie_id] = max(best.get(movie_id, line.score), line.score)
    ranked = sorted(best, key=lambda movie_id: (-best[movie_id], movie_id))
    if not ranked or best[ranked[0]] < gate:
        return {}
    runner_up = best[ranked[1]] if len(ranked) > 1 else -1.0
    if len(lines) >= limit:
        runner_up = max(runner_up, min(line.score for line in lines))
    if best[ranked[0]] - runner_up < FOREIGN_QUOTE_GAP:
        return {}
    return {ranked[0]: best[ranked[0]]}


def text_ranking(text: dict[int, float], speech: dict[int, float]) -> list[int]:
    """text: per-film best similarity to its description or metadata; speech: dialogue score of
    films whose line matched the query as a quote. A quoted film the description candidates
    missed gets the weakest description score among them."""
    floor = min(text.values(), default=0.0)
    totals = {
        movie_id: text.get(movie_id, floor) + speech.get(movie_id, 0.0)
        for movie_id in text.keys() | speech.keys()
    }
    return sorted(totals, key=lambda movie_id: (-totals[movie_id], movie_id))


def audio_ranking(clap: dict[int, float], speech: dict[int, float]) -> list[int]:
    """clap: per-film CLAP score averaged over query windows; speech: dialogue score. A film the
    CLAP candidates missed gets the weakest CLAP score among them, not zero: a phone recording
    of speech often leaves the right film out of CLAP's nearest fragments altogether."""
    floor = min(clap.values(), default=0.0)
    totals = {
        movie_id: CLAP_WEIGHT * clap.get(movie_id, floor) + speech.get(movie_id, 0.0)
        for movie_id in clap.keys() | speech.keys()
    }
    return sorted(totals, key=lambda movie_id: (-totals[movie_id], movie_id))


class VectorStore:
    def __init__(self, settings: Settings, client: AsyncQdrantClient | None = None):
        self.settings = settings
        api_key = settings.qdrant_api_key and settings.qdrant_api_key.get_secret_value()
        self.client = client or AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=api_key or None,
            grpc_port=settings.qdrant_grpc_port,
            prefer_grpc=settings.qdrant_prefer_grpc,
            timeout=settings.qdrant_timeout_seconds,
            limits=httpx.Limits(keepalive_expiry=2.0),
        )

    async def ensure_collections(self) -> None:
        for name, size in COLLECTIONS.items():
            if not await self.client.collection_exists(name):
                if not self.settings.qdrant_manage_collections:
                    raise SchemaMismatch(
                        f"{name}: collection missing; automatic creation is disabled"
                    )
                await self.client.create_collection(
                    name,
                    vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
                )
            info = await self.client.get_collection(name)
            vectors = info.config.params.vectors
            if not isinstance(vectors, models.VectorParams) or (
                vectors.size != size or vectors.distance != models.Distance.COSINE
            ):
                raise SchemaMismatch(
                    f"{name}: expected {size} dimensions and Cosine; got {vectors}"
                )
            index = info.payload_schema.get("movie_id")
            if index is not None and index.data_type != models.PayloadSchemaType.INTEGER:
                raise SchemaMismatch(f"{name}: movie_id payload index must be integer")
            if index is None:
                if not self.settings.qdrant_manage_collections:
                    raise SchemaMismatch(
                        f"{name}: movie_id index missing; automatic creation is disabled"
                    )
                await self.client.create_payload_index(
                    name,
                    "movie_id",
                    field_schema=models.PayloadSchemaType.INTEGER,
                    wait=True,
                )

    async def healthy(self) -> bool:
        try:
            names = {c.name for c in (await self.client.get_collections()).collections}
            return set(COLLECTIONS) <= names
        except Exception:
            return False

    async def search(
        self, modality: str, vectors: list[list[float]], offsets: list[float] | None = None
    ) -> list[int]:
        """offsets: start of each query window in seconds. With several windows of a timed
        modality, films are ranked by time-consistent matches instead of a plain sum."""
        if offsets is not None and len(vectors) > 1 and modality in TEMPORAL_TOLERANCE_SEC:
            if len(offsets) != len(vectors):
                raise ValueError("offsets must match vectors")
            limit = max(self.settings.top_k, TEMPORAL_CANDIDATES)
            windows = [
                (offset, await self._query(modality, vector, limit))
                for offset, vector in zip(offsets, vectors, strict=True)
            ]
            return temporal_aggregate(windows, TEMPORAL_TOLERANCE_SEC[modality])

        if modality == "text":
            films = [await self._query_films(modality, v, self.settings.top_k) for v in vectors]
            return aggregate([point for points in films for point in points], TEXT_LIMIT, "max")

        # Global top-K across query segments; duplicate point hits count only once.
        points: dict[str, models.ScoredPoint] = {}
        for vector in vectors:
            for point in await self._query(modality, vector, self.settings.top_k):
                key = str(point.id)
                if key not in points or point.score > points[key].score:
                    points[key] = point
        nearest = sorted(points.values(), key=lambda point: (-point.score, str(point.id)))
        return aggregate(nearest[: self.settings.top_k], limit=1)

    async def search_text(self, vector: list[float], query: str) -> list[int]:
        """Films by description and metadata, with quoted dialogue raised to the top."""
        text: dict[int, float] = {}
        for point in await self._query_films("text", vector, self.settings.top_k):
            movie_id = (point.payload or {}).get("movie_id")
            if type(movie_id) is not int:
                raise RuntimeError("Qdrant point has invalid movie_id")
            text[movie_id] = max(text.get(movie_id, point.score), point.score)
        # A line must clear what a description has to: the best one found, and the text threshold
        # itself when it has cut every description off.
        gate = max(text.values(), default=-1.0)
        threshold = self.settings.threshold("text")
        if threshold is not None:
            gate = max(gate, threshold)
        lines = await self._query(SPEECH_COLLECTION, vector, SPEECH_CANDIDATES)
        return text_ranking(text, quote_scores(lines, query, gate, SPEECH_CANDIDATES))[:TEXT_LIMIT]

    async def text_rerank_candidates(
        self, vector: list[float], query: str
    ) -> tuple[list[models.ScoredPoint], list[int] | None]:
        """Keep the existing confident-quote route; otherwise rerank diverse film passages."""
        try:
            result = await self._read(
                lambda: self.client.query_points_groups(
                    collection_name="text",
                    query=vector,
                    group_by="movie_id",
                    limit=max(self.settings.top_k, self.settings.text_rerank_candidates),
                    group_size=self.settings.text_rerank_fragments,
                    score_threshold=self.settings.threshold("text"),
                    with_payload=True,
                    with_vectors=self.settings.text_rerank_documents_path is not None,
                )
            )
        except Exception as exc:
            raise MlError(503, "QDRANT_UNAVAILABLE", "Qdrant search failed") from exc
        best = [group.hits[0] for group in result.groups if group.hits][: self.settings.top_k]
        text = {}
        for point in best:
            mid = (point.payload or {}).get("movie_id")
            if type(mid) is not int:
                raise RuntimeError("Qdrant point has invalid movie_id")
            text[mid] = max(text.get(mid, point.score), point.score)
        gate = max(text.values(), default=-1.0)
        threshold = self.settings.threshold("text")
        if threshold is not None:
            gate = max(gate, threshold)
        lines = await self._query(SPEECH_COLLECTION, vector, SPEECH_CANDIDATES)
        quoted = quote_scores(lines, query, gate, SPEECH_CANDIDATES)
        if quoted:
            return [], text_ranking(text, quoted)[:TEXT_LIMIT]
        points = [
            hit
            for group in result.groups[: self.settings.text_rerank_candidates]
            for hit in group.hits
        ]
        return points, None

    async def search_audio(self, query: AudioQuery) -> list[int]:
        """CLAP and dialogue scores added per film, see audio_ranking."""
        windows = [
            (offset, await self._query("audio", vector, TEMPORAL_CANDIDATES))
            for offset, vector in zip(query.offsets, query.vectors, strict=True)
        ]
        clap = {
            movie_id: score / len(windows)
            for movie_id, score in temporal_scores(windows, TEMPORAL_TOLERANCE_SEC["audio"]).items()
        }
        speech: dict[int, float] = {}
        if query.speech_vector is not None:
            hits = await self._query(SPEECH_COLLECTION, query.speech_vector, SPEECH_CANDIDATES)
            speech = speech_scores(hits, query.transcript)
        return audio_ranking(clap, speech)[:1]

    async def _query(
        self, modality: str, vector: list[float], limit: int
    ) -> list[models.ScoredPoint]:
        # Dialogue lines have no similarity threshold: speech_scores filters them by shared words.
        threshold = self.settings.threshold(modality) if modality in DIMENSIONS else None
        try:
            result = await self._read(
                lambda: self.client.query_points(
                    collection_name=modality,
                    query=vector,
                    limit=limit,
                    score_threshold=threshold,
                    with_payload=True,
                    with_vectors=False,
                )
            )
        except Exception as exc:
            raise MlError(503, "QDRANT_UNAVAILABLE", "Qdrant search failed") from exc
        return result.points

    async def _query_films(
        self, modality: str, vector: list[float], limit: int
    ) -> list[models.ScoredPoint]:
        """The best point of each of the `limit` nearest films. A film has many text points (plot
        chunks): plain nearest points could all be one film's and leave fewer films than asked."""
        try:
            result = await self._read(
                lambda: self.client.query_points_groups(
                    collection_name=modality,
                    query=vector,
                    group_by="movie_id",
                    limit=limit,
                    group_size=1,
                    score_threshold=self.settings.threshold(modality),
                    with_payload=True,
                    with_vectors=False,
                )
            )
        except Exception as exc:
            raise MlError(503, "QDRANT_UNAVAILABLE", "Qdrant search failed") from exc
        return [group.hits[0] for group in result.groups if group.hits]

    @staticmethod
    async def _read(request):
        """One reconnect after a dropped HTTP read. Never retry auth/schema errors or timeouts."""
        for attempt in range(2):
            try:
                return await request()
            except (ResponseHandlingException, httpx.TransportError) as error:
                source = error.source if isinstance(error, ResponseHandlingException) else error
                if attempt or not isinstance(source, (httpx.RemoteProtocolError, httpx.ReadError)):
                    raise
                await asyncio.sleep(0.05)

    async def close(self) -> None:
        await self.client.close()
