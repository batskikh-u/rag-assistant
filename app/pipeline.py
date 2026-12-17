import logging
import threading
import time

from . import vector_store
from .chunking import chunk_pages
from .config import get_settings
from .embendings import embed_passages, embed_query
from .pdf_extract import extract_pages
from .schemas import IndexStatus, Mode, QueryResponse, QuerySource

log = logging.getLogger('rag')

NOT_FOUND_PREFIX = 'В материалах кафедры этого нет'

_status: dict[int, IndexStatus] = {}
_index_lock = threading.Lock() 


def get_status(material_id: int) -> IndexStatus:
    return _status.get(material_id, IndexStatus(material_id=material_id, status='unknown'))


def mark_queued(material_id: int) -> IndexStatus:
    _status[material_id] = IndexStatus(material_id=material_id, status='queued')
    return _status[material_id]


def forget(material_id: int) -> None:
    _status.pop(material_id, None)


def index_material(material_id: int, title: str, file_path: str) -> None:
    s = get_settings()
    with _index_lock:
        _status[material_id] = IndexStatus(material_id=material_id, status='processing')
        started = time.perf_counter()
        try:
            pages = extract_pages(file_path, s.extractor)
            chunks = chunk_pages(pages, s.chunk_max_chars, s.chunk_overlap_chars)
            if not chunks:
                raise ValueError('Из файла не удалось извлечь текст (возможно, это скан без текстового слоя).')
            vectors = embed_passages([c.text for c in chunks])
            vector_store.ensure_collection()
            vector_store.delete_material(material_id)
            vector_store.upsert_chunks(material_id, title, chunks, vectors)
            _status[material_id] = IndexStatus(material_id=material_id, status='done', chunks=len(chunks))
            log.info('Материал %s проиндексирован: %s фрагментов за %.1f с',
                     material_id, len(chunks), time.perf_counter() - started)
        except Exception as exc:
            log.exception('Ошибка индексации материала %s', material_id)
            _status[material_id] = IndexStatus(material_id=material_id, status='error', error=str(exc))


def retrieve(question: str, top_k: int | None = None) -> list[dict]:
    s = get_settings()
    return vector_store.search(embed_query(question), top_k or s.top_k)


def _select_context(hits: list[dict]) -> list[dict]:
    s = get_settings()
    chosen, total = [], 0
    for hit in hits:
        if chosen and total + len(hit['text']) > s.max_context_chars:
            break
        chosen.append(hit)
        total += len(hit['text'])
    return chosen


def _fragments_text(hits: list[dict]) -> str:
    parts = ['Найденные фрагменты материалов кафедры:']
    for hit in hits:
        material_id = hit['material_id']
        page = hit['page']
        text = hit['text']
        parts.append(f'**Материал {material_id}, стр. {page}**\n\n{text}')
    return '\n\n---\n\n'.join(parts)


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def answer_question(question: str, mode: Mode) -> QueryResponse:
    s = get_settings()
    started = time.perf_counter()

    hits = retrieve(question)
    relevant = _select_context([h for h in hits if h['score'] >= s.score_threshold])
    if not relevant:
        log.info('Ничего релевантного не найдено (%d мс)', _ms(started))
        return QueryResponse(answer=None, sources=[])

    answer, llm_used = _fragments_text(relevant), False
    if s.llm_enabled:
        try:
            from . import llm
            answer, llm_used = llm.generate(question, relevant, mode), True
        except Exception:
            log.exception('LLM недоступна, возвращаю фрагменты без генерации')

    if llm_used and answer.strip().startswith(NOT_FOUND_PREFIX):
        log.info('LLM ответила «в материалах этого нет» (%d мс)', _ms(started))
        return QueryResponse(answer=None, sources=[])

    log.info('Ответ за %d мс, LLM: %s, фрагментов: %d', _ms(started), llm_used, len(relevant))
    return QueryResponse(
        answer=answer,
        sources=[QuerySource(material_id=h['material_id'], page=h['page'], fragment=h['text'])
                 for h in relevant],
    )