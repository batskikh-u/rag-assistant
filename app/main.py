import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile

from . import pipeline, vector_store
from .config import get_settings
from .embendings import get_model
from .schemas import Hit, IndexStatus, QueryRequest, QueryResponse, SearchRequest

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')


@asynccontextmanager
async def lifespan(app: FastAPI):
    vector_store.ensure_collection()
    get_model()
    yield


app = FastAPI(title='RAG-сервис кафедры', version='0.2.0', lifespan=lifespan)


@app.get('/health')
def health():
    s = get_settings()
    ollama_ok = None
    if s.llm_enabled:
        try:
            httpx.get(f'{s.ollama_url}/api/tags', timeout=3).raise_for_status()
            ollama_ok = True
        except Exception:
            ollama_ok = False
    return {'status': 'ok', 'llm_enabled': s.llm_enabled, 'ollama_ok': ollama_ok, 'extractor': s.extractor}


@app.post('/ingest', response_model=IndexStatus, status_code=202)
def ingest(background: BackgroundTasks,
           material_id: int = Form(...),
           file: UploadFile = File(...),
           title: str = Form('')):
    if not (file.filename or '').lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail='Нужен PDF-файл')
    pdf_dir = Path(get_settings().pdf_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    path = pdf_dir / f'{material_id}.pdf' 
    with path.open('wb') as out:
        shutil.copyfileobj(file.file, out)
    status = pipeline.mark_queued(material_id)
    background.add_task(pipeline.index_material, material_id,
                        title or f'Материал {material_id}', str(path))
    return status


@app.get('/ingest/{material_id}', response_model=IndexStatus)
def ingest_status(material_id: int):
    return pipeline.get_status(material_id)


@app.delete('/ingest/{material_id}')
def ingest_delete(material_id: int):
    vector_store.delete_material(material_id)
    pipeline.forget(material_id)
    (Path(get_settings().pdf_dir) / f'{material_id}.pdf').unlink(missing_ok=True)
    return {'material_id': material_id, 'deleted': True}



@app.post('/search', response_model=list[Hit])
def search(req: SearchRequest):
    threshold = get_settings().score_threshold
    hits = pipeline.retrieve(req.question, req.top_k)
    return [
        Hit(score=round(h['score'], 4), material_id=h['material_id'], title=h['title'],
            page=h['page'], section=h['section'], text=h['text'],
            above_threshold=h['score'] >= threshold)
        for h in hits
    ]


@app.post('/query', response_model=QueryResponse)
def query(req: QueryRequest):
    return pipeline.answer_question(req.question, req.mode)