import json
import os
import sys
from pathlib import Path

os.environ.setdefault('QDRANT_PATH', './qdrant_local')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import vector_store  # noqa: E402
from app.chunking import chunk_pages  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.embendings import embed_passages, embed_query  # noqa: E402
from app.pdf_extract import PageText  # noqa: E402

if len(sys.argv) != 4:
    print('Использование: python scripts/search_test.py out/<имя>.json <название> <material_id>')
    sys.exit(1)

json_path, title, material_id = sys.argv[1], sys.argv[2], int(sys.argv[3])
settings = get_settings()
raw = json.loads(Path(json_path).read_text(encoding='utf-8'))
pages = [PageText(item['page'], item['text']) for item in raw]
chunks = chunk_pages(pages, settings.chunk_max_chars, settings.chunk_overlap_chars)

print(f'Фрагментов: {len(chunks)}. Считаю эмбеддинги...')
vectors = embed_passages([c.text for c in chunks])
vector_store.ensure_collection()
vector_store.delete_material(material_id)
vector_store.upsert_chunks(material_id, title, chunks, vectors)
print('Готово. Вводи вопросы (пустая строка — выход).')

while True:
    question = input('\nВопрос> ').strip()
    if not question:
        break
    for rank, hit in enumerate(vector_store.search(embed_query(question), top_k=5), start=1):
        score = hit['score']
        page = hit['page']
        preview = hit['text'][:200].replace('\n', ' ')
        print(f'{rank}. score={score:.3f} стр.{page}  {preview}')