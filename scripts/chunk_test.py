import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chunking import chunk_pages  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.pdf_extract import PageText  # noqa: E402

if len(sys.argv) != 2:
    print('Использование: python scripts/chunk_test.py out/<имя>.json')
    sys.exit(1)

settings = get_settings()
raw = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
pages = [PageText(item['page'], item['text']) for item in raw]
chunks = chunk_pages(pages, settings.chank_max_chars, settings.chunk_overlap_chars)

lengths = [len(c.text) for c in chunks]
print(f'Фрагментов: {len(chunks)}; длина: min={min(lengths)}, '
      f'средняя={sum(lengths) // len(lengths)}, max={max(lengths)}')
broken = [c for c in chunks if c.text.count('$') % 2 == 1]
print(f'Фрагментов с нечётным числом знаков $ (возможная разорванная формула): {len(broken)}')
for c in chunks[:5]:
    print('-' * 70)
    print(f'#{c.index}, стр. {c.page}, раздел: {c.section!r}')
    print(c.text)