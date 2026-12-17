import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_extract import extract_pages, looks_like_scan  # noqa: E402

if len(sys.argv) != 3 or sys.argv[2] not in ('pymupdf', 'marker'):
    print('Использование: python scripts/extract_test.py <файл.pdf> <pymupdf|marker>')
    sys.exit(1)

pdf_path = Path(sys.argv[1])
extractor = sys.argv[2]
out_dir = Path('out')
out_dir.mkdir(exist_ok=True)

started = time.perf_counter()
pages = extract_pages(str(pdf_path), extractor)
elapsed = time.perf_counter() - started

stem = f'{pdf_path.stem}.{extractor}'
(out_dir / f'{stem}.json').write_text(
    json.dumps([{'page': p.page, 'text': p.text} for p in pages], ensure_ascii=False, indent=1),
    encoding='utf-8')
(out_dir / f'{stem}.md').write_text(
    '\n\n'.join(f'<!-- page {p.page} -->\n\n{p.text}' for p in pages),
    encoding='utf-8')

total_chars = sum(len(p.text) for p in pages)
formulas = sum(p.text.count('$') for p in pages) // 2
print(f'Файл: {pdf_path.name}, экстрактор: {extractor}')
print(f'Время: {elapsed:.1f} с, страниц: {len(pages)}, символов: {total_chars}')
print(f'Примерно формул в формате $...$: {formulas}')
if looks_like_scan(pages):
    print('ВНИМАНИЕ: текста почти нет, похоже на скан.')
print(f'Результат: out/{stem}.md (открой и сравни с PDF)')