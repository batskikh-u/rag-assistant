import logging
import re
from dataclasses import dataclass
from pathlib import Path

import fitz  # это PyMuPDF

log = logging.getLogger('rag')


@dataclass
class PageText:
    page: int  # порядковый номер страницы PDF, начиная с 1
    text: str


# ---------- вариант 1: PyMuPDF (быстро, формулы не распознаёт) ----------
def extract_pymupdf(path: str) -> list[PageText]:
    pages = []
    with fitz.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            pages.append(PageText(number, page.get_text('text').strip()))
    return pages


# ---------- вариант 2: Marker (медленнее, формулы в LaTeX) ----------
_converter = None


def _get_marker_converter():
    # Модели Marker тяжёлые, поэтому создаём конвертер один раз и переиспользуем.
    global _converter
    if _converter is None:
        from marker.config.parser import ConfigParser
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict

        config = ConfigParser({'output_format': 'markdown', 'paginate_output': True})
        _converter = PdfConverter(
            config=config.generate_config_dict(),
            artifact_dict=create_model_dict(),
            processor_list=config.get_processors(),
            renderer=config.get_renderer(),
            llm_service=config.get_llm_service(),
        )
    return _converter


# При paginate_output Marker вставляет между страницами строку вида {0}------...
_PAGE_SEPARATOR = re.compile(r'\n*\{(\d+)\}-{10,}\n*')


def normalize_math(text: str) -> str:
    # <math display=block>...</math> -> $$...$$
    text = re.sub(r'<math[^>]*display=[^>]*block[^>]*>(.*?)</math>',
                  lambda m: '\n$$\n' + m.group(1).strip() + '\n$$\n', text, flags=re.S)
    # <math>...</math> -> $...$
    text = re.sub(r'<math[^>]*>(.*?)</math>',
                  lambda m: '$' + m.group(1).strip() + '$', text, flags=re.S)
    # \[...\] -> $$...$$   и   \(...\) -> $...$
    text = re.sub(r'\\\[(.+?)\\\]',
                  lambda m: '\n$$\n' + m.group(1).strip() + '\n$$\n', text, flags=re.S)
    text = re.sub(r'\\\((.+?)\\\)',
                  lambda m: '$' + m.group(1).strip() + '$', text, flags=re.S)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def extract_marker(path: str) -> list[PageText]:
    from marker.output import text_from_rendered

    rendered = _get_marker_converter()(path)
    markdown, _, _ = text_from_rendered(rendered)
    parts = _PAGE_SEPARATOR.split(markdown)
    # parts = [текст до первого разделителя, номер, текст, номер, текст, ...]
    if len(parts) < 3:
        raise RuntimeError('Marker не вернул разделители страниц. Открой out/*.md и проверь формат (раздел 3.6).')
    pages = []
    if parts[0].strip():
        pages.append(PageText(1, normalize_math(parts[0])))
    for i in range(1, len(parts), 2):
        pages.append(PageText(int(parts[i]) + 1, normalize_math(parts[i + 1])))
    with fitz.open(path) as doc:
        if len(doc) != len(pages):
            log.warning('Страниц в PDF: %s, а в выводе Marker: %s. Проверь нумерацию!', len(doc), len(pages))
    return pages


# ---------- вариант 3: готовый Markdown (план Б) ----------
_MD_PAGE = re.compile(r'<!--\s*page\s+(\d+)\s*-->')


def extract_markdown(path: str) -> list[PageText]:
    text = Path(path).read_text(encoding='utf-8')
    parts = _MD_PAGE.split(text)
    if len(parts) == 1:  # маркеров страниц нет, считаем всё первой страницей
        return [PageText(1, text.strip())]
    return [PageText(int(parts[i]), parts[i + 1].strip()) for i in range(1, len(parts), 2)]


def looks_like_scan(pages: list[PageText], min_chars_per_page: int = 50) -> bool:
    if not pages:
        return True
    return sum(len(p.text) for p in pages) / len(pages) < min_chars_per_page


def extract_pages(path: str, extractor: str = 'marker') -> list[PageText]:
    if path.lower().endswith('.md'):
        return extract_markdown(path)
    if extractor == 'pymupdf':
        return extract_pymupdf(path)
    if extractor == 'marker':
        return extract_marker(path)
    raise ValueError(f'Неизвестный экстрактор: {extractor}')