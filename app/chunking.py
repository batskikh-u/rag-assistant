import re
from dataclasses import dataclass

from .pdf_extract import PageText


@dataclass
class Chunk:
    text: str
    page: int       # страница PDF, с которой взят фрагмент
    index: int      # порядковый номер фрагмента внутри материала
    section: str    # ближайший заголовок выше по тексту


_HEADING = re.compile(r'^(#{1,4})\s+(.*)$')


def _split_blocks(text: str) -> list[str]:
    # Режем на абзацы по пустым строкам, но блок $$...$$ никогда не разрываем.
    blocks = []
    open_block = None
    for part in re.split(r'\n\s*\n', text):
        part = part.strip()
        if not part:
            continue
        if open_block is not None:
            open_block += '\n\n' + part
            if open_block.count('$$') % 2 == 0:
                blocks.append(open_block)
                open_block = None
        elif part.count('$$') % 2 == 1:
            open_block = part
        else:
            blocks.append(part)
    if open_block is not None:
        blocks.append(open_block)
    return blocks


def _split_long(block: str, max_chars: int) -> list[str]:
    # Слишком длинный абзац режем по предложениям. Формулы не трогаем.
    if len(block) <= max_chars or block.lstrip().startswith('$$'):
        return [block]
    pieces, current = [], ''
    for sentence in re.split(r'(?<=[.!?])\s+', block):
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = (current + ' ' + sentence).strip()
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, size: int) -> str:
    # Хвост предыдущего фрагмента для перекрытия; начинаем с границы слова.
    if size <= 0 or len(text) <= size:
        return ''
    tail = text[-size:]
    space = tail.find(' ')
    if space != -1:
        tail = tail[space + 1:]
    if tail.count('$') % 2 == 1:  # не оставляем «половину» формулы
        return ''
    return tail


def chunk_pages(pages: list[PageText], max_chars: int = 1000,
                overlap: int = 150, min_chars: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = ''       # последний встреченный заголовок
    for page in pages:
        buf = ''
        buf_section = section
        for block in _split_blocks(page.text):
            first_line = block.split('\n', 1)[0]
            heading = _HEADING.match(first_line)
            if heading:
                section = heading.group(2).strip()
            for piece in _split_long(block, max_chars):
                if buf and len(buf) + len(piece) + 2 > max_chars:
                    chunks.append(Chunk(buf, page.page, len(chunks), buf_section))
                    carry = _tail(buf, overlap)
                    buf = (carry + '\n\n' + piece) if carry else piece
                    buf_section = section
                else:
                    if not buf:
                        buf_section = section
                    buf = (buf + '\n\n' + piece) if buf else piece
        # хвост страницы; совсем короткие обрывки (номера страниц и т.п.) отбрасываем
        if len(buf.strip()) >= min_chars:
            chunks.append(Chunk(buf.strip(), page.page, len(chunks), buf_section))
    return chunks