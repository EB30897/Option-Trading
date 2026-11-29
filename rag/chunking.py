"""
Structure-aware chunking.

Filings are not random text: a 10-K is Parts and Items ("Item 1A. Risk Factors"), and
an 8-K is numbered items ("Item 2.02 Results of Operations"). Chunks never cross a
section boundary, and each chunk carries a header like

    AAPL 10-K filed 2026-11-03 > Part I > Item 1A. Risk Factors

which is indexed and embedded with the text. A passage that just says "the Company
may be adversely affected..." is otherwise unretrievable for "Apple risk factors".

Within a section, paragraphs are packed up to ``max_words``. Over-long paragraphs are
split on sentence boundaries, and the last short paragraph of a chunk is repeated at
the start of the next (overlap), so an answer straddling two chunks isn't lost.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

_DROP_BLOCKS = re.compile(r"(?is)<(script|style|ix:header|head)\b.*?</\1>|<div[^>]*display:\s*none[^>]*>.*?</div>")
_BLOCK_END = re.compile(r"(?i)<(br|/p|/div|/tr|/h[1-6]|/li|/table|/title)\b[^>]*>")
_CELL_END = re.compile(r"(?i)</t[dh]>")
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"[ \t\xa0​]+")

_PART = re.compile(r"(?i)^part\s+([ivx]+)\b\.?\s*(.*)$")
_ITEM_10K = re.compile(r"(?i)^item\s+(\d{1,2}[a-c]?)\s*\.?\s*(.*)$")
_ITEM_8K = re.compile(r"(?i)^item\s+(\d\.\d{2})\s*\.?\s*(.*)$")
_MD_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


def _is_subheading(line: str, nxt: str | None) -> bool:
    """Short title-like line followed by a real paragraph (e.g. 'Liquidity Risk Management')."""
    words = line.split()
    if not (1 <= len(words) <= 10) or len(line) > 80 or line[-1] in ".;:,|" or "|" in line:
        return False
    if not line[0].isupper() or sum(ch.isdigit() for ch in line) > len(line) / 4:
        return False
    return nxt is not None and len(nxt.split()) >= 25


@dataclass(frozen=True)
class Section:
    path: str
    paragraphs: list[str]

    @property
    def words(self) -> int:
        return sum(len(p.split()) for p in self.paragraphs)


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    section: str
    header: str
    text: str

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    def for_index(self) -> str:
        return f"{self.header}\n{self.text}"


def html_to_lines(raw: str) -> list[str]:
    s = _DROP_BLOCKS.sub(" ", raw)
    s = _CELL_END.sub(" | ", s)
    s = _BLOCK_END.sub("\n", s)
    s = html.unescape(_TAG.sub(" ", s))
    lines = []
    for line in s.split("\n"):
        line = _SPACE.sub(" ", line).strip(" |")
        if line and not re.fullmatch(r"[\d\s|.,$%()\-–—]*", line):  # drop page numbers / pure-number rows
            lines.append(line)
        elif line and len(line) > 20:
            lines.append(line)  # keep numeric table rows of substance
    return lines


def split_sections(lines: list[str], form: str = "", min_words: int = 15, markdown: bool = False) -> list[Section]:
    """Group lines into sections by Part/Item (filings) or, for Markdown documents, # headings."""
    is_8k = form.upper().startswith("8-K")
    part = ""
    current = "Preamble"
    subhead = ""
    buf: list[str] = []
    sections: list[Section] = []

    def flush() -> None:
        if buf:
            sections.append(Section(f"{current} > {subhead}" if subhead else current, list(buf)))
            buf.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        m_part = _PART.match(line) if len(line) < 80 else None
        m_item = (_ITEM_8K if is_8k else _ITEM_10K).match(line) if len(line) < 160 else None
        m_md = _MD_HEADING.match(line) if markdown else None  # HTML table rows can start with "#"
        if m_part:
            flush()
            part = f"Part {m_part.group(1).upper()}"
            current, subhead = part, ""
        elif m_item:
            flush()
            subhead = ""
            title = m_item.group(2).replace("|", " ").strip(" .:-–—")
            title = _SPACE.sub(" ", title)
            if not title and i + 1 < len(lines) and len(lines[i + 1]) < 120:
                title = lines[i + 1].replace("|", " ").strip(" .:-–—")  # heading split across two lines
                i += 1
            name = f"Item {m_item.group(1).upper()}" + (f". {title}" if title else "")
            current = f"{part} > {name}" if part and not is_8k else name
        elif m_md:
            flush()
            current, subhead = m_md.group(2).strip(), ""
        elif not markdown and _is_subheading(line, lines[i + 1] if i + 1 < len(lines) else None):
            flush()
            subhead = line.strip()
        else:
            buf.append(line)
        i += 1
    flush()
    # Table-of-contents entries produce near-empty sections; merge duplicates by path.
    merged: dict[str, list[str]] = {}
    for s in sections:
        merged.setdefault(s.path, []).extend(s.paragraphs)
    return [Section(p, paras) for p, paras in merged.items() if sum(len(x.split()) for x in paras) >= min_words]


def _split_long(paragraph: str, max_words: int) -> list[str]:
    if len(paragraph.split()) <= max_words:
        return [paragraph]
    out: list[str] = []
    cur: list[str] = []
    for sent in _SENTENCE.split(paragraph):
        if cur and len(" ".join(cur + [sent]).split()) > max_words:
            out.append(" ".join(cur))
            cur = []
        cur.append(sent)
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_sections(sections: list[Section], doc_header: str, max_words: int = 280, overlap_max_words: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in sections:
        header = f"{doc_header} > {sec.path}"
        paras = [p for para in sec.paragraphs for p in _split_long(para, max_words)]
        cur: list[str] = []
        for p in paras:
            if cur and len(" ".join(cur + [p]).split()) > max_words:
                chunks.append(Chunk(len(chunks), sec.path, header, "\n".join(cur)))
                tail = cur[-1]
                cur = [tail] if len(tail.split()) <= overlap_max_words else []
            cur.append(p)
        if cur:
            chunks.append(Chunk(len(chunks), sec.path, header, "\n".join(cur)))
    return chunks


def chunk_document(raw: str, doc_header: str, form: str = "", is_html: bool = True, max_words: int = 280) -> list[Chunk]:
    lines = html_to_lines(raw) if is_html else [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return chunk_sections(split_sections(lines, form, markdown=not is_html), doc_header, max_words)
