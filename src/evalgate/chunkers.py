"""Chunking strategies for RAG document indexing."""

from __future__ import annotations

import re
from collections.abc import Iterable

from evalgate.schemas import Chunk, ChunkerConfig, Document

_TOKEN_SPLIT = re.compile(r"\S+")
_HEADING_PATTERN = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


def _estimate_tokens(text: str) -> int:
    return max(1, len(_TOKEN_SPLIT.findall(text))) if text.strip() else 0


def _word_windows(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int, str]]:
    """Slice text into overlapping word windows while preserving character spans."""
    matches = list(_TOKEN_SPLIT.finditer(text))
    if not matches:
        return []

    step = max(1, chunk_size - overlap)
    windows: list[tuple[int, int, str]] = []
    idx = 0
    while idx < len(matches):
        end_idx = min(len(matches), idx + chunk_size)
        start_char = matches[idx].start()
        end_char = matches[end_idx - 1].end()
        windows.append((start_char, end_char, text[start_char:end_char]))
        if end_idx >= len(matches):
            break
        idx += step
    return windows


def _chunk_fixed(doc: Document, chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i, (start, end, body) in enumerate(_word_windows(doc.text, chunk_size, overlap)):
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::fixed::{i:03d}",
                doc_id=doc.doc_id,
                heading=doc.title,
                text=body.strip(),
                start_char=start,
                end_char=end,
                token_estimate=_estimate_tokens(body),
            )
        )
    return chunks


def _split_paragraphs(text: str) -> list[tuple[int, int, str]]:
    paragraphs: list[tuple[int, int, str]] = []
    cursor = 0
    for match in re.finditer(r"\n\s*\n", text):
        segment = text[cursor : match.start()]
        if segment.strip():
            paragraphs.append((cursor, match.start(), segment.strip()))
        cursor = match.end()
    tail = text[cursor:]
    if tail.strip():
        paragraphs.append((cursor, len(text), tail.strip()))
    return paragraphs


def _chunk_recursive(doc: Document, chunk_size: int, overlap: int) -> list[Chunk]:
    """Pack paragraphs greedily up to chunk_size words; window oversized paragraphs."""
    paragraphs = _split_paragraphs(doc.text)
    if not paragraphs:
        return []

    packed: list[tuple[int, int, str]] = []
    buf_texts: list[str] = []
    buf_start = 0
    buf_end = 0
    buf_tokens = 0

    def flush() -> None:
        nonlocal buf_texts, buf_tokens
        if buf_texts:
            joined = "\n\n".join(buf_texts)
            packed.append((buf_start, buf_end, joined))
            buf_texts = []
            buf_tokens = 0

    for p_start, p_end, p_text in paragraphs:
        p_tokens = _estimate_tokens(p_text)
        if p_tokens > chunk_size:
            flush()
            for w_start, w_end, w_text in _word_windows(p_text, chunk_size, overlap):
                packed.append((p_start + w_start, p_start + w_end, w_text))
            continue

        if buf_texts and buf_tokens + p_tokens > chunk_size:
            flush()

        if not buf_texts:
            buf_start = p_start
        buf_texts.append(p_text)
        buf_end = p_end
        buf_tokens += p_tokens

    flush()

    return [
        Chunk(
            chunk_id=f"{doc.doc_id}::rec::{i:03d}",
            doc_id=doc.doc_id,
            heading=doc.title,
            text=body.strip(),
            start_char=start,
            end_char=end,
            token_estimate=_estimate_tokens(body),
        )
        for i, (start, end, body) in enumerate(packed)
    ]


def _split_sections(doc: Document) -> list[tuple[str, int, int, str]]:
    """Split markdown document on heading lines while tracking current section path."""
    lines = doc.text.splitlines(keepends=True)
    sections: list[tuple[str, int, int, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    section_start = 0
    offset = 0
    active_heading = doc.title

    def flush(end_offset: int) -> None:
        nonlocal buf
        raw = "".join(buf).strip()
        if raw:
            sections.append((active_heading, section_start, end_offset, raw))
        buf = []

    for line in lines:
        match = _HEADING_PATTERN.match(line.rstrip("\r\n"))
        if match:
            flush(offset)
            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            active_heading = " > ".join(item[1] for item in heading_stack)
            section_start = offset
        else:
            buf.append(line)
        offset += len(line)

    flush(len(doc.text))
    return sections


def _chunk_heading(doc: Document, chunk_size: int, overlap: int) -> list[Chunk]:
    """Keep markdown sections coherent and prefix each chunk with its heading breadcrumb."""
    sections = _split_sections(doc)
    if not sections:
        return _chunk_fixed(doc, chunk_size, overlap)

    chunks: list[Chunk] = []
    counter = 0
    for heading, s_start, s_end, body in sections:
        # Ignore lone document titles with no body
        if not body.strip():
            continue
        prefixed = f"{heading}\n{body}"
        if _estimate_tokens(body) <= chunk_size:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::hdr::{counter:03d}",
                    doc_id=doc.doc_id,
                    heading=heading,
                    text=prefixed,
                    start_char=s_start,
                    end_char=s_end,
                    token_estimate=_estimate_tokens(prefixed),
                )
            )
            counter += 1
        else:
            for w_start, w_end, w_text in _word_windows(body, chunk_size, overlap):
                sub_text = f"{heading}\n{w_text.strip()}"
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}::hdr::{counter:03d}",
                        doc_id=doc.doc_id,
                        heading=heading,
                        text=sub_text,
                        start_char=s_start + w_start,
                        end_char=s_start + w_end,
                        token_estimate=_estimate_tokens(sub_text),
                    )
                )
                counter += 1
    return chunks


def chunk_documents(documents: Iterable[Document], config: ChunkerConfig) -> list[Chunk]:
    """Chunk an iterable of documents according to ChunkerConfig."""
    chunks: list[Chunk] = []
    for doc in documents:
        if config.kind == "fixed":
            chunks.extend(_chunk_fixed(doc, config.chunk_size, config.overlap))
        elif config.kind == "recursive":
            chunks.extend(_chunk_recursive(doc, config.chunk_size, config.overlap))
        elif config.kind == "heading":
            chunks.extend(_chunk_heading(doc, config.chunk_size, config.overlap))
        else:
            raise ValueError(f"Unsupported chunker kind: {config.kind}")
    return chunks
