"""Section-aware chunking.

Chunks never cross a section boundary, so every chunk can be cited as
"<document>, §<n> <section title>, p. <page>". Within a section, text is split
on sentence boundaries into windows of ~`target_words`, with a small sentence
overlap so that a rule split across two chunks is still retrievable.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from rag.models import Chunk, Section

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class _Sentence:
    text: str
    page_start: int
    page_end: int

    @property
    def words(self) -> int:
        return len(self.text.split())


def split_sentences(section: Section) -> list[_Sentence]:
    """Split a section into sentences, keeping the page range of each sentence.

    Paragraphs are concatenated first, so a sentence broken across a page break is
    reassembled and spans both pages.
    """
    text_parts: list[str] = []
    starts: list[int] = []  # char offset where each paragraph begins
    pages: list[int] = []
    offset = 0
    for para in section.paragraphs:
        starts.append(offset)
        pages.append(para.page)
        text_parts.append(para.text)
        offset += len(para.text) + 1
    full = " ".join(text_parts)

    def page_at(pos: int) -> int:
        return pages[max(0, bisect.bisect_right(starts, pos) - 1)]

    sentences: list[_Sentence] = []
    pos = 0
    for match in [*_SENTENCE_END.finditer(full), None]:
        end = match.start() + len(match.group(0).rstrip()) if match else len(full)
        raw = full[pos:end].strip()
        if raw:
            sentences.append(_Sentence(raw, page_at(pos), page_at(max(pos, end - 1))))
        pos = match.end() if match else len(full)
    return sentences


def chunk_section(
    section: Section,
    version_id: str,
    *,
    target_words: int = 160,
    max_words: int = 240,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Split one section into overlapping, sentence-aligned chunks."""
    if target_words > max_words:
        raise ValueError("target_words must be <= max_words")
    sentences = split_sentences(section)
    if not sentences:
        return []

    windows: list[list[_Sentence]] = []
    i = 0
    while i < len(sentences):
        window = [sentences[i]]
        words = sentences[i].words
        j = i + 1
        while (
            j < len(sentences) and words < target_words and words + sentences[j].words <= max_words
        ):
            window.append(sentences[j])
            words += sentences[j].words
            j += 1
        windows.append(window)
        if j >= len(sentences):
            break
        # Step forward, re-including the last `overlap_sentences` sentences (always progress).
        i = max(i + 1, j - overlap_sentences)

    # Merge a tiny trailing window into its predecessor to avoid near-duplicate stubs.
    if len(windows) > 1 and sum(s.words for s in windows[-1]) < target_words // 3:
        tail = [s for s in windows.pop() if s not in windows[-1]]
        windows[-1].extend(tail)

    section_key = section.number if section.number is not None else 0
    chunks: list[Chunk] = []
    for ordinal, window in enumerate(windows):
        chunks.append(
            Chunk(
                chunk_id=f"{version_id}:s{section_key}:c{ordinal}",
                version_id=version_id,
                section_number=section.number,
                section_title=section.title,
                ordinal=ordinal,
                page_start=window[0].page_start,
                page_end=window[-1].page_end,
                text=" ".join(s.text for s in window),
            )
        )
    return chunks


def embedding_text(chunk: Chunk, document_title: str) -> str:
    """Text that is embedded for a chunk: the chunk prefixed with its document/section context."""
    return f"{document_title} | {chunk.section_title}\n{chunk.text}"
