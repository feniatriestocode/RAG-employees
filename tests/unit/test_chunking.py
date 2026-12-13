import pytest

from rag.ingestion.chunking import chunk_section, embedding_text, split_sentences
from rag.models import Paragraph, Section


def _sentence(i: int, words: int = 10) -> str:
    return f"Rule {i} " + " ".join(["word"] * (words - 3)) + " applies."


def test_sentence_split_reassembles_sentence_across_page_break():
    section = Section(
        1,
        "Refunds",
        (
            Paragraph("Refunds take 7 days. A receipt is", 1),
            Paragraph("required for every refund. Managers approve.", 2),
        ),
    )
    sentences = split_sentences(section)
    assert [s.text for s in sentences] == [
        "Refunds take 7 days.",
        "A receipt is required for every refund.",
        "Managers approve.",
    ]
    assert (sentences[1].page_start, sentences[1].page_end) == (1, 2)


def test_chunks_respect_size_overlap_and_ids():
    text = " ".join(_sentence(i) for i in range(30))  # 30 sentences x 10 words
    section = Section(3, "Communication", (Paragraph(text, 2),))
    chunks = chunk_section(section, "v1", target_words=50, max_words=80, overlap_sentences=1)

    assert len(chunks) > 1
    assert all(c.word_count <= 80 for c in chunks)
    assert [c.chunk_id for c in chunks][:2] == ["v1:s3:c0", "v1:s3:c1"]
    assert all(c.section_title == "Communication" and c.page_start == 2 for c in chunks)
    # one-sentence overlap between consecutive chunks
    last_of_first = chunks[0].text.split(". ")[-1]
    assert chunks[1].text.startswith(last_of_first.rstrip("."))
    # every sentence is covered
    joined = " ".join(c.text for c in chunks)
    assert all(f"Rule {i} " in joined for i in range(30))


def test_short_section_is_single_chunk():
    section = Section(None, "Introduction", (Paragraph("Only one short sentence.", 1),))
    (chunk,) = chunk_section(section, "v1")
    assert chunk.chunk_id == "v1:s0:c0"
    assert chunk.text == "Only one short sentence."


def test_empty_section_has_no_chunks():
    assert chunk_section(Section(1, "Empty", ()), "v1") == []


def test_invalid_sizes():
    with pytest.raises(ValueError):
        chunk_section(Section(1, "x", (Paragraph("a.", 1),)), "v", target_words=100, max_words=50)


def test_embedding_text_has_context():
    (chunk,) = chunk_section(Section(1, "Refund Policy", (Paragraph("Text.", 1),)), "v")
    assert embedding_text(chunk, "Guidelines - 2020").startswith(
        "Guidelines - 2020 | Refund Policy"
    )
