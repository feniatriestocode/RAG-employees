from rag.agent.verification import check_draft, normalize, quote_in_text
from rag.generation.schemas import AnswerPoint, DraftAnswer

TEXT = "Refunds are permitted exclusively within a 7-day window. A physical receipt is mandatory."
EVIDENCE = {
    "E1": {"alias": "E1", "chunk_id": "v2020:s1:c0", "version_id": "v2020", "text": TEXT},
    "E2": {"alias": "E2", "chunk_id": "v2024:s1:c0", "version_id": "v2024", "text": "30 days."},
}


def _draft(*pts: AnswerPoint, answer_type: str = "answer") -> DraftAnswer:
    return DraftAnswer(answer_type=answer_type, decision=pts[0], actions=list(pts[1:]))


def _pt(ids: list[str], quote: str = "permitted exclusively within a 7-day window") -> AnswerPoint:
    return AnswerPoint(text="Decline.", chunk_ids=ids, quote=quote)


def test_quote_matching_is_whitespace_case_and_punctuation_tolerant():
    assert quote_in_text("REFUNDS are  permitted\nexclusively", TEXT)
    assert quote_in_text("“A physical receipt is mandatory”", TEXT)
    assert quote_in_text("Refunds are permitted ... physical receipt is mandatory", TEXT)
    assert not quote_in_text("Refunds are permitted within 14 days", TEXT)
    assert not quote_in_text("receipt", TEXT)  # too short to count as evidence
    assert normalize("  It\u2019s  OK. ") == "it's ok"


def test_valid_draft_passes():
    assert check_draft(_draft(_pt(["E1"])), EVIDENCE, ["v2020"]) == {}


def test_detects_each_failure_mode():
    draft = _draft(
        _pt([]),  # 0: no citation
        _pt(["E9"]),  # 1: unknown id
        _pt(["E2"], "30 days."),  # 2: wrong version
        _pt(["E1"], "refunds are allowed for 14 days"),  # 3: misquote
    )
    problems = check_draft(draft, EVIDENCE, ["v2020"])
    assert set(problems) == {0, 1, 2, 3}
    assert "outside the requested scope" in problems[2]
    assert "verbatim" in problems[3]


def test_not_covered_decision_needs_no_citation():
    draft = _draft(_pt([], ""), answer_type="not_covered")
    assert check_draft(draft, EVIDENCE, ["v2020"]) == {}


def test_quote_may_join_fragments_from_different_cited_chunks():
    evidence = {
        **EVIDENCE,
        "E3": {
            "alias": "E3",
            "chunk_id": "v2020:s2:c0",
            "version_id": "v2020",
            "text": "Incidents must be logged within 30 minutes of occurrence.",
        },
    }
    joined = "permitted exclusively within a 7-day window ... logged within 30 minutes"
    assert check_draft(_draft(_pt(["E1", "E3"], joined)), evidence, ["v2020"]) == {}
    # Each fragment must still be exact, and only cited chunks count.
    assert check_draft(_draft(_pt(["E1"], joined)), evidence, ["v2020"])
    wrong = "permitted exclusively within a 7-day window ... logged within 20 minutes"
    assert check_draft(_draft(_pt(["E1", "E3"], wrong)), evidence, ["v2020"])
