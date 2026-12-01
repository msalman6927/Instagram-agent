import pytest
from pydantic import ValidationError

from app.schemas.research import ResearchRequest, ResearchResult


def test_research_request_trims_query() -> None:
    request = ResearchRequest(query="  latest AI trends  ")

    assert request.query == "latest AI trends"
    assert request.max_results is None


def test_research_request_rejects_blank_query() -> None:
    with pytest.raises(ValidationError):
        ResearchRequest(query="   ")


@pytest.mark.parametrize("max_results", [0, 11])
def test_research_request_rejects_invalid_max_results(max_results: int) -> None:
    with pytest.raises(ValidationError):
        ResearchRequest(query="AI trends", max_results=max_results)


def test_research_result_preserves_source_fields() -> None:
    result = ResearchResult(
        title="Example article",
        url="https://example.com/article",
        content="Relevant extracted information",
        score=0.92,
        published_date="2026-10-01",
    )

    assert result.url == "https://example.com/article"
    assert result.score == 0.92
    assert result.published_date == "2026-10-01"


def test_research_result_defaults_published_date_to_none() -> None:
    result = ResearchResult(
        title="Example article",
        url="https://example.com/article",
        content="Relevant extracted information",
        score=0.92,
    )

    assert result.published_date is None


@pytest.mark.parametrize(
    "url",
    ["not-a-url", "ftp://example.com/article", "javascript:alert(1)"],
)
def test_research_result_rejects_invalid_urls(url: str) -> None:
    with pytest.raises(ValidationError):
        ResearchResult(
            title="Example article",
            url=url,
            content="Relevant extracted information",
            score=0.92,
        )
