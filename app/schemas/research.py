from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator


class ResearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    max_results: int | None = Field(default=None, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class ResearchResult(BaseModel):
    title: str = Field(description="Title of the external search result.")
    url: str = Field(description="Original source URL for verification.")
    content: str = Field(description="Relevant content snippet returned by Tavily.")
    score: float = Field(description="Tavily relevance score for this result.")
    published_date: str | None = Field(
        default=None,
        description="Publication date when Tavily provides one.",
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("url must be an absolute HTTP or HTTPS URL")
        return value


class ResearchResponse(BaseModel):
    query: str
    results: list[ResearchResult]
    total_results: int = Field(ge=0)
