from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, StringConstraints, model_validator

ISBN10 = Annotated[str, StringConstraints(pattern=r"^[0-9]{9}[0-9X]$")]
ISBN13 = Annotated[str, StringConstraints(pattern=r"^[0-9]{13}$")]
WorkKey = Annotated[str, StringConstraints(pattern=r"^/works/[A-Za-z0-9]+$")]
EditionKey = Annotated[str, StringConstraints(pattern=r"^/books/[A-Za-z0-9]+$")]


class OpenLibraryMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matched: bool
    confidence: float = Field(ge=0.0, le=1.0)
    source: Literal["openlibrary"]
    work_key: WorkKey | None
    edition_keys: list[EditionKey]
    author_key: list[str]
    id_google: list[str | int]
    id_goodreads: list[str | int]
    title_match: str | None
    author_match: list[str]
    isbn_10: list[ISBN10]
    isbn_13: list[ISBN13]
    publisher: str | None
    description: str | None
    subjects: list[str]
    publish_year: int | None
    page_count: int | None


class GoogleBooksMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matched: bool
    confidence: float = Field(ge=0.0, le=1.0)
    source: Literal["google_books"]
    google_books_id: str | None
    title_match: str | None
    author_match: list[str]
    isbn_10: list[ISBN10]
    isbn_13: list[ISBN13]
    publisher: str | None
    description: str | None
    categories: list[str]
    publish_year: int | None
    page_count: int | None


class Metadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str | None
    description_source: str | None = None
    genres: list[str]
    publish_year: int | None
    page_count: int | None
    publisher: str | None
    isbn_10: list[ISBN10]
    isbn_13: list[ISBN13]
    openlibrary_work_key: WorkKey | None
    openlibrary_edition_keys: list[EditionKey]
    google_books_id: str | None
    openlibrary_author_key: list[str]
    openlibrary_id_google: list[str | int]
    openlibrary_id_goodreads: list[str | int]
    source: list[Literal["openlibrary", "google_books"]]
    match_confidence: float = Field(ge=0.0, le=1.0)
    openlibrary: OpenLibraryMatch | None
    google_books: GoogleBooksMatch | None
    fetched_at: int = Field(ge=0)

    @model_validator(mode="after")
    def cross_field_consistency(self):
        if "openlibrary" in self.source and self.openlibrary is None:
            raise ValueError("source contains 'openlibrary' but openlibrary payload is null")
        if "google_books" in self.source and self.google_books is None:
            raise ValueError("source contains 'google_books' but google_books payload is null")
        if self.openlibrary_work_key and self.openlibrary is None:
            raise ValueError("openlibrary_work_key present but openlibrary payload is null")

        if self.openlibrary and self.openlibrary.work_key != self.openlibrary_work_key:
            raise ValueError("openlibrary.work_key does not match metadata.openlibrary_work_key")

        if self.openlibrary:
            if self.openlibrary.isbn_10:
                for isbn in self.openlibrary.isbn_10:
                    if isbn not in self.isbn_10:
                        raise ValueError("metadata.isbn_10 is missing one or more openlibrary ISBN-10 values")
            if self.openlibrary.isbn_13:
                for isbn in self.openlibrary.isbn_13:
                    if isbn not in self.isbn_13:
                        raise ValueError("metadata.isbn_13 is missing one or more openlibrary ISBN-13 values")

        if self.google_books and self.google_books.google_books_id != self.google_books_id:
            raise ValueError("google_books.google_books_id does not match metadata.google_books_id")

        return self


class EnrichedBook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    author: str = Field(min_length=1)
    average_rating: float = Field(ge=0.0, le=5.0)
    user_rating: int | None = Field(default=None, ge=1, le=5)
    shelves: list[str]
    date_read: str | None
    date_added: str | None
    metadata: Metadata
    interested: bool | None = None
    swiped_at: str | None = None


class EnrichedBooksFile(RootModel[list[EnrichedBook]]):
    pass
