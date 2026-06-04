from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass(slots=True)
class SearchSettings:
    keyword: str
    start_date: datetime
    end_date: datetime
    sources: list[str]
    per_source_limit: int
    min_text_length: int
    output_dir: Path
    exclude_words: list[str] = field(default_factory=list)
    require_keyword_match: bool = False
    max_workers: int = 4


@dataclass(slots=True)
class ArticleRecord:
    source: str
    url: str
    title: str
    author: str
    published_at: str
    matched_keywords: list[str] = field(default_factory=list)
    excerpt: str = ""
    tags: list[str] = field(default_factory=list)
    views: str = ""
    comments_count: str = ""
    text: str = ""


@dataclass(slots=True)
class RunStats:
    total_urls_found: int
    processed_urls: int
    saved_articles: int
    skipped_by_date: int
    skipped_empty_text: int
    skipped_failed_parse: int
    source_counts: dict[str, int] = field(default_factory=dict)
    top_tags: list[tuple[str, int]] = field(default_factory=list)


@dataclass(slots=True)
class RunArtifacts:
    csv_path: Path
    json_path: Path
    xlsx_path: Path
    corpus_path: Path
    summary_path: Path
