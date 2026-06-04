from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

import pandas as pd

from .models import ArticleRecord, RunArtifacts, RunStats

EXCEL_MAX_LEN = 32767
ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0B-\x0C\x0E-\x1F]")


def _sanitize_for_excel(value: object) -> object:
    if value is None:
        return ""
    if not isinstance(value, str):
        return value

    value = ILLEGAL_XLSX_RE.sub("", value)
    if len(value) > EXCEL_MAX_LEN:
        return value[:EXCEL_MAX_LEN]
    return value


def _to_rows(records: Sequence[ArticleRecord]) -> list[dict]:
    citation_letters = "абвгдежзиклмнопрстуфхцчшщэюя"
    author_year_counts: Counter[tuple[str, str]] = Counter()
    suffix_map: dict[tuple[str, str, str], str] = {}

    for record in records:
        author_key = _citation_author_key(record)
        year = _extract_year(record.published_at)
        author_year_counts[(author_key, year)] += 1

    author_year_seen: Counter[tuple[str, str]] = Counter()
    for record in records:
        author_key = _citation_author_key(record)
        year = _extract_year(record.published_at)
        key = (author_key, year)
        if author_year_counts[key] > 1:
            index = author_year_seen[key]
            suffix_map[(record.url, author_key, year)] = citation_letters[index] if index < len(citation_letters) else f"_{index+1}"
            author_year_seen[key] += 1
        else:
            suffix_map[(record.url, author_key, year)] = ""

    rows = []
    for record in records:
        row = asdict(record)
        row["tags"] = ", ".join(record.tags)
        row["matched_keywords"] = ", ".join(record.matched_keywords)
        year = _extract_year(record.published_at)
        suffix = suffix_map.get((record.url, _citation_author_key(record), year), "")
        row["article_authors"] = _normalize_author_string(record.author)
        row["in_text_citation"] = _build_in_text_citation(record, year, suffix)
        row["bibliography_gost"] = _build_bibliography_entry(record, year, suffix)
        rows.append(row)
    return rows


def _slugify_filename_part(value: str, fallback: str = "query") -> str:
    value = (value or "").strip().lower()
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"[^0-9a-zа-яё_-]+", "", value, flags=re.IGNORECASE)
    value = re.sub(r"_+", "_", value).strip("_-")
    return value[:60] or fallback


def _extract_year(value: str) -> str:
    if not value:
        return "б.г."
    match = re.search(r"(19|20)\d{2}", value)
    return match.group(0) if match else "б.г."


def _normalize_author_string(author: str) -> str:
    return re.sub(r"\s+", " ", (author or "").strip())


def _split_authors(author: str) -> list[str]:
    normalized = _normalize_author_string(author)
    if not normalized:
        return []
    parts = re.split(r"\s*(?:,|;|/| и | and | & )\s*", normalized)
    return [part.strip() for part in parts if part.strip()]


def _family_name(author: str) -> str:
    parts = _split_authors(author)
    if not parts:
        return ""
    primary = parts[0]
    bits = primary.split()
    return bits[0] if bits else primary


def _citation_author_key(record: ArticleRecord) -> str:
    authors = _split_authors(record.author)
    if authors:
        return "|".join(authors[:3]).lower()
    return _short_title(record.title).lower()


def _short_title(title: str, max_words: int = 3) -> str:
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", title or "")
    if not words:
        return "Источник"
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "…"


def _is_latin(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text)) and not bool(re.search(r"[А-Яа-яЁё]", text))


def _build_in_text_citation(record: ArticleRecord, year: str, suffix: str) -> str:
    authors = _split_authors(record.author)
    year_part = year + suffix if year != "б.г." else year
    if len(authors) == 1:
        surname = _family_name(record.author)
        return f"[{surname}, {year_part}]"
    if len(authors) == 2:
        left = _family_name(authors[0])
        right = _family_name(authors[1])
        return f"[{left}, {right}, {year_part}]"
    if len(authors) > 2:
        lead = _family_name(authors[0])
        tail = "et al." if _is_latin(record.author) else "и др."
        return f"[{lead} {tail}, {year_part}]"
    return f"[{_short_title(record.title)}, {year_part}]"


def _build_bibliography_entry(record: ArticleRecord, year: str, suffix: str) -> str:
    authors = _normalize_author_string(record.author)
    title = (record.title or "Без названия").strip()
    source_name = urlparse(record.url).netloc.replace("www.", "")
    access_date = datetime.now().strftime("%d.%m.%Y")
    year_part = year + suffix if year != "б.г." else year
    if authors:
        return f"{authors}. {title} // {source_name}. {year_part}. URL: {record.url} (дата обращения: {access_date})."
    return f"{title} // {source_name}. {year_part}. URL: {record.url} (дата обращения: {access_date})."


def build_run_stats(
    records: Sequence[ArticleRecord],
    total_urls_found: int,
    processed_urls: int,
    skipped_by_date: int,
    skipped_empty_text: int,
    skipped_failed_parse: int,
) -> RunStats:
    source_counter = Counter(record.source for record in records)
    tag_counter = Counter(tag for record in records for tag in record.tags)
    return RunStats(
        total_urls_found=total_urls_found,
        processed_urls=processed_urls,
        saved_articles=len(records),
        skipped_by_date=skipped_by_date,
        skipped_empty_text=skipped_empty_text,
        skipped_failed_parse=skipped_failed_parse,
        source_counts=dict(source_counter),
        top_tags=tag_counter.most_common(12),
    )


def _build_summary_text(stats: RunStats, records: Sequence[ArticleRecord]) -> str:
    lines = [
        "# Media Articles Summary",
        "",
        f"- Found URLs: {stats.total_urls_found}",
        f"- Processed URLs: {stats.processed_urls}",
        f"- Saved articles: {stats.saved_articles}",
        f"- Skipped by date: {stats.skipped_by_date}",
        f"- Skipped empty text: {stats.skipped_empty_text}",
        f"- Failed to parse: {stats.skipped_failed_parse}",
        "",
        "## Sources",
    ]
    if stats.source_counts:
        for source, count in sorted(stats.source_counts.items()):
            lines.append(f"- {source}: {count}")
    else:
        lines.append("- No saved articles")

    lines.extend(["", "## Top Tags"])
    if stats.top_tags:
        for tag, count in stats.top_tags:
            lines.append(f"- {tag}: {count}")
    else:
        lines.append("- No tags extracted")

    lines.extend(["", "## Sample Articles"])
    for record in list(records)[:10]:
        lines.append(f"- [{record.source}] {record.title} :: {record.url}")

    return "\n".join(lines)


def save_results(
    records: Sequence[ArticleRecord],
    output_dir: Path,
    stats: RunStats,
    keyword: str = "",
) -> RunArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    keyword_slug = _slugify_filename_part(keyword)
    base_name = f"media_articles_{keyword_slug}_{timestamp}"
    rows = _to_rows(records)

    csv_path = output_dir / f"{base_name}.csv"
    json_path = output_dir / f"{base_name}.json"
    xlsx_path = output_dir / f"{base_name}.xlsx"
    corpus_path = output_dir / f"{base_name}_corpus.txt"
    summary_path = output_dir / f"{base_name}_summary.md"

    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)

    excel_rows = [{key: _sanitize_for_excel(value) for key, value in row.items()} for row in rows]
    pd.DataFrame(excel_rows).to_excel(xlsx_path, index=False)

    with corpus_path.open("w", encoding="utf-8") as file:
        for record in records:
            text = (record.text or "").strip()
            if not text:
                continue
            file.write(text)
            file.write("\n\n===== ARTICLE =====\n\n")

    with summary_path.open("w", encoding="utf-8") as file:
        file.write(_build_summary_text(stats, records))

    return RunArtifacts(
        csv_path=csv_path,
        json_path=json_path,
        xlsx_path=xlsx_path,
        corpus_path=corpus_path,
        summary_path=summary_path,
    )
