from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import logging
import re
import time
from collections import Counter
from datetime import datetime
from typing import Callable, Iterable, Optional
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .models import ArticleRecord, RunStats, SearchSettings

try:
    from ddgs import DDGS
except Exception:
    DDGS = None

try:
    import pymorphy3
except Exception:
    pymorphy3 = None

VC_SEARCH_URL = "https://api.vc.ru/v2.1/search"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}
SUPPORTED_SOURCES = {
    "vc.ru": "vc",
    "habr.com": "habr",
    "cnews.ru": "cnews",
    "rbc.ru": "rbc",
    "t-j.ru": "t-j",
    "dzen.ru": "dzen",
}
SOURCE_SEARCH_DOMAINS = {
    "habr.com": ["habr.com"],
    "cnews.ru": ["cnews.ru", "www.cnews.ru", "corp.cnews.ru", "bigdata.cnews.ru"],
    "rbc.ru": ["rbc.ru", "trends.rbc.ru", "companies.rbc.ru"],
    "t-j.ru": ["t-j.ru"],
    "dzen.ru": ["dzen.ru"],
}
SOURCE_BAD_PATH_PARTS = {
    "habr.com": ["/ru/search/", "/ru/feed/", "/ru/users/"],
    "cnews.ru": ["/search/", "/tags/"],
    "rbc.ru": ["/quote/tag/", "/trends/tag/", "/archive/", "/tv.rbc.ru/"],
    "t-j.ru": ["/sravnyator/", "/tag/", "/search/", "/news/"],
    "dzen.ru": ["/video/", "/shorts/", "/list/", "/collections/", "/profile/"],
}
SOURCE_GOOD_PATH_RE = {
    "habr.com": re.compile(r"/ru/(?:articles|news|companies/[^/]+/(?:articles|news))/\d+/?$", re.IGNORECASE),
    "cnews.ru": re.compile(r"/(?:news|articles|book|reviews|columns)/", re.IGNORECASE),
    "rbc.ru": re.compile(r"/trends/[^/]+/.+|/technology_and_media/.+|/own_business/.+", re.IGNORECASE),
    "t-j.ru": re.compile(r"^/[^/?#]+/?$", re.IGNORECASE),
    "dzen.ru": re.compile(r"^/a/[0-9a-z_-]+/?$", re.IGNORECASE),
}
KEYWORD_URL_ALIASES = {
    "стартап": ["стартап", "startap", "startup", "startupa", "startapy", "startapov"],
    "искусственный интеллект": ["искусственный", "интеллект", "ii", "ai", "iskusstvennyj-intellekt"],
    "финтех": ["финтех", "finteh", "fintech"],
}
MORPH = pymorphy3.MorphAnalyzer() if pymorphy3 is not None else None


@dataclass(slots=True)
class SearchHit:
    url: str
    matched_keywords: list[str]


class ParserStopRequested(RuntimeError):
    def __init__(self, mode: str) -> None:
        super().__init__("Сбор остановлен пользователем.")
        self.mode = mode


class MediaArticlesParser:
    def __init__(
        self,
        log_callback: Optional[Callable[[str], None]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        stop_callback: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        self.log_callback = log_callback or (lambda message: None)
        self.progress_callback = progress_callback or (lambda current, total: None)
        self.stop_callback = stop_callback or (lambda: False)
        self.session = self._build_session()
        self.logger = logging.getLogger(__name__)
        self.last_stop_mode: str | None = None

    def close(self) -> None:
        self.session.close()

    def log(self, message: str) -> None:
        self.log_callback(message)

    def _build_session(self) -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=3,
            connect=3,
            read=3,
            backoff_factor=0.8,
            status_forcelist=(403, 429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        session.headers.update(HEADERS)
        return session

    def _ensure_not_cancelled(self) -> None:
        stop_mode = self.stop_callback()
        if stop_mode:
            self.last_stop_mode = stop_mode
            raise ParserStopRequested(stop_mode)

    def request_with_retry(
        self,
        url: str,
        *,
        params: Optional[dict] = None,
        timeout: int = 20,
        retries: int = 3,
    ) -> Optional[requests.Response]:
        for attempt in range(1, retries + 1):
            self._ensure_not_cancelled()
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=timeout,
                    allow_redirects=True,
                )
                if response.status_code in (200, 202):
                    return response
                self.log(f"HTTP {response.status_code} для {url}")
            except Exception as exc:
                self.log(f"Ошибка запроса {attempt}/{retries} для {url}: {exc}")
            time.sleep(1.0 * attempt)
        return None

    @staticmethod
    def deduplicate(items: Iterable[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in items:
            if item and item not in seen:
                seen.add(item)
                result.append(item)
        return result

    @staticmethod
    def normalize_search_result_url(url: str) -> Optional[str]:
        if not url:
            return None
        url = url.strip()
        if url.startswith("//"):
            url = "https:" + url

        parsed = urlparse(url)
        if "duckduckgo.com" in parsed.netloc:
            uddg = parse_qs(parsed.query).get("uddg")
            if uddg:
                return unquote(uddg[0])

        if parsed.scheme in {"http", "https"}:
            return url
        return None

    def search_duckduckgo_site(self, keyword: str, site: str, limit: int) -> list[str]:
        query = f"site:{site} {keyword}"
        response = self.request_with_retry(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            timeout=25,
        )
        if response is None:
            self.log(f"DuckDuckGo не вернул результаты для {site}")
            return []

        soup = BeautifulSoup(response.text, "html.parser")
        urls: list[str] = []
        for anchor in soup.select("a.result__a"):
            href = self.normalize_search_result_url(anchor.get("href"))
            if not href or site not in href:
                continue
            urls.append(href)
            if len(urls) >= limit:
                break

        result = self.deduplicate(urls)
        self.log(f"{site}: найдено ссылок {len(result)}")
        return result

    @staticmethod
    def _keyword_tokens(keyword: str) -> list[str]:
        return re.findall(r"[а-яёa-z0-9]+", keyword.lower())

    @classmethod
    def lemmatize_keyword(cls, keyword: str) -> str:
        tokens = cls._keyword_tokens(keyword)
        if not tokens:
            return keyword.strip().lower()
        if MORPH is None:
            return " ".join(tokens)

        lemmas: list[str] = []
        for token in tokens:
            if re.search(r"[а-яё]", token):
                lemmas.append(MORPH.parse(token)[0].normal_form)
            else:
                lemmas.append(token)
        return " ".join(lemmas)

    @classmethod
    def search_query_variants(cls, keyword: str) -> list[str]:
        original = keyword.strip()
        lemma = cls.lemmatize_keyword(keyword)
        variants = [original]
        if lemma and lemma.lower() != original.lower():
            variants.append(lemma)
        return cls.deduplicate(variants)

    @classmethod
    def split_keywords(cls, keyword: str) -> list[str]:
        chunks = re.split(r"[\n,;]+", keyword or "")
        phrases = [cls._clean_value(chunk) for chunk in chunks if cls._clean_value(chunk)]
        return cls.deduplicate(phrases)

    @classmethod
    def url_keyword_aliases(cls, keyword: str) -> list[str]:
        tokens = cls._keyword_tokens(keyword)
        lemma_tokens = cls._keyword_tokens(cls.lemmatize_keyword(keyword))
        aliases = tokens + lemma_tokens + KEYWORD_URL_ALIASES.get(keyword.lower().strip(), [])
        for lemma in lemma_tokens:
            aliases.extend(KEYWORD_URL_ALIASES.get(lemma, []))
        return cls.deduplicate(aliases)

    def _is_allowed_source_url(self, url: str, source: str) -> bool:
        if url.startswith("//"):
            url = "https:" + url
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        path = parsed.path.lower()
        domains = SOURCE_SEARCH_DOMAINS.get(source, [source])
        domain_allowed = any(netloc == domain or netloc.endswith(f".{domain}") for domain in domains)
        if not domain_allowed:
            return False
        if any(part in path for part in SOURCE_BAD_PATH_PARTS.get(source, [])):
            return False
        good_pattern = SOURCE_GOOD_PATH_RE.get(source)
        if good_pattern and not good_pattern.search(path):
            return False
        return True

    def search_habr_articles(self, keyword: str, limit: int) -> list[str]:
        urls: list[str] = []
        seen: set[str] = set()
        rss_url = "https://habr.com/ru/rss/search/"
        for query in self.search_query_variants(keyword):
            if len(urls) >= limit:
                break
            response = self.request_with_retry(
                rss_url,
                params={"q": query, "order_by": "relevance", "target_type": "posts", "hl": "ru", "fl": "ru"},
                timeout=20,
            )
            if response is not None:
                soup = BeautifulSoup(response.text, "xml")
                for item in soup.find_all("item"):
                    link = item.find("link")
                    if not link:
                        continue
                    href = link.get_text(strip=True).split("?", 1)[0]
                    if not self._is_allowed_source_url(href, "habr.com") or href in seen:
                        continue
                    seen.add(href)
                    urls.append(href)
                    if len(urls) >= limit:
                        break

        if urls:
            result = self.deduplicate(urls[:limit])
            self.log(f"habr.com: RSS-поиск нашёл ссылок {len(result)}")
            return result

        for query in self.search_query_variants(keyword):
            for page in range(1, 4):
                if len(urls) >= limit:
                    break
                search_url = f"https://habr.com/ru/search/page{page}/"
                response = self.request_with_retry(
                    search_url,
                    params={"q": query, "target_type": "posts", "order": "relevance"},
                    timeout=20,
                )
                if response is None:
                    continue
                soup = BeautifulSoup(response.text, "html.parser")
                for anchor in soup.find_all("a", href=True):
                    href = anchor.get("href", "")
                    if href.startswith("/"):
                        href = f"https://habr.com{href}"
                    if not self._is_allowed_source_url(href, "habr.com") or href in seen:
                        continue
                    seen.add(href)
                    urls.append(href)
                    if len(urls) >= limit:
                        break
                time.sleep(0.5)
        result = self.deduplicate(urls[:limit])
        self.log(f"habr.com: внутренний поиск нашёл ссылок {len(result)}")
        return result

    def search_cnews_articles(self, keyword: str, limit: int) -> list[str]:
        urls: list[str] = []
        seen: set[str] = set()
        keyword_lower = keyword.lower()
        aliases = self.url_keyword_aliases(keyword)
        for query in self.search_query_variants(keyword):
            if len(urls) >= limit:
                break
            response = self.request_with_retry(
                "https://www.cnews.ru/search",
                params={"search": query},
                timeout=20,
            )
            if response is None:
                continue
            soup = BeautifulSoup(response.text, "html.parser")
            for anchor in soup.find_all("a", href=True):
                href = anchor.get("href", "")
                title = self._clean_value(anchor.get_text(" ", strip=True))
                if href.startswith("//"):
                    href = "https:" + href
                elif href.startswith("/"):
                    href = f"https://www.cnews.ru{href}"

                if not self._is_allowed_source_url(href, "cnews.ru") or href in seen:
                    continue
                searchable = f"{title.lower()} {href.lower()}"
                if keyword_lower not in searchable and not any(alias in searchable for alias in aliases):
                    continue

                seen.add(href)
                urls.append(href)
                if len(urls) >= limit:
                    break

        result = self.deduplicate(urls[:limit])
        self.log(f"cnews.ru: внутренний поиск нашёл ссылок {len(result)}")
        return result

    def search_tj_articles(self, keyword: str, limit: int) -> list[str]:
        urls: list[str] = []
        seen: set[str] = set()

        # T-J search pages frequently return 401 for automated requests.
        # The public sitemap is much more stable and contains article URLs.
        for url in self.search_tj_sitemap(keyword, limit):
            if url not in seen:
                seen.add(url)
                urls.append(url)
            if len(urls) >= limit:
                break

        if len(urls) < limit:
            for url in self.search_ddgs_site(keyword, "t-j.ru", limit):
                if url not in seen:
                    seen.add(url)
                    urls.append(url)
                if len(urls) >= limit:
                    break

        result = self.deduplicate(urls[:limit])
        self.log(f"t-j.ru: поиск нашёл ссылок {len(result)}")
        return result

    def search_rbc_sitemap(self, keyword: str, limit: int) -> list[str]:
        aliases = self.url_keyword_aliases(keyword)
        urls: list[str] = []
        index_response = self.request_with_retry(
            "https://trends.rbc.ru/trends/sitemap_index.xml",
            timeout=20,
            retries=1,
        )
        if index_response is None:
            return []

        index_soup = BeautifulSoup(index_response.text, "xml")
        sitemap_urls = [loc.get_text(strip=True) for loc in index_soup.find_all("loc")]
        for sitemap_url in sitemap_urls:
            if len(urls) >= limit:
                break
            response = self.request_with_retry(sitemap_url, timeout=20, retries=1)
            if response is None:
                continue
            soup = BeautifulSoup(response.text, "xml")
            for loc in soup.find_all("loc"):
                url = loc.get_text(strip=True)
                url_lower = url.lower()
                if not any(alias in url_lower for alias in aliases):
                    continue
                if not self._is_allowed_source_url(url, "rbc.ru"):
                    continue
                urls.append(url)
                if len(urls) >= limit:
                    break

        result = self.deduplicate(urls[:limit])
        self.log(f"rbc.ru: sitemap нашёл ссылок {len(result)}")
        return result

    def search_tj_sitemap(self, keyword: str, limit: int) -> list[str]:
        response = self.request_with_retry("https://t-j.ru/sitemap-articles.xml", timeout=30, retries=1)
        if response is None:
            return []

        keyword_lower = keyword.lower()
        aliases = self.url_keyword_aliases(keyword)
        soup = BeautifulSoup(response.text, "xml")
        urls: list[str] = []
        for loc in soup.find_all("loc"):
            url = loc.get_text(strip=True)
            url_lower = url.lower()
            if not any(alias in url_lower for alias in aliases):
                continue
            if not self._is_allowed_source_url(url, "t-j.ru"):
                continue
            urls.append(url)
            if len(urls) >= limit:
                break

        result = self.deduplicate(urls[:limit])
        self.log(f"t-j.ru: sitemap нашёл ссылок {len(result)}")
        return result

    def search_dzen_articles(self, keyword: str, limit: int) -> list[str]:
        urls = self.search_ddgs_site(keyword, "dzen.ru", limit)
        result = self.deduplicate(urls[:limit])
        self.log(f"dzen.ru: поиск нашёл ссылок {len(result)}")
        return result

    def search_ddgs_site(self, keyword: str, source: str, limit: int) -> list[str]:
        if DDGS is None:
            self.log("ddgs недоступен, пропускаю fallback-поиск.")
            return []

        domains = SOURCE_SEARCH_DOMAINS.get(source, [source])
        urls: list[str] = []
        seen: set[str] = set()

        for domain in domains:
            for query_text in self.search_query_variants(keyword):
                self._ensure_not_cancelled()
                query = f"site:{domain} {query_text}"
                self.log(f"ddgs-поиск: {query}")
                try:
                    with DDGS(timeout=15) as ddgs:
                        results = ddgs.text(
                            query,
                            region="ru-ru",
                            safesearch="off",
                            max_results=limit,
                        )
                        for item in results:
                            href = item.get("href") or item.get("url") or ""
                            normalized = self.normalize_search_result_url(href)
                            if not normalized or normalized in seen:
                                continue
                            if not self._is_allowed_source_url(normalized, source):
                                continue
                            seen.add(normalized)
                            urls.append(normalized)
                            if len(urls) >= limit:
                                break
                except Exception as exc:
                    self.log(f"ddgs не смог найти {source}: {exc}")

                if len(urls) >= limit:
                    break
                time.sleep(0.5)
            if len(urls) >= limit:
                break

        result = self.deduplicate(urls[:limit])
        self.log(f"{source}: ddgs нашёл ссылок {len(result)}")
        return result

    def search_source_articles(self, keyword: str, source: str, limit: int) -> list[str]:
        if source == "habr.com":
            urls = self.search_habr_articles(keyword, limit)
            if urls:
                return urls[:limit]
        if source == "cnews.ru":
            urls = self.search_cnews_articles(keyword, limit)
            if urls:
                return urls[:limit]
        if source == "rbc.ru":
            urls = self.search_rbc_sitemap(keyword, limit)
            if urls:
                return urls[:limit]
        if source == "t-j.ru":
            return self.search_tj_articles(keyword, limit)
        if source == "dzen.ru":
            return self.search_dzen_articles(keyword, limit)

        urls = self.search_ddgs_site(keyword, source, limit)
        if len(urls) >= limit:
            return urls[:limit]

        for domain in SOURCE_SEARCH_DOMAINS.get(source, [source]):
            if len(urls) >= limit:
                break
            for url in self.search_duckduckgo_site(keyword, domain, limit - len(urls)):
                if self._is_allowed_source_url(url, source):
                    urls.append(url)
        return self.deduplicate(urls[:limit])

    def search_vc_articles(
        self,
        keyword: str,
        start_date: datetime,
        end_date: datetime,
        limit: int,
    ) -> list[str]:
        urls: list[str] = []
        seen: set[str] = set()

        for query in self.search_query_variants(keyword):
            page = 1

            while len(urls) < limit:
                response = self.request_with_retry(
                    VC_SEARCH_URL,
                    params={"query": query, "page": page},
                    timeout=20,
                )
                if response is None:
                    break

                try:
                    payload = response.json()
                except Exception as exc:
                    self.log(f"vc.ru: ошибка чтения JSON: {exc}")
                    break

                contents = payload.get("result", {}).get("contents", [])
                if not contents:
                    break

                added = 0
                for item in contents:
                    if not isinstance(item, dict) or item.get("type") != "entry":
                        continue
                    entry = item.get("data", {})
                    timestamp = entry.get("date")
                    article_url = entry.get("url")
                    if not timestamp or not article_url:
                        continue

                    try:
                        article_date = datetime.fromtimestamp(timestamp)
                    except Exception:
                        continue

                    if not (start_date <= article_date <= end_date):
                        continue

                    full_url = article_url if article_url.startswith("http") else f"https://vc.ru{article_url}"
                    if full_url in seen:
                        continue
                    seen.add(full_url)
                    urls.append(full_url)
                    added += 1
                    if len(urls) >= limit:
                        break

                if added == 0:
                    break
                page += 1
                time.sleep(1.0)

            if len(urls) >= limit:
                break

        result = self.deduplicate(urls[:limit])
        self.log(f"vc.ru: найдено ссылок {len(result)}")
        return result

    def search_articles(self, settings: SearchSettings) -> list[str]:
        return [hit.url for hit in self.search_article_hits(settings)]

    def search_article_hits(self, settings: SearchSettings) -> list[SearchHit]:
        hits_by_url: dict[str, list[str]] = {}
        phrases = self.split_keywords(settings.keyword)
        if not phrases:
            return []

        self.log(f"Старт поиска по {len(phrases)} запросам: {', '.join(phrases)}")
        for phrase in phrases:
            lemma = self.lemmatize_keyword(phrase)
            if lemma and lemma.lower() != phrase.lower():
                self.log(f"Лемма для «{phrase}»: {lemma}")

            for source in settings.sources:
                if source == "vc.ru":
                    urls = self.search_vc_articles(
                        phrase,
                        settings.start_date,
                        settings.end_date,
                        settings.per_source_limit,
                    )
                else:
                    time.sleep(0.35)
                    urls = self.search_source_articles(phrase, source, settings.per_source_limit)

                for url in urls:
                    matched = hits_by_url.setdefault(url, [])
                    if phrase not in matched:
                        matched.append(phrase)

        hits = [SearchHit(url=url, matched_keywords=keywords) for url, keywords in hits_by_url.items()]
        self.log(f"Всего уникальных ссылок: {len(hits)}")
        return hits

    @staticmethod
    def _clean_value(value: str) -> str:
        return re.sub(r"\s+", " ", (value or "").replace("\xa0", " ")).strip()

    @staticmethod
    def clean_text_from_node(node: object) -> str:
        if not node:
            return ""
        paragraphs = node.find_all("p") if hasattr(node, "find_all") else []
        if paragraphs:
            text = "\n".join(
                paragraph.get_text(" ", strip=True)
                for paragraph in paragraphs
                if paragraph.get_text(" ", strip=True)
            )
        else:
            text = node.get_text(" ", strip=True)

        text = re.sub(r"\n{2,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.strip()

    @staticmethod
    def parse_date_safe(date_value: Optional[str]) -> Optional[datetime]:
        if not date_value:
            return None

        patterns = [
            "%Y-%m-%d",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S.%f%z",
            "%Y-%m-%dT%H:%M:%S",
        ]
        for pattern in patterns:
            try:
                parsed = datetime.strptime(date_value, pattern)
                return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed
            except ValueError:
                continue

        try:
            parsed = datetime.fromisoformat(date_value.replace("Z", "+00:00"))
            return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed
        except Exception:
            return None

    @staticmethod
    def extract_json_ld(soup: BeautifulSoup) -> list[dict]:
        blocks: list[dict] = []
        for script in soup.find_all("script", type="application/ld+json"):
            raw = script.string or script.get_text(strip=True)
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except Exception:
                continue
            if isinstance(parsed, dict):
                blocks.append(parsed)
            elif isinstance(parsed, list):
                blocks.extend(item for item in parsed if isinstance(item, dict))
        return blocks

    @staticmethod
    def get_source_by_url(url: str) -> str:
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        if "journal.tinkoff.ru" in netloc or "journal.tbank.ru" in netloc:
            return "t-j"
        for domain, name in SUPPORTED_SOURCES.items():
            if domain in netloc:
                return name
        return "unknown"

    def _extract_article_node(self, soup: BeautifulSoup, source: str):
        selectors = {
            "vc": [
                'div[data-article-text]',
                "article",
                "div.content--standalone",
            ],
            "habr": [
                "div.tm-article-body",
                "div.article-formatted-body",
                "article",
            ],
            "cnews": [
                "div.article_text",
                "div.news_content",
                "div.text",
                "article",
            ],
            "rbc": [
                "div.article__text",
                "div.article__content",
                "div.js-article__text",
                "article",
            ],
            "t-j": [
                "article",
                'div[class*="article"]',
                'div[class*="content"]',
            ],
            "dzen": [
                "article",
                'div[class*="article"]',
                'div[class*="content"]',
                'div[class*="text"]',
            ],
        }
        for selector in selectors.get(source, ["article"]):
            node = soup.select_one(selector) if selector != "article" else soup.find("article")
            if node:
                return node
        return soup.find("article")

    def _extract_title(self, soup: BeautifulSoup, json_ld_blocks: list[dict]) -> str:
        for block in json_ld_blocks:
            title = self._clean_value(block.get("headline") or block.get("name") or "")
            if title:
                return title
        for selector in ("h1", "meta[property='og:title']", "meta[name='twitter:title']", "title"):
            node = soup.select_one(selector)
            if not node:
                continue
            if node.name == "meta":
                content = self._clean_value(node.get("content", ""))
                if content:
                    return content
            else:
                content = self._clean_value(node.get_text(" ", strip=True))
                if content:
                    return content
        return ""

    def _extract_author(self, soup: BeautifulSoup, json_ld_blocks: list[dict]) -> str:
        for block in json_ld_blocks:
            author_value = block.get("author")
            if isinstance(author_value, dict):
                name = self._clean_value(author_value.get("name") or "")
                if name:
                    return name
            elif isinstance(author_value, list):
                names = []
                for item in author_value:
                    if isinstance(item, dict):
                        name = self._clean_value(item.get("name") or "")
                        if name:
                            names.append(name)
                if names:
                    return ", ".join(names)

        for selector in (
            '[rel="author"]',
            '[itemprop="author"]',
            'a[href*="/authors/"]',
            'a[href*="/users/"]',
            'a[class*="author"]',
            'span[class*="author"]',
            'div[class*="author"]',
        ):
            node = soup.select_one(selector)
            if node:
                return self._clean_value(node.get_text(" ", strip=True))
        return ""

    def _extract_published_at(self, soup: BeautifulSoup, json_ld_blocks: list[dict]) -> str:
        for block in json_ld_blocks:
            published_at = self._clean_value(block.get("datePublished") or block.get("dateCreated") or "")
            if published_at:
                return published_at
        for selector in ("time", "meta[property='article:published_time']", "meta[name='publication_date']"):
            node = soup.select_one(selector)
            if not node:
                continue
            if node.name == "meta":
                value = self._clean_value(node.get("content", ""))
            else:
                value = self._clean_value(node.get("datetime") or node.get_text(" ", strip=True))
            if value:
                return value
        return ""

    def _extract_tags(self, soup: BeautifulSoup) -> list[str]:
        tags: list[str] = []
        for selector in (
            'a[href*="/tag/"]',
            'a[href*="/tags/"]',
            'a[href*="/ru/hubs/"]',
            'a[href*="/flows/"]',
            'a[href*="/topic/"]',
            'span[class*="tag"] a',
        ):
            for tag_node in soup.select(selector):
                value = self._clean_value(tag_node.get_text(" ", strip=True))
                if value and value not in tags and len(value) < 80:
                    tags.append(value)
        return tags

    def _extract_excerpt(self, soup: BeautifulSoup, json_ld_blocks: list[dict]) -> str:
        for block in json_ld_blocks:
            excerpt = self._clean_value(block.get("description") or "")
            if excerpt:
                return excerpt
        for selector in ("meta[name='description']", "meta[property='og:description']"):
            node = soup.select_one(selector)
            if node and node.get("content"):
                return self._clean_value(node.get("content", ""))
        return ""

    def _extract_metric_value(self, soup: BeautifulSoup, patterns: tuple[str, ...]) -> str:
        page_text = soup.get_text(" ", strip=True)
        for pattern in patterns:
            match = re.search(pattern, page_text, re.IGNORECASE)
            if match:
                return self._clean_value(match.group(1))
        return ""

    def parse_article_content(self, url: str) -> Optional[ArticleRecord]:
        if self.get_source_by_url(url) == "dzen":
            return self.parse_dzen_article(url)

        response = self.request_with_retry(url, timeout=20)
        if response is None:
            if self.get_source_by_url(url) == "t-j":
                return self._build_blocked_tj_record(url)
            return None

        soup = BeautifulSoup(response.text, "html.parser")
        source = self.get_source_by_url(url)
        json_ld_blocks = self.extract_json_ld(soup)
        article_node = self._extract_article_node(soup, source)
        text = self.clean_text_from_node(article_node)

        return ArticleRecord(
            source=source,
            url=url,
            title=self._extract_title(soup, json_ld_blocks) or "No Title",
            author=self._extract_author(soup, json_ld_blocks),
            published_at=self._extract_published_at(soup, json_ld_blocks),
            excerpt=self._extract_excerpt(soup, json_ld_blocks),
            tags=self._extract_tags(soup),
            views=self._extract_metric_value(soup, (r"просмотр[а-я]*\s+([\d\s]+)", r"views?\s+([\d\s]+)")),
            comments_count=self._extract_metric_value(soup, (r"комментар[а-я]*\s+([\d\s]+)", r"comments?\s+([\d\s]+)")),
            text=text,
        )

    def parse_dzen_article(self, url: str) -> Optional[ArticleRecord]:
        jina_url = f"https://r.jina.ai/http://r.jina.ai/http://{url}"
        response = self.request_with_retry(jina_url, timeout=30, retries=2)
        if response is None:
            return None

        raw_text = response.text.strip()
        if not raw_text:
            return None

        title = ""
        source_url = url
        published_at = ""
        content_lines: list[str] = []
        in_content = False

        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("Title:"):
                title = stripped.replace("Title:", "", 1).strip()
                continue
            if stripped.startswith("URL Source:"):
                source_url = stripped.replace("URL Source:", "", 1).strip() or url
                continue
            if stripped.startswith("Published Time:"):
                published_at = stripped.replace("Published Time:", "", 1).strip()
                continue
            if stripped.startswith("Markdown Content:"):
                in_content = True
                remainder = stripped.replace("Markdown Content:", "", 1).strip()
                if remainder:
                    content_lines.append(remainder)
                continue
            if in_content:
                content_lines.append(stripped)

        text = "\n".join(content_lines).strip() or raw_text
        return ArticleRecord(
            source="dzen",
            url=source_url,
            title=title or "Dzen article",
            author="",
            published_at=published_at,
            excerpt=text[:300],
            tags=[],
            views="",
            comments_count="",
            text=text,
        )

    def _build_blocked_tj_record(self, url: str) -> ArticleRecord:
        slug = urlparse(url).path.strip("/").split("/", 1)[0]
        title = slug.replace("-", " ").strip().capitalize() or "T-J article"
        return ArticleRecord(
            source="t-j",
            url=url,
            title=f"{title} (текст недоступен: HTTP 401)",
            author="",
            published_at="",
            excerpt="Т-Ж отдаёт HTTP 401 для прямого чтения статьи. Ссылка найдена через публичный sitemap.",
            tags=[],
            views="",
            comments_count="",
            text="Текст недоступен для автоматического парсинга: сайт Т-Ж вернул HTTP 401. Откройте URL вручную в браузере.",
        )

    def _build_stats(
        self,
        records: list[ArticleRecord],
        total_urls_found: int,
        processed_urls: int,
        skipped_by_date: int,
        skipped_empty_text: int,
        skipped_failed_parse: int,
    ) -> RunStats:
        source_counts = dict(Counter(record.source for record in records))
        top_tags = Counter(tag for record in records for tag in record.tags).most_common(12)
        return RunStats(
            total_urls_found=total_urls_found,
            processed_urls=processed_urls,
            saved_articles=len(records),
            skipped_by_date=skipped_by_date,
            skipped_empty_text=skipped_empty_text,
            skipped_failed_parse=skipped_failed_parse,
            source_counts=source_counts,
            top_tags=top_tags,
        )

    def _sort_records(self, records: list[ArticleRecord]) -> list[ArticleRecord]:
        def sort_key(record: ArticleRecord) -> tuple[datetime, str]:
            parsed = self.parse_date_safe(record.published_at) or datetime.min
            return parsed, record.title.lower()

        return sorted(records, key=sort_key, reverse=True)

    def run(self, settings: SearchSettings) -> tuple[list[ArticleRecord], RunStats]:
        records: list[ArticleRecord] = []
        skipped_by_date = 0
        skipped_empty_text = 0
        skipped_failed_parse = 0
        processed_urls = 0
        skipped_by_exclude = 0
        skipped_by_relevance = 0
        total = 0
        self.last_stop_mode = None

        try:
            hits = self.search_article_hits(settings)
            total = len(hits)
        except ParserStopRequested as stop_exc:
            self.last_stop_mode = stop_exc.mode
            self.log("Остановка получена на этапе поиска ссылок.")
            stats = self._build_stats(
                records=[],
                total_urls_found=0,
                processed_urls=0,
                skipped_by_date=0,
                skipped_empty_text=0,
                skipped_failed_parse=0,
            )
            return [], stats

        query_phrases = self.split_keywords(settings.keyword)
        keyword_terms: list[str] = []
        for phrase in query_phrases:
            keyword_terms.extend(self.url_keyword_aliases(phrase))
            keyword_terms.extend(self.search_query_variants(phrase))
        keyword_terms = [term.lower() for term in self.deduplicate(keyword_terms) if term.strip()]
        exclude_terms = [self.lemmatize_keyword(word).lower() for word in settings.exclude_words if word.strip()]
        hit_map = {hit.url: hit.matched_keywords for hit in hits}

        def parse_job(url: str) -> tuple[str, Optional[ArticleRecord], Optional[Exception]]:
            try:
                return url, self.parse_article_content(url), None
            except Exception as exc:
                return url, None, exc

        max_workers = max(1, min(settings.max_workers, total or 1, 6))
        self.log(f"Параллельный разбор: {max_workers} потока(ов)")

        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(parse_job, hit.url): (index, hit.url)
                    for index, hit in enumerate(hits, start=1)
                }
                for future in as_completed(future_map):
                    self._ensure_not_cancelled()
                    index, url = future_map[future]
                    self.log(f"[{index}/{total}] Обработка: {url}")
                    parsed_url, article, error = future.result()

                    if error is not None:
                        self.log(f"Ошибка разбора {parsed_url}: {error}")
                        skipped_failed_parse += 1
                        processed_urls += 1
                        self.progress_callback(processed_urls, total)
                        continue

                    if not article:
                        skipped_failed_parse += 1
                        processed_urls += 1
                        self.progress_callback(processed_urls, total)
                        continue

                    article.matched_keywords = hit_map.get(parsed_url, []).copy()

                    article_date = self.parse_date_safe(article.published_at)
                    if article_date and not (settings.start_date <= article_date <= settings.end_date):
                        self.log(f"Пропуск по дате: {parsed_url}")
                        skipped_by_date += 1
                        processed_urls += 1
                        self.progress_callback(processed_urls, total)
                        continue

                    searchable_text = f"{article.title}\n{article.excerpt}\n{article.text}".lower()
                    searchable_lemmas = self.lemmatize_keyword(searchable_text)
                    if exclude_terms and any(term and term in searchable_lemmas for term in exclude_terms):
                        self.log(f"Пропуск по минус-словам: {parsed_url}")
                        skipped_by_exclude += 1
                        processed_urls += 1
                        self.progress_callback(processed_urls, total)
                        continue

                    if settings.require_keyword_match and not any(term in searchable_text or term in searchable_lemmas for term in keyword_terms):
                        self.log(f"Пропуск по релевантности: {parsed_url}")
                        skipped_by_relevance += 1
                        processed_urls += 1
                        self.progress_callback(processed_urls, total)
                        continue

                    is_blocked_tj = article.source == "t-j" and "HTTP 401" in (article.title + article.text)
                    if not is_blocked_tj and len((article.text or "").strip()) < settings.min_text_length:
                        self.log(f"Пропуск по длине текста: {parsed_url}")
                        skipped_empty_text += 1
                        processed_urls += 1
                        self.progress_callback(processed_urls, total)
                        continue

                    records.append(article)
                    processed_urls += 1
                    self.progress_callback(processed_urls, total)
        except ParserStopRequested as stop_exc:
            self.last_stop_mode = stop_exc.mode
            self.log("Сбор остановлен. Подготавливаю текущее состояние результатов.")

        if skipped_by_exclude or skipped_by_relevance:
            self.log(f"Дополнительно исключено: минус-слова {skipped_by_exclude}, релевантность {skipped_by_relevance}")
        records = self._sort_records(records)
        self.log(f"Распарсено статей с текстом: {len(records)}")
        stats = self._build_stats(
            records=records,
            total_urls_found=total,
            processed_urls=processed_urls,
            skipped_by_date=skipped_by_date,
            skipped_empty_text=skipped_empty_text,
            skipped_failed_parse=skipped_failed_parse,
        )
        return records, stats
