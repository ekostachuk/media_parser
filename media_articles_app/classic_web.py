from __future__ import annotations

import html
import os
import re
import socket
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd

from .exporter import save_results
from .models import ArticleRecord, RunArtifacts, RunStats, SearchSettings
from .parser import SUPPORTED_SOURCES, MediaArticlesParser

APP_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = APP_ROOT / "output"

LAST_RUN: dict[str, Any] = {
    "status": "Ожидает запуска",
    "summary": "Заполните форму и нажмите «Запустить сбор».",
    "logs": [],
    "records": [],
    "stats": None,
    "artifacts": None,
    "running": False,
    "history": [],
    "form": {
        "keyword": "стартап",
        "start_date": "2025-01-01",
        "end_date": "2026-12-31",
        "per_source_limit": "20",
        "min_text_length": "800",
        "exclude_words": "",
        "require_keyword_match": "",
        "sources": list(SUPPORTED_SOURCES.keys()),
    },
}
RUN_LOCK = threading.Lock()
RUN_CONTROL: dict[str, Any] = {
    "stop_mode": None,
}


def _pick_server_port() -> int:
    explicit = os.getenv("MEDIA_ARTICLES_PORT") or os.getenv("MEDIA_ARTICLES_CLASSIC_PORT")
    if explicit:
        return int(explicit)

    for candidate in (7870, 7871, 7872, 8899, 8900, 8901, 8902):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", candidate))
            except OSError:
                continue
            return candidate
    raise RuntimeError("Не удалось подобрать свободный порт для локального интерфейса.")


def _escape(value: object) -> str:
    return html.escape(str(value or ""), quote=True)


def _parse_date(value: str, fallback: str) -> datetime:
    value = (value or fallback).strip()
    return datetime.fromisoformat(value)


def _requested_stop_mode() -> str | None:
    with RUN_LOCK:
        return RUN_CONTROL.get("stop_mode")


def _records_table(records: list[ArticleRecord]) -> str:
    if not records:
        return '<div class="empty">Пока нет собранных статей.</div>'

    rows = []
    for index, record in enumerate(records[:100]):
        rows.append(
            "<tr>"
            f"<td>{_escape(record.source)}</td>"
            f"<td>{_escape(record.published_at)}</td>"
            f"<td><a href='{_escape(record.url)}' target='_blank'>{_escape(record.title)}</a><br><a class='small-link' href='/article?idx={index}'>текст</a></td>"
            f"<td>{_escape(', '.join(record.matched_keywords))}</td>"
            f"<td>{_escape(record.author)}</td>"
            f"<td>{_escape(', '.join(record.tags[:6]))}</td>"
            f"<td>{len(record.text or '')}</td>"
            "</tr>"
        )

    return (
        "<div class='table-wrap'><table>"
        "<thead><tr><th>Источник</th><th>Дата</th><th>Заголовок</th><th>Найдено по</th><th>Автор</th><th>Теги</th><th>Текст</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _top_words_html(records: list[ArticleRecord]) -> str:
    stop_words = {
        "это", "как", "для", "что", "или", "при", "его", "она", "они", "уже", "еще", "ещё", "все", "всё",
        "the", "and", "with", "this", "that", "from", "http", "https", "image", "nbsp",
    }
    counter: dict[str, int] = {}
    for record in records:
        for word in re.findall(r"[а-яёa-z]{4,}", (record.title + " " + record.text).lower()):
            if word in stop_words:
                continue
            counter[word] = counter.get(word, 0) + 1
    top = sorted(counter.items(), key=lambda item: item[1], reverse=True)[:20]
    if not top:
        return "<div class='empty'>Пока нет слов для анализа.</div>"
    return "<div class='chips'>" + "".join(f"<span>{_escape(word)} · {count}</span>" for word, count in top) + "</div>"


def _history_html() -> str:
    history = LAST_RUN.get("history", [])
    if not history:
        return "<div class='empty'>История появится после первого запуска.</div>"
    rows = []
    for item in list(history)[-8:][::-1]:
        rows.append(
            "<tr>"
            f"<td>{_escape(item.get('time'))}</td>"
            f"<td>{_escape(item.get('keyword'))}</td>"
            f"<td>{_escape(', '.join(item.get('sources', [])))}</td>"
            f"<td>{_escape(item.get('saved'))}</td>"
            f"<td>{_escape(item.get('folder'))}</td>"
            "</tr>"
        )
    return (
        "<div class='table-wrap'><table>"
        "<thead><tr><th>Время</th><th>Запрос</th><th>Источники</th><th>Статей</th><th>Папка</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _stats_html(stats: RunStats | None) -> str:
    if stats is None:
        return """
        <div class="metrics">
          <div class="metric"><span>0</span><p>Сохранено статей</p></div>
          <div class="metric"><span>0</span><p>Найдено URL</p></div>
          <div class="metric"><span>0</span><p>Ошибок разбора</p></div>
        </div>
        """

    sources = "".join(f"<li>{_escape(source)}: {count}</li>" for source, count in sorted(stats.source_counts.items()))
    tags = "".join(f"<li>{_escape(tag)}: {count}</li>" for tag, count in stats.top_tags[:8])
    return f"""
    <div class="metrics">
      <div class="metric"><span>{stats.saved_articles}</span><p>Сохранено статей</p></div>
      <div class="metric"><span>{stats.total_urls_found}</span><p>Найдено URL</p></div>
      <div class="metric"><span>{stats.skipped_failed_parse}</span><p>Ошибок разбора</p></div>
    </div>
    <div class="split">
      <div class="mini-card"><h3>Источники</h3><ul>{sources or '<li>Нет данных</li>'}</ul></div>
      <div class="mini-card"><h3>Теги</h3><ul>{tags or '<li>Нет данных</li>'}</ul></div>
      <div class="mini-card"><h3>Фильтры</h3><ul>
        <li>Пропущено по дате: {stats.skipped_by_date}</li>
        <li>Короткий текст: {stats.skipped_empty_text}</li>
        <li>Обработано URL: {stats.processed_urls}</li>
      </ul></div>
    </div>
    """


def _download_link(path: Path | None, label: str) -> str:
    if not path:
        return f"<span class='file disabled'>{label}</span>"
    encoded = urllib.parse.quote(str(path))
    return f"<a class='file' href='/download?path={encoded}'>{label}</a>"


def _render_page(params: dict[str, str] | None = None) -> bytes:
    params = params or {}
    stored_form = LAST_RUN.get("form", {})
    keyword = params.get("keyword") or stored_form.get("keyword", "стартап")
    start_date = params.get("start_date") or stored_form.get("start_date", "2025-01-01")
    end_date = params.get("end_date") or stored_form.get("end_date", "2026-12-31")
    per_source_limit = params.get("per_source_limit") or stored_form.get("per_source_limit", "20")
    min_text_length = params.get("min_text_length") or stored_form.get("min_text_length", "800")
    exclude_words = params.get("exclude_words") or stored_form.get("exclude_words", "")
    require_keyword_match = params.get("require_keyword_match") or stored_form.get("require_keyword_match", "")
    if "sources" in params:
        selected_sources = params["sources"].split(",")
    else:
        selected_sources = stored_form.get("sources", list(SUPPORTED_SOURCES.keys()))
    artifacts: RunArtifacts | None = LAST_RUN.get("artifacts")

    source_checks = []
    for source in SUPPORTED_SOURCES:
        checked = "checked" if source in selected_sources else ""
        source_checks.append(
            f"<label class='check'><input type='checkbox' name='sources' value='{source}' {checked}> {source}</label>"
        )

    files = ""
    if artifacts:
        files = (
            _download_link(artifacts.xlsx_path, "XLSX")
            + _download_link(artifacts.csv_path, "CSV")
            + _download_link(artifacts.json_path, "JSON")
            + _download_link(artifacts.corpus_path, "TXT корпус")
            + _download_link(artifacts.summary_path, "MD сводка")
        )
    else:
        files = "<span class='muted'>Файлы появятся после запуска.</span>"

    stop_actions = ""
    if LAST_RUN.get("running"):
        stop_actions = """
        <div class="actions" style="margin-top:12px">
          <form method="post" action="/stop" style="display:inline">
            <input type="hidden" name="mode" value="discard">
            <button type="submit" class="danger">Остановить без сохранения</button>
          </form>
          <form method="post" action="/stop" style="display:inline">
            <input type="hidden" name="mode" value="save">
            <button type="submit" class="soft">Остановить и сохранить прогресс</button>
          </form>
        </div>
        """

    logs = "\n".join(LAST_RUN.get("logs", []))[-12000:]
    refresh = '<meta http-equiv="refresh" content="3">' if LAST_RUN.get("running") else ""
    html_page = f"""
    <!doctype html>
    <html lang="ru">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      {refresh}
      <title>Media Articles Parser</title>
      <style>
        :root {{
          --ink: #102033;
          --muted: #64748b;
          --line: rgba(148, 163, 184, .26);
          --brand: #0f766e;
          --brand-2: #0891b2;
          --paper: rgba(255,255,255,.84);
        }}
        * {{ box-sizing: border-box; }}
        body {{
          margin: 0;
          font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          color: var(--ink);
          background:
            radial-gradient(circle at 0 0, rgba(16,185,129,.16), transparent 28%),
            radial-gradient(circle at 100% 0, rgba(8,145,178,.14), transparent 24%),
            linear-gradient(180deg, #f8fbfa, #eef5f7);
        }}
        .wrap {{ max-width: 1220px; margin: 0 auto; padding: 24px; }}
        .hero {{
          border: 1px solid var(--line);
          border-radius: 30px;
          padding: 26px;
          background: linear-gradient(135deg, rgba(255,255,255,.94), rgba(240,249,255,.86));
          box-shadow: 0 24px 60px rgba(15,23,42,.08);
        }}
        .eyebrow {{ color: var(--brand); font-weight: 800; letter-spacing: .12em; text-transform: uppercase; font-size: 12px; }}
        h1 {{ margin: 8px 0 10px; font-size: clamp(34px, 5vw, 54px); line-height: .98; }}
        .hero p {{ max-width: 820px; color: #334155; }}
        .grid {{ display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(320px, .85fr); gap: 16px; margin-top: 16px; }}
        .card {{
          border: 1px solid var(--line);
          border-radius: 24px;
          padding: 18px;
          background: var(--paper);
          box-shadow: 0 14px 34px rgba(15,23,42,.05);
        }}
        label {{ display: block; font-weight: 700; margin: 12px 0 6px; }}
        input[type=text], input[type=number], textarea {{
          width: 100%;
          padding: 12px 13px;
          border: 1px solid var(--line);
          border-radius: 14px;
          font-size: 15px;
          background: white;
        }}
        textarea {{ min-height: 108px; resize: vertical; }}
        .field-note {{ margin-top: 6px; color: var(--muted); font-size: 13px; line-height: 1.4; }}
        .row {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
        .checks {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }}
        .check {{ display: inline-flex; gap: 8px; align-items: center; padding: 9px 11px; border: 1px solid var(--line); border-radius: 999px; background: white; margin: 0; font-weight: 600; }}
        .actions {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 16px; }}
        button, .preset {{
          border: 0;
          border-radius: 14px;
          padding: 12px 16px;
          font-weight: 800;
          cursor: pointer;
          text-decoration: none;
        }}
        button {{ background: linear-gradient(135deg, var(--brand), var(--brand-2)); color: white; }}
        .danger {{ background: linear-gradient(135deg, #b91c1c, #dc2626); color: white; }}
        .soft {{ background: linear-gradient(135deg, #9a3412, #ea580c); color: white; }}
        .preset {{ color: var(--brand); background: rgba(15,118,110,.09); display: inline-block; margin: 5px 4px 0 0; }}
        .status {{ white-space: pre-wrap; color: #334155; line-height: 1.45; }}
        .metrics {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
        .metric {{ border: 1px solid var(--line); border-radius: 18px; padding: 14px; background: white; }}
        .metric span {{ font-size: 34px; font-weight: 900; color: var(--brand); }}
        .metric p {{ margin: 5px 0 0; color: var(--muted); }}
        .split {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 10px; }}
        .mini-card {{ border: 1px solid var(--line); border-radius: 18px; padding: 14px; background: white; }}
        .mini-card h3 {{ margin: 0 0 8px; }}
        .mini-card ul {{ margin: 0; padding-left: 18px; color: #475569; }}
        .files {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }}
        .file {{ padding: 9px 12px; border-radius: 999px; background: #e6f7f4; color: var(--brand); text-decoration: none; font-weight: 800; }}
        .disabled, .muted {{ color: var(--muted); }}
        pre {{ max-height: 340px; overflow: auto; background: #0f172a; color: #dbeafe; padding: 14px; border-radius: 18px; }}
        .table-wrap {{ overflow-x: auto; }}
        table {{ border-collapse: collapse; width: 100%; background: white; border-radius: 18px; overflow: hidden; }}
        th, td {{ padding: 11px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; vertical-align: top; }}
        th {{ background: #f1f5f9; }}
        .empty {{ color: var(--muted); padding: 18px; border: 1px dashed var(--line); border-radius: 18px; }}
        .small-link {{ font-size: 12px; color: var(--brand); }}
        .chips {{ display: flex; gap: 8px; flex-wrap: wrap; }}
        .chips span {{ border-radius: 999px; background: #eefbf8; color: #0f766e; padding: 8px 10px; font-weight: 700; }}
        @media (max-width: 900px) {{ .grid, .row, .metrics, .split {{ grid-template-columns: 1fr; }} }}
      </style>
    </head>
    <body>
      <main class="wrap">
        <section class="hero">
          <div class="eyebrow">Local Research Workspace</div>
          <h1>Media Articles Parser</h1>
          <p>Универсальный локальный инструмент для медиа-исследований: поддерживает несколько запросов сразу, сохраняет полный текст статей и показывает, каким именно запросом была найдена каждая публикация.</p>
        </section>

        <section class="grid">
          <form class="card" method="post" action="/run">
            <label>Поисковые запросы</label>
            <textarea name="keyword" placeholder="Например: стартап, искусственный интеллект&#10;финтех">{_escape(keyword)}</textarea>
            <div class="field-note">Можно вводить несколько слов или фраз через запятую, точку с запятой или с новой строки. Для каждого результата сохраняется, по какому запросу он был найден.</div>
            <div class="row">
              <div><label>Дата от</label><input type="text" name="start_date" value="{_escape(start_date)}"></div>
              <div><label>Дата до</label><input type="text" name="end_date" value="{_escape(end_date)}"></div>
            </div>
            <div class="row">
              <div><label>Максимум ссылок на источник</label><input type="number" name="per_source_limit" min="1" max="100" value="{_escape(per_source_limit)}"></div>
              <div><label>Минимальная длина текста</label><input type="number" name="min_text_length" min="0" max="10000" value="{_escape(min_text_length)}"></div>
            </div>
            <label>Минус-слова</label>
            <input type="text" name="exclude_words" value="{_escape(exclude_words)}" placeholder="Например: вакансия, курс, реклама">
            <label class="check" style="margin-top:12px"><input type="checkbox" name="require_keyword_match" value="1" {'checked' if require_keyword_match else ''}> Оставлять только статьи, где ключевой термин найден в тексте/описании</label>
            <label>Источники</label>
            <div class="checks">{''.join(source_checks)}</div>
            <div class="actions"><button type="submit" {'disabled' if LAST_RUN.get('running') else ''}>Запустить сбор</button></div>
            <div style="margin-top:16px">
              <a class="preset" href="/?keyword=стартап, венчур, инвестиции&start_date=2025-01-01&end_date=2026-12-31&per_source_limit=20&min_text_length=800&sources=vc.ru,habr.com,cnews.ru,rbc.ru,t-j.ru,dzen.ru">Стартапы</a>
              <a class="preset" href="/?keyword=искусственный интеллект, нейросети, llm&start_date=2025-01-01&end_date=2026-12-31&per_source_limit=20&min_text_length=1000&sources=vc.ru,habr.com,rbc.ru,dzen.ru">ИИ</a>
              <a class="preset" href="/?keyword=финтех, цифровой банк, платежи&start_date=2025-01-01&end_date=2026-12-31&per_source_limit=15&min_text_length=900&sources=vc.ru,cnews.ru,t-j.ru,rbc.ru">Финтех</a>
            </div>
          </form>

          <aside class="card">
            <h2>Статус</h2>
            <div class="status">{_escape(LAST_RUN.get('status'))}</div>
            <p class="status">{_escape(LAST_RUN.get('summary'))}</p>
            {stop_actions}
            <h2>Файлы</h2>
            <div class="files">{files}</div>
          </aside>
        </section>

        <section class="card" style="margin-top:16px">
          <h2>Обзор запуска</h2>
          {_stats_html(LAST_RUN.get('stats'))}
        </section>

        <section class="card" style="margin-top:16px">
          <h2>Результаты</h2>
          {_records_table(LAST_RUN.get('records', []))}
        </section>

        <section class="card" style="margin-top:16px">
          <h2>Топ-слова корпуса</h2>
          {_top_words_html(LAST_RUN.get('records', []))}
        </section>

        <section class="card" style="margin-top:16px">
          <h2>История запусков</h2>
          {_history_html()}
        </section>

        <section class="card" style="margin-top:16px">
          <h2>Лог</h2>
          <pre>{_escape(logs)}</pre>
        </section>
      </main>
    </body>
    </html>
    """
    return html_page.encode("utf-8")


def _run_pipeline(form: dict[str, list[str]]) -> None:
    keyword = (form.get("keyword") or [""])[0].strip()
    selected_sources = form.get("sources") or []
    if not keyword:
        raise ValueError("Введите ключевую фразу.")
    if not selected_sources:
        raise ValueError("Выберите хотя бы один источник.")

    logs: list[str] = []
    form_state = {
        "keyword": keyword,
        "start_date": (form.get("start_date") or ["2025-01-01"])[0],
        "end_date": (form.get("end_date") or ["2026-12-31"])[0],
        "per_source_limit": (form.get("per_source_limit") or ["20"])[0],
        "min_text_length": (form.get("min_text_length") or ["800"])[0],
        "exclude_words": (form.get("exclude_words") or [""])[0],
        "require_keyword_match": (form.get("require_keyword_match") or [""])[0],
        "sources": selected_sources,
    }
    with RUN_LOCK:
        RUN_CONTROL["stop_mode"] = None
        LAST_RUN.update(
            {
                "status": "Выполняется",
                "summary": "Идёт поиск и парсинг статей. Страница будет обновляться автоматически.",
                "logs": logs,
                "records": [],
                "stats": None,
                "artifacts": None,
                "running": True,
                "form": form_state,
            }
        )

    run_dir = OUTPUT_ROOT / time.strftime("%Y%m%d_%H%M%S")
    settings = SearchSettings(
        keyword=keyword,
        start_date=_parse_date((form.get("start_date") or ["2025-01-01"])[0], "2025-01-01"),
        end_date=_parse_date((form.get("end_date") or ["2026-12-31"])[0], "2026-12-31"),
        sources=selected_sources,
        per_source_limit=int((form.get("per_source_limit") or ["20"])[0]),
        min_text_length=int((form.get("min_text_length") or ["800"])[0]),
        output_dir=run_dir,
        exclude_words=[
            item.strip()
            for item in (form.get("exclude_words") or [""])[0].split(",")
            if item.strip()
        ],
        require_keyword_match=bool((form.get("require_keyword_match") or [""])[0]),
        max_workers=min(6, max(2, (os.cpu_count() or 4) // 2)),
    )

    parser = MediaArticlesParser(
        log_callback=logs.append,
        progress_callback=lambda current, total: logs.append(f"Прогресс: {current}/{total}"),
        stop_callback=_requested_stop_mode,
    )
    try:
        records, stats = parser.run(settings)
        stop_mode = parser.last_stop_mode
        should_save = stop_mode in {None, "save"}
        artifacts = save_results(records, run_dir, stats, settings.keyword) if should_save else None
        with RUN_LOCK:
            history = LAST_RUN.setdefault("history", [])
            if should_save:
                history.append(
                    {
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "keyword": settings.keyword,
                        "sources": selected_sources,
                        "saved": len(records),
                        "folder": str(run_dir),
                    }
                )
            if stop_mode == "save":
                status = "Остановлено с сохранением"
                summary = f"Сбор остановлен пользователем. Сохранено статей: {len(records)}. Папка: {run_dir}"
            elif stop_mode == "discard":
                status = "Остановлено без сохранения"
                summary = f"Сбор остановлен пользователем. Сохранение файлов отменено. Собрано к моменту остановки: {len(records)} статей."
            else:
                status = "Завершено"
                summary = f"Собрано статей: {len(records)}. Папка: {run_dir}"
            LAST_RUN.update(
                {
                    "status": status,
                    "summary": summary,
                    "records": records,
                    "stats": stats,
                    "artifacts": artifacts,
                    "running": False,
                }
            )
    except Exception as exc:
        logs.append(f"Ошибка: {exc}")
        with RUN_LOCK:
            LAST_RUN.update(
                {
                    "status": "Ошибка",
                    "summary": str(exc),
                    "running": False,
                }
            )
    finally:
        with RUN_LOCK:
            RUN_CONTROL["stop_mode"] = None
        parser.close()


def _start_pipeline_background(form: dict[str, list[str]]) -> None:
    with RUN_LOCK:
        if LAST_RUN.get("running"):
            LAST_RUN["summary"] = "Сбор уже выполняется. Дождитесь завершения текущего запуска."
            return
        RUN_CONTROL["stop_mode"] = None
        LAST_RUN["form"] = {
            "keyword": (form.get("keyword") or [""])[0].strip(),
            "start_date": (form.get("start_date") or ["2025-01-01"])[0],
            "end_date": (form.get("end_date") or ["2026-12-31"])[0],
            "per_source_limit": (form.get("per_source_limit") or ["20"])[0],
            "min_text_length": (form.get("min_text_length") or ["800"])[0],
            "exclude_words": (form.get("exclude_words") or [""])[0],
            "require_keyword_match": (form.get("require_keyword_match") or [""])[0],
            "sources": form.get("sources") or [],
        }

    thread = threading.Thread(target=_run_pipeline, args=(form,), daemon=True)
    thread.start()


def _request_stop(mode: str) -> None:
    normalized = "save" if mode == "save" else "discard"
    with RUN_LOCK:
        if not LAST_RUN.get("running"):
            LAST_RUN["summary"] = "Сейчас нет активного сбора для остановки."
            return
        RUN_CONTROL["stop_mode"] = normalized
        if normalized == "save":
            LAST_RUN["status"] = "Останавливаем с сохранением"
            LAST_RUN["summary"] = "Останавливаю сбор и сохраняю уже собранные статьи. Это может занять несколько секунд."
        else:
            LAST_RUN["status"] = "Останавливаем без сохранения"
            LAST_RUN["summary"] = "Останавливаю сбор без сохранения файлов. Дождитесь завершения текущего шага."


class ClassicHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/download":
            self._serve_download(parsed)
            return
        if parsed.path == "/article":
            self._serve_article(parsed)
            return

        params = {key: values[-1] for key, values in urllib.parse.parse_qs(parsed.query).items()}
        self._send_html(_render_page(params))

    def do_POST(self) -> None:
        if self.path not in {"/run", "/stop"}:
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        form = urllib.parse.parse_qs(raw)
        if self.path == "/stop":
            _request_stop((form.get("mode") or ["discard"])[0])
            self._redirect("/")
            return
        try:
            _start_pipeline_background(form)
        except Exception as exc:
            LAST_RUN.update({"status": "Ошибка", "summary": str(exc)})
        self._redirect("/")

    def _serve_download(self, parsed: urllib.parse.ParseResult) -> None:
        raw_path = urllib.parse.parse_qs(parsed.query).get("path", [""])[0]
        path = Path(raw_path).resolve()
        output_root = OUTPUT_ROOT.resolve()
        if output_root not in path.parents and path != output_root:
            self.send_error(403)
            return
        if not path.exists() or not path.is_file():
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        fallback_name = path.name.encode("ascii", "ignore").decode("ascii") or "download"
        encoded_name = urllib.parse.quote(path.name)
        self.send_header(
            "Content-Disposition",
            f"attachment; filename=\"{fallback_name}\"; filename*=UTF-8''{encoded_name}",
        )
        self.end_headers()
        with path.open("rb") as file:
            self.wfile.write(file.read())

    def _serve_article(self, parsed: urllib.parse.ParseResult) -> None:
        idx_raw = urllib.parse.parse_qs(parsed.query).get("idx", ["0"])[0]
        try:
            idx = int(idx_raw)
        except ValueError:
            self.send_error(400)
            return
        records = LAST_RUN.get("records", [])
        if idx < 0 or idx >= len(records):
            self.send_error(404)
            return
        record: ArticleRecord = records[idx]
        content = f"""
        <!doctype html><html lang="ru"><head><meta charset="utf-8"><title>{_escape(record.title)}</title>
        <style>body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:900px;margin:32px auto;padding:0 18px;line-height:1.65;color:#102033}} a{{color:#0f766e}} pre{{white-space:pre-wrap;background:#f8fafc;border:1px solid #e2e8f0;border-radius:18px;padding:18px}}</style>
        </head><body><p><a href="/">← назад</a></p><h1>{_escape(record.title)}</h1><p><strong>{_escape(record.source)}</strong> · <a href="{_escape(record.url)}" target="_blank">оригинал</a></p><p><strong>Найдено по:</strong> {_escape(', '.join(record.matched_keywords) or '—')}</p><pre>{_escape(record.text)}</pre></body></html>
        """.encode("utf-8")
        self._send_html(content)

    def _send_html(self, content: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _redirect(self, location: str) -> None:
        self.send_response(303)
        self.send_header("Location", location)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


def launch_classic_app() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    port = _pick_server_port()
    url = f"http://localhost:{port}"
    server = ThreadingHTTPServer(("0.0.0.0", port), ClassicHandler)
    print(f"Media Articles Parser classic UI стартует на {url}")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    server.serve_forever()
