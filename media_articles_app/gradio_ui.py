from __future__ import annotations

import queue
import threading
import time
from datetime import datetime
import os
import socket
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from .exporter import save_results
from .models import ArticleRecord, RunStats, SearchSettings
from .parser import SUPPORTED_SOURCES, MediaArticlesParser

APP_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = APP_ROOT / "output"
RUN_CONTROL = {"stop_event": threading.Event()}
APP_THEME = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="cyan",
    neutral_hue="slate",
)
APP_CSS = """
body {
    background:
        radial-gradient(circle at top left, rgba(22, 163, 74, 0.10), transparent 24%),
        radial-gradient(circle at top right, rgba(14, 165, 233, 0.10), transparent 22%),
        linear-gradient(180deg, #f7fbfa 0%, #f4f7fb 48%, #eef4f7 100%);
}
.gradio-container {
    max-width: 1280px !important;
}
.app-shell {
    max-width: 1240px;
    margin: 0 auto;
}
.hero-panel {
    padding: 24px 26px 22px 26px;
    border-radius: 30px;
    background:
        radial-gradient(circle at top left, rgba(16, 185, 129, 0.18), transparent 34%),
        radial-gradient(circle at bottom right, rgba(6, 182, 212, 0.14), transparent 30%),
        linear-gradient(135deg, rgba(255,255,255,0.98), rgba(240,249,255,0.95));
    border: 1px solid rgba(148, 163, 184, 0.24);
    box-shadow: 0 24px 60px rgba(15, 23, 42, 0.08);
    margin-bottom: 14px;
}
.eyebrow {
    letter-spacing: 0.12em;
    text-transform: uppercase;
    font-size: 0.78rem;
    color: #0f766e;
    margin: 0 0 10px 0;
    font-weight: 700;
}
.hero-title {
    margin: 0;
    font-size: 2.8rem;
    line-height: 1.02;
    color: #0f172a;
}
.hero-copy {
    margin: 12px 0 18px 0;
    max-width: 860px;
    color: #334155;
    font-size: 1rem;
}
.hero-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
}
.hero-chip {
    background: rgba(255,255,255,0.72);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 18px;
    padding: 12px 14px;
}
.hero-chip strong {
    display: block;
    color: #0f172a;
    margin-bottom: 4px;
}
.surface-card {
    border: 1px solid rgba(148, 163, 184, 0.20) !important;
    border-radius: 24px !important;
    box-shadow: 0 14px 34px rgba(15, 23, 42, 0.05);
    background: rgba(255,255,255,0.82) !important;
}
.hint-card {
    border-radius: 20px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: linear-gradient(180deg, rgba(255,255,255,0.96), rgba(248,250,252,0.92));
    padding: 14px 16px;
    color: #334155;
}
.analytics-shell {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin: 6px 0 10px 0;
}
.analytics-card {
    border-radius: 20px;
    padding: 16px;
    border: 1px solid rgba(148, 163, 184, 0.18);
    background: rgba(255,255,255,0.84);
}
.analytics-card h3 {
    margin: 0 0 8px 0;
    font-size: 0.95rem;
    color: #0f172a;
}
.metric-value {
    font-size: 2rem;
    line-height: 1;
    font-weight: 700;
    color: #0f766e;
    margin: 4px 0 8px 0;
}
.analytics-list {
    margin: 0;
    padding-left: 18px;
    color: #475569;
}
.analytics-list li {
    margin: 4px 0;
}
.section-label {
    margin: 6px 0 10px 2px;
    color: #334155;
    font-weight: 600;
}
.panel-gap {
    gap: 14px;
}
@media (max-width: 900px) {
    .hero-strip,
    .analytics-shell {
        grid-template-columns: 1fr;
    }
    .hero-title {
        font-size: 2.15rem;
    }
}
"""


def _records_to_dataframe(records: list[ArticleRecord]) -> pd.DataFrame:
    rows = [
        {
            "Источник": record.source,
            "Дата": record.published_at,
            "Заголовок": record.title,
            "Автор": record.author,
            "Краткое описание": record.excerpt,
            "Теги": ", ".join(record.tags),
            "Просмотры": record.views,
            "Комментарии": record.comments_count,
            "URL": record.url,
            "Длина текста": len(record.text or ""),
        }
        for record in records
    ]
    return pd.DataFrame(rows)


def _stats_to_html(stats: RunStats | None) -> str:
    if stats is None:
        return """
        <div class="analytics-shell">
          <div class="analytics-card">
            <h3>Результат запуска</h3>
            <div class="metric-value">0</div>
            <ul class="analytics-list">
              <li>После выполнения здесь появится число сохранённых статей.</li>
              <li>Можно сразу оценить, дал ли запрос хороший корпус.</li>
            </ul>
          </div>
          <div class="analytics-card">
            <h3>По источникам</h3>
            <ul class="analytics-list">
              <li>Пока нет данных.</li>
              <li>После запуска увидишь распределение по медиа.</li>
            </ul>
          </div>
          <div class="analytics-card">
            <h3>Теги и шум</h3>
            <ul class="analytics-list">
              <li>Появятся частые теги и статистика пропусков.</li>
              <li>Это помогает быстро подстроить фильтры.</li>
            </ul>
          </div>
        </div>
        """

    sources = "".join(
        f"<li><strong>{source}</strong>: {count}</li>"
        for source, count in sorted(stats.source_counts.items())
    ) or "<li>Нет сохранённых статей</li>"
    tags = "".join(
        f"<li><strong>{tag}</strong>: {count}</li>"
        for tag, count in stats.top_tags[:6]
    ) or "<li>Теги не извлечены</li>"

    return f"""
    <div class="analytics-shell">
      <div class="analytics-card">
        <h3>Результат запуска</h3>
        <div class="metric-value">{stats.saved_articles}</div>
        <ul class="analytics-list">
          <li>Найдено URL: {stats.total_urls_found}</li>
          <li>Обработано URL: {stats.processed_urls}</li>
          <li>Ошибок разбора: {stats.skipped_failed_parse}</li>
        </ul>
      </div>
      <div class="analytics-card">
        <h3>По источникам</h3>
        <ul class="analytics-list">
          {sources}
        </ul>
      </div>
      <div class="analytics-card">
        <h3>Качество корпуса</h3>
        <ul class="analytics-list">
          <li>Пропущено по дате: {stats.skipped_by_date}</li>
          <li>Пропущено по длине текста: {stats.skipped_empty_text}</li>
          {tags}
        </ul>
      </div>
    </div>
    """


def _parse_date_input(value: str, field_name: str) -> datetime:
    try:
        return datetime.fromisoformat(value.strip())
    except Exception as exc:
        raise gr.Error(f"Поле '{field_name}' должно быть в формате YYYY-MM-DD.") from exc


def _status_text(stage: str, processed: int, total: int, found: int) -> str:
    if stage == "running":
        progress = f"{processed} из {total}" if total else "поиск ссылок"
        return f"Статус: выполняется\nПрогресс: {progress}\nСобрано статей: {found}"
    if stage == "done":
        return f"Статус: завершено\nСобрано статей: {found}"
    if stage == "error":
        return "Статус: ошибка"
    return "Статус: ожидание"


def run_pipeline_stream(
    keyword: str,
    start_date: str,
    end_date: str,
    per_source_limit: int,
    min_text_length: int,
    selected_sources: list[str],
):
    keyword = keyword.strip()
    if not keyword:
        raise gr.Error("Введите ключевую фразу.")
    if not selected_sources:
        raise gr.Error("Выберите хотя бы один источник.")

    start_dt = _parse_date_input(start_date, "Дата от")
    end_dt = _parse_date_input(end_date, "Дата до")
    if start_dt > end_dt:
        raise gr.Error("Дата начала не может быть позже даты окончания.")

    run_dir = OUTPUT_ROOT / time.strftime("%Y%m%d_%H%M%S")
    events: queue.Queue[tuple[str, Any]] = queue.Queue()
    records: list[ArticleRecord] = []
    logs: list[str] = []
    processed = 0
    total = 0
    stage = "running"
    stats: RunStats | None = None
    RUN_CONTROL["stop_event"] = threading.Event()

    settings = SearchSettings(
        keyword=keyword,
        start_date=start_dt,
        end_date=end_dt,
        sources=selected_sources,
        per_source_limit=int(per_source_limit),
        min_text_length=int(min_text_length),
        output_dir=run_dir,
    )

    def worker() -> None:
        parser = MediaArticlesParser(
            log_callback=lambda message: events.put(("log", message)),
            progress_callback=lambda current, overall: events.put(("progress", (current, overall))),
            stop_callback=lambda: RUN_CONTROL["stop_event"].is_set(),
        )
        try:
            found_records, found_stats = parser.run(settings)
            artifacts = save_results(found_records, run_dir, found_stats, settings.keyword)
            events.put(("done", (found_records, found_stats, artifacts)))
        except Exception as exc:
            events.put(("error", str(exc)))
        finally:
            parser.close()

    threading.Thread(target=worker, daemon=True).start()

    yield (
        _status_text(stage, processed, total, len(records)),
        "Запускаю поиск и подготовку источников.",
        "",
        pd.DataFrame(),
        _stats_to_html(stats),
        None,
        None,
        None,
        None,
        None,
    )

    while True:
        updated = False
        while True:
            try:
                event_name, payload = events.get_nowait()
            except queue.Empty:
                break

            updated = True
            if event_name == "log":
                logs.append(str(payload))
            elif event_name == "progress":
                processed, total = payload
            elif event_name == "done":
                records, stats, artifacts = payload
                stage = "done"
                yield (
                    _status_text(stage, processed or len(records), total, len(records)),
                    f"Сбор завершён. Файлы сохранены в {run_dir}",
                    "\n".join(logs),
                    _records_to_dataframe(records),
                    _stats_to_html(stats),
                    str(artifacts.xlsx_path),
                    str(artifacts.csv_path),
                    str(artifacts.json_path),
                    str(artifacts.corpus_path),
                    str(artifacts.summary_path),
                )
                return
            elif event_name == "error":
                stage = "error"
                logs.append(f"Ошибка: {payload}")
                yield (
                    _status_text(stage, processed, total, len(records)),
                    str(payload),
                    "\n".join(logs),
                    _records_to_dataframe(records),
                    _stats_to_html(stats),
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                return

        if updated:
            summary = "Ищу ссылки и разбираю статьи." if not total else f"Обрабатываю материалы: {processed} из {total}"
            yield (
                _status_text(stage, processed, total, len(records)),
                summary,
                "\n".join(logs),
                _records_to_dataframe(records),
                _stats_to_html(stats),
                None,
                None,
                None,
                None,
                None,
            )

        time.sleep(0.3)


def stop_pipeline() -> tuple[str, str]:
    RUN_CONTROL["stop_event"].set()
    return (
        "Остановка запрошена",
        "Текущий запуск получит сигнал остановки и завершится после ближайшего безопасного шага.",
    )


def _pick_server_port() -> int:
    explicit = os.getenv("MEDIA_ARTICLES_PORT") or os.getenv("GRADIO_SERVER_PORT")
    if explicit:
        return int(explicit)

    for candidate in (7862, 7863, 7864, 7865, 8899, 8900, 8901, 8902):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", candidate))
            except OSError:
                continue
            return candidate

    raise RuntimeError(
        "Не удалось подобрать свободный локальный порт. "
        "Закройте старые процессы приложения или запустите с MEDIA_ARTICLES_PORT=<порт>."
    )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Media Articles Parser") as demo:
        gr.HTML(
            """
            <div class="app-shell hero-panel">
              <p class="eyebrow">Local Research Workspace</p>
              <h1 class="hero-title">Media Articles Parser</h1>
              <p class="hero-copy">Собирайте статьи из нескольких медиа, быстро очищайте выдачу от шума и получайте аккуратный локальный корпус с аналитикой, экспортом и прозрачным логом процесса.</p>
              <div class="hero-strip">
                <div class="hero-chip">
                  <strong>Несколько источников</strong>
                  <span>vc.ru, Habr, CNews, РБК и Т-Ж в одном рабочем окне.</span>
                </div>
                <div class="hero-chip">
                  <strong>Управляемый поток</strong>
                  <span>Лог в реальном времени, безопасная остановка и фильтр по длине текста.</span>
                </div>
                <div class="hero-chip">
                  <strong>Готовые артефакты</strong>
                  <span>CSV, XLSX, JSON, TXT-корпус и markdown-сводка для анализа.</span>
                </div>
              </div>
            </div>
            """
        )

        with gr.Row(equal_height=False, elem_classes=["panel-gap"]):
            with gr.Column(scale=5, elem_classes=["surface-card"]):
                gr.Markdown("**Поисковый запрос**", elem_classes=["section-label"])
                keyword = gr.Textbox(
                    label="Ключевая фраза",
                    placeholder="Например: стартап, искусственный интеллект, финтех",
                    lines=1,
                )
                with gr.Row():
                    start_date = gr.Textbox(label="Дата от", value="2025-01-01")
                    end_date = gr.Textbox(label="Дата до", value="2026-12-31")
                gr.Markdown("**Параметры выборки**", elem_classes=["section-label"])
                per_source_limit = gr.Slider(
                    label="Максимум ссылок на источник",
                    minimum=5,
                    maximum=100,
                    step=5,
                    value=25,
                )
                min_text_length = gr.Slider(
                    label="Минимальная длина текста статьи",
                    minimum=200,
                    maximum=5000,
                    step=100,
                    value=800,
                )
                sources = gr.CheckboxGroup(
                    label="Источники",
                    choices=list(SUPPORTED_SOURCES.keys()),
                    value=list(SUPPORTED_SOURCES.keys()),
                )
                with gr.Row():
                    run_button = gr.Button("Запустить сбор", variant="primary", size="lg")
                    stop_button = gr.Button("Остановить", variant="secondary", size="lg")

                gr.Markdown("**Быстрый старт**", elem_classes=["section-label"])
                gr.Examples(
                    examples=[
                        ["стартап", "2025-01-01", "2026-12-31", 20, 900, list(SUPPORTED_SOURCES.keys())],
                        ["искусственный интеллект", "2025-01-01", "2026-12-31", 25, 1200, ["vc.ru", "habr.com", "rbc.ru"]],
                        ["финтех", "2025-01-01", "2026-12-31", 15, 1000, ["vc.ru", "cnews.ru", "t-j.ru"]],
                    ],
                    inputs=[keyword, start_date, end_date, per_source_limit, min_text_length, sources],
                    label="Быстрые сценарии",
                )

            with gr.Column(scale=4, elem_classes=["surface-card"]):
                gr.Markdown("**Статус и выгрузки**", elem_classes=["section-label"])
                status = gr.Textbox(label="Статус", value="Ожидает запуска", lines=3)
                summary = gr.Textbox(
                    label="Сводка",
                    value="После запуска здесь появится общий прогресс и путь к результатам.",
                    lines=4,
                )
                gr.Markdown(
                    """
                    <div class="hint-card">
                    <strong>Что получится на выходе</strong><br>
                    CSV, XLSX, JSON, текстовый корпус и markdown-сводка по источникам и тегам.
                    </div>
                    """
                )
                gr.Markdown("**Файлы результата**", elem_classes=["section-label"])
                xlsx_file = gr.File(label="XLSX", interactive=False)
                csv_file = gr.File(label="CSV", interactive=False)
                json_file = gr.File(label="JSON", interactive=False)
                corpus_file = gr.File(label="Корпус TXT", interactive=False)
                summary_file = gr.File(label="Сводка MD", interactive=False)

        gr.Markdown("**Обзор запуска**", elem_classes=["section-label"])
        analytics = gr.HTML(_stats_to_html(None))

        with gr.Tabs():
            with gr.Tab("Результаты"):
                table = gr.Dataframe(label="Предпросмотр результатов", interactive=False, wrap=True)
            with gr.Tab("Лог"):
                logs = gr.Textbox(label="Лог выполнения", lines=20, autoscroll=True)

        run_button.click(
            fn=run_pipeline_stream,
            inputs=[keyword, start_date, end_date, per_source_limit, min_text_length, sources],
            outputs=[status, summary, logs, table, analytics, xlsx_file, csv_file, json_file, corpus_file, summary_file],
            show_progress="full",
        )
        stop_button.click(fn=stop_pipeline, outputs=[status, summary])

    return demo.queue(default_concurrency_limit=1)


def launch_gradio_app() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    app = build_app()
    server_port = _pick_server_port()
    print(f"Media Articles Parser стартует на http://localhost:{server_port}")
    app.launch(
        server_name="0.0.0.0",
        server_port=server_port,
        inbrowser=False,
        share=False,
        theme=APP_THEME,
        css=APP_CSS,
    )
