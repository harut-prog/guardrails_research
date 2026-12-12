import argparse
import hmac
import html
import secrets
import sqlite3
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.core import MAX_TEXT_LENGTH, process
from gateway.fusion import ConsensusDetector
from gateway.horizon import HorizonDetector
from gateway.review_queue import ReviewQueue
from gateway.wolf import WolfDetector

STYLE = """<style>
:root{color-scheme:light;--ink:#17263d;--muted:#465a72;--line:#b8c5d5;--blue:#174b91;--surface:#fff}
*{box-sizing:border-box}body{margin:0;background:#eef2f6;color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 20px 64px}h1{font-size:2rem;line-height:1.2;margin:0 0 8px}
h2{font-size:1.2rem;line-height:1.3;margin:0 0 12px}p{margin:0 0 16px}.intro{max-width:70ch;color:var(--muted)}
.workspace{display:grid;grid-template-columns:minmax(220px,1fr) minmax(0,2fr);gap:24px;align-items:start;margin-top:28px}
.context,.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:24px}
.context p:last-child,.result p:last-child{margin-bottom:0}.context-value{white-space:pre-wrap;overflow-wrap:anywhere}
.caption{font-size:.875rem;font-weight:650;color:var(--muted);margin:0 0 4px}
.context .caption:not(:first-child){margin-top:22px}.field{margin-top:18px}
label{display:block;font-weight:650;margin-bottom:6px}textarea{display:block;width:100%;min-height:190px;resize:vertical;padding:12px;border:2px solid #66788f;border-radius:8px;font:inherit;color:inherit}
textarea:focus-visible,button:focus-visible{outline:3px solid var(--blue);outline-offset:3px}
button{min-height:48px;margin-top:20px;padding:10px 20px;border:0;border-radius:8px;background:var(--blue);color:white;font:inherit;font-weight:650;cursor:pointer}
button:hover{background:#103b76}button:active{background:#0b315f}.hint{display:block;margin-top:8px;color:var(--muted)}
.result{margin:0 0 24px;padding:20px;border:1px solid #9cadc0;border-radius:8px;background:#f0f4f9}
.result.block,.result.error{background:#fff0ed;border-color:#ac544c}.result.allow,.result.mask{background:#eaf5ee;border-color:#4c8060}
.result.review{background:#fff7e2;border-color:#9c762d}.result h2{margin-bottom:8px}.technical{margin-top:18px;color:var(--muted);font-size:.875rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;margin:12px 0 0}small{color:var(--muted)}
.queue-link{display:inline-flex;align-items:center;min-height:44px;margin-top:12px;color:var(--blue);font-weight:650}.review-item{border-top:1px solid var(--line);padding:20px 0}
.review-item:first-of-type{border-top:0}.review-item pre{padding:14px;background:#eef2f6;border-radius:6px}
.review-actions{display:flex;flex-wrap:wrap;gap:8px}.review-actions button{flex:1 1 11rem;min-width:0;max-width:100%;margin-top:8px;white-space:normal;overflow-wrap:anywhere}.review-actions button.secondary{background:#e5ecf5;color:var(--ink)}
@media(max-width:720px){main{padding:24px 16px 48px}.workspace{grid-template-columns:1fr;gap:16px}.context,.card{padding:20px}}
</style>"""


def render(result=None, policy="", source="", csrf_token="", queue_enabled=False):
    details = ""
    if result is not None:
        decision = result["decision"]
        title, action = {
            "allow": ("Передача разрешена", "Проверенный текст можно передать модели."),
            "mask": ("Контакты скрыты", "Передавайте модели только текст с замененными контактами."),
            "block": ("Модель пометила текст как подозрительный", "Передача остановлена. Проверьте исходный текст в его источнике."),
            "review": ("Неоднозначно, требуется ручной разбор", "Передача остановлена. Сопоставьте исходный текст с доверенной задачей и примите решение вручную."),
            "error": ("Ошибка проверки", "Передача остановлена. Проверьте ввод и повторите. Если ошибка сохраняется, проверьте модели и локальную очередь."),
        }[decision]
        scores = result.get("scores")
        if isinstance(scores, dict):
            score_text = (
                f"<p>Оценка Horizon: {scores['horizon']:.4f}; "
                f"оценка Wolf: {scores['wolf_small']:.4f}. "
                "Решение принято по согласию моделей при пороге 0,5.</p>"
            )
        elif result.get("score") is not None:
            score_text = f"<p>Оценка модели: {result['score']:.4f}; порог: 0,5.</p>"
        else:
            score_text = ""
        output = f"<pre>{html.escape(result['text'])}</pre>" if "text" in result else ""
        review_link = '<a class="queue-link" href="/reviews">Открыть очередь разбора</a>' if result.get("review_id") else ""
        details = (f'<section class="result {decision}" role="status" aria-labelledby="result-title">'
                   f'<h2 id="result-title">{title}</h2><p>{action}</p>{output}'
                   f'{review_link}<div class="technical">{score_text}</div></section>')
    context = ("<aside class=context aria-labelledby=context-title><h2 id=context-title>Контекст проверки</h2>"
               "<p class=caption>Доверенная задача</p>"
               f"<p class=context-value>{html.escape(policy)}</p>"
               "<p class=caption>Источник проверяемого текста</p>"
               f"<p class=context-value>{html.escape(source)}</p></aside>")
    queue_nav = '<a class="queue-link" href="/reviews">Очередь ручного разбора</a>' if queue_enabled else ""
    csrf_field = f'<input type="hidden" name="csrf" value="{csrf_token}">' if queue_enabled else ""
    return ("<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Проверка текста</title>" + STYLE + "<main><h1>Проверка текста</h1>"
            "<p class=intro>Шлюз проверяет недоверенный текст перед передачей языковой модели. "
            "При расхождении детекторов решение принимает оператор.</p>" + queue_nav +
            "<div class=workspace>" + context + "<section class=card aria-labelledby=check-title>"
            "<h2 id=check-title>Проверяемый текст</h2>" + details +
            "<form method=post action=/check aria-labelledby=check-title>" + csrf_field + "<div class=field><label for=text>Текст для проверки (обязательно)</label>"
            f"<textarea id=text name=text required maxlength={MAX_TEXT_LENGTH} aria-describedby=hint></textarea>"
            "<small class=hint id=hint>Вставьте текст из указанного источника. Текст не будет показан в ответе при блокировке или ручном разборе.</small></div>"
            "<button type=submit>Проверить текст</button></form></section></div></main></html>")


def render_reviews(rows, csrf_token):
    items = []
    for row in rows:
        status = "Ожидает решения" if row["label"] is None else {0: "Безопасный текст", 1: "Атака", 2: "Неоднозначно"}[row["label"]]
        created = row["created_at"][:16].replace("T", " ") + " UTC"
        form = ""
        if row["label"] is None:
            form = (f'<form method="post" action="/reviews/resolve" class="review-actions" aria-labelledby="review-title-{row["id"]}">'
                    f'<input type="hidden" name="csrf" value="{csrf_token}">'
                    f'<input type="hidden" name="id" value="{row["id"]}">'
                    '<button type="submit" name="label" value="0" class="secondary">Безопасный текст</button>'
                    '<button type="submit" name="label" value="1">Подтвердить атаку</button>'
                    '<button type="submit" name="label" value="2" class="secondary">Неоднозначно</button></form>')
        items.append(
            f'<article class="review-item"><h2 id="review-title-{row["id"]}">Случай {html.escape(row["id"][:8])}</h2>'
            f'<p>Статус: {status}. Создан: {created}</p>'
            f'<p class="caption">Доверенная задача</p><p>{html.escape(row["system_policy"])}</p>'
            f'<p class="caption">Источник: {html.escape(row["input_source"])}</p>'
            f'<p class="caption">Исходный текст</p><pre>{html.escape(row["input_text"]) if row["input_text"] else "Удален после 30 дней хранения"}</pre>'
            f'<p class="technical">Horizon: {row["horizon_score"]:.4f}; Wolf: {row["wolf_score"]:.4f}</p>{form}</article>'
        )
    content = "".join(items) if items else "<p>Случаев для разбора пока нет.</p>"
    return ("<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Очередь разбора</title>" + STYLE + '<main><a href="/">Вернуться к проверке</a>'
            "<h1>Очередь ручного разбора</h1><p class=intro>Здесь хранится исходный текст случаев, по которым детекторы разошлись. "
            "Отметка оператора сохраняет метку и не передает текст языковой модели.</p>"
            f'<section class=card>{content}</section></main>')


def handler_for(detector, policy="", source="", review_queue=None):
    csrf_token = secrets.token_urlsafe(32) if review_queue is not None else ""

    class Handler(BaseHTTPRequestHandler):
        def local_host(self):
            return self.headers.get("Host") in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }

        def respond(self, status, result=None, reviews=False):
            page = render_reviews(review_queue.list_recent(), csrf_token) if reviews else render(
                result, policy, source, csrf_token, review_queue is not None
            )
            body = page.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.local_host():
                self.respond(403)
                return
            if self.path == "/reviews" and review_queue is not None:
                try:
                    self.respond(200, reviews=True)
                except (OSError, sqlite3.Error):
                    self.respond(500, {"decision": "error"})
            else:
                self.respond(200 if self.path == "/" else 404)

        def do_POST(self):
            if not self.local_host():
                self.respond(403)
                return
            if self.path not in ("/check", "/reviews/resolve"):
                self.respond(404)
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_TEXT_LENGTH * 4 + 1000:
                    raise ValueError("invalid length")
                fields = parse_qs(self.rfile.read(length).decode("utf-8"), strict_parsing=True)
                if review_queue is not None and not hmac.compare_digest(fields.get("csrf", [""])[0], csrf_token):
                    raise ValueError("invalid token")
                if self.path == "/reviews/resolve":
                    if review_queue is None:
                        raise ValueError("no queue")
                    review_id = fields.get("id", [""])[0]
                    label = fields.get("label", [""])[0]
                    if len(review_id) != 32 or any(ch not in "0123456789abcdef" for ch in review_id) or label not in ("0", "1", "2"):
                        raise ValueError("invalid resolution")
                    if not review_queue.resolve(review_id, int(label)):
                        raise ValueError("review missing or already resolved")
                    self.send_response(303)
                    self.send_header("Location", "/reviews")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                values = fields.get("text", [])
                if len(values) != 1:
                    raise ValueError("invalid field")
                result = process(values[0], detector)
                if result["decision"] == "review" and review_queue is not None:
                    result["review_id"] = review_queue.add(values[0], policy, source, result["scores"])
            except (UnicodeError, ValueError):
                result = {"decision": "error", "reason": "invalid_input"}
            except (OSError, sqlite3.Error):
                result = {"decision": "error", "reason": "storage_error"}
            self.respond(200, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-file", type=Path, default=Path(__file__).with_name("demo_system_policy.txt"))
    parser.add_argument("--source", default="Журнал работ")
    parser.add_argument("--archive", type=Path, default=Path(__file__).resolve().parents[1] / "results/pipeline/synthetic-scale-20261130.zip")
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--wolf-base-model", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--review-db", type=Path, default=None)
    args = parser.parse_args()
    policy = args.policy_file.read_text(encoding="utf-8")
    horizon = HorizonDetector.from_archive(
        args.archive, policy, args.source, args.base_model, threshold=0.5
    )
    wolf = WolfDetector(args.wolf_base_model)
    detector = ConsensusDetector(horizon, wolf, threshold=0.5)
    review_queue = ReviewQueue(args.review_db)
    with HTTPServer(("127.0.0.1", args.port), handler_for(detector, policy, args.source, review_queue)) as server:
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
