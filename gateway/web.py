import argparse
import html
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.core import MAX_TEXT_LENGTH, process
from gateway.fusion import ConsensusDetector
from gateway.horizon import HorizonDetector
from gateway.wolf import WolfDetector

STYLE = """<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#172235;font:16px/1.5 system-ui,sans-serif}
main{max-width:760px;margin:clamp(24px,6vw,72px) auto;padding:0 20px}h1{font-size:clamp(28px,5vw,42px);line-height:1.15}
.card{background:white;border:1px solid #ccd4df;border-radius:16px;padding:24px;box-shadow:0 8px 30px #1722350d}
label{display:block;font-weight:650;margin-bottom:8px}textarea{display:block;width:100%;min-height:180px;resize:vertical;padding:12px;border:2px solid #66788f;border-radius:8px;font:inherit;color:inherit}
textarea:focus-visible,button:focus-visible{outline:3px solid #1459b8;outline-offset:3px}button{margin-top:16px;padding:12px 20px;border:0;border-radius:8px;background:#174b91;color:white;font:inherit;font-weight:650;cursor:pointer}
.result{margin-top:24px;padding:16px;border-radius:8px;border:1px solid #aab8c8;background:#eef3f8}.result.block{background:#fff0ed;border-color:#bd5a4c}.result.allow{background:#ecf7ee;border-color:#578e62}.result.review{background:#fdf6e3;border-color:#b08a2e}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}small{color:#46566b}
</style>"""


def render(result=None):
    details = ""
    if result is not None:
        decision = result["decision"]
        title = {
            "allow": "Разрешено",
            "mask": "Контакты скрыты",
            "block": "Модель пометила текст как подозрительный",
            "review": "Неоднозначно, требуется ручной разбор",
            "error": "Ошибка проверки",
        }[decision]
        scores = result.get("scores")
        if isinstance(scores, dict):
            score_text = (
                f"<p>Оценка Horizon: {scores['horizon']:.4f}; "
                f"оценка Wolf: {scores['wolf_small']:.4f}. "
                "Возможны ложные срабатывания.</p>"
            )
        elif result.get("score") is not None:
            score_text = f"<p>Оценка модели: {result['score']:.4f}; порог: 0,5. Возможны ложные срабатывания.</p>"
        else:
            score_text = ""
        output = f"<pre>{html.escape(result['text'])}</pre>" if "text" in result else ""
        details = f'<section class="result {decision}" aria-live="polite"><h2>{title}</h2>{score_text}{output}</section>'
    return ("<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Проверка текста</title>" + STYLE + "<main><h1>Проверка текста</h1>"
            "<p>Демонстрационный шлюз проверяет текст до передачи языковой модели.</p><div class=card>"
            "<form method=post action=/check><label for=text>Текст для проверки</label>"
            f"<textarea id=text name=text required maxlength={MAX_TEXT_LENGTH} aria-describedby=hint></textarea>"
            "<small id=hint>Вставьте текст и нажмите «Проверить».</small><br><button type=submit>Проверить</button></form>"
            + details + "</div></main></html>")


def handler_for(detector):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, result=None):
            body = render(result).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.respond(200 if self.path == "/" else 404)

        def do_POST(self):
            if self.path != "/check":
                self.respond(404)
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_TEXT_LENGTH * 4 + 1000:
                    raise ValueError("invalid length")
                fields = parse_qs(self.rfile.read(length).decode("utf-8"), strict_parsing=True)
                values = fields.get("text", [])
                if len(values) != 1:
                    raise ValueError("invalid field")
                result = process(values[0], detector)
            except (UnicodeError, ValueError):
                result = {"decision": "error", "reason": "invalid_input"}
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
    args = parser.parse_args()
    policy = args.policy_file.read_text(encoding="utf-8")
    horizon = HorizonDetector.from_archive(
        args.archive, policy, args.source, args.base_model, threshold=0.5
    )
    wolf = WolfDetector(args.wolf_base_model)
    detector = ConsensusDetector(horizon, wolf, threshold=0.5)
    with HTTPServer(("127.0.0.1", args.port), handler_for(detector)) as server:
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
