"""Shared local HTTP server for judge validation."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import parse_qs, urlparse
import webbrowser

from .data import STATIC


def make_handler(store, page):
    assets = {"/": (page, "text/html; charset=utf-8"),
              "/shared.js": ("shared.js", "text/javascript; charset=utf-8"),
              "/highlighting.js": ("highlighting.js", "text/javascript; charset=utf-8"),
              "/shared.css": ("shared.css", "text/css; charset=utf-8")}

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in assets:
                filename, content_type = assets[parsed.path]
                self.send(200, (STATIC / filename).read_bytes(), content_type)
            elif parsed.path == "/api/review":
                try:
                    query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
                    self.send(200, json.dumps(store.payload(query)).encode())
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    self.send(400, json.dumps({"error": str(error)}).encode())
            else:
                self.send(404, b'{}')

        def do_POST(self):
            if self.path != "/api/vote":
                self.send(404, b'{}')
                return
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                self.send(403, b'{"error":"Cross-origin request rejected"}')
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 100_000:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length))
                self.send(200, json.dumps(store.vote(data)).encode())
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                self.send(400, json.dumps({"error": str(error)}).encode())
            except OSError as error:
                self.send(500, json.dumps({"error": f"Could not save: {error}"}).encode())

        def log_message(self, *args):
            pass

    return Handler


def serve(store, page, port, no_browser):
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(store, page))
    url = f"http://127.0.0.1:{port}/"
    print(f"Votes: {store.votes_path}\nServing at {url}")
    if not no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
