"""Read-only local server for the AutoMatch dashboard (standard library only).

Usage:
    python dashboard/server.py --port 8000
    # then open http://127.0.0.1:8000/

Only the dashboard assets, the cleaned catalogue and the published result
artefacts are exposed. Nothing is written and no model is retrained.
"""
from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_DIRS = (
    (ROOT / 'dashboard').resolve(),
    (ROOT / 'data' / 'processed').resolve(),
    (ROOT / 'reports' / 'results').resolve(),
)
ALLOWED_FILES = {
    (ROOT / 'data' / 'audit_summary.json').resolve(),
    (ROOT / 'data' / 'provenance.json').resolve(),
    (ROOT / 'data' / 'kaggle_metadata.json').resolve(),
    (ROOT / 'data' / 'kaggle_details.json').resolve(),
}


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path in ('', '/', '/dashboard', '/dashboard/'):
            self.send_response(302)
            self.send_header('Location', '/dashboard/index.html')
            self.end_headers()
            return
        if not self._allowed(path):
            self.send_error(404, 'Not found')
            return
        super().do_GET()

    def _allowed(self, path):
        target = (ROOT / path.lstrip('/')).resolve()
        if not target.is_file():
            return False
        if target in ALLOWED_FILES:
            return True
        return any(target.is_relative_to(base) for base in ALLOWED_DIRS)

    def guess_type(self, path):
        content_type = super().guess_type(path)
        if content_type and (
            content_type.startswith('text/')
            or content_type in ('application/javascript', 'application/json')
        ):
            return content_type + '; charset=utf-8'
        return content_type

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def log_message(self, fmt, *args):
        return


def main():
    parser = argparse.ArgumentParser(description='Serve the local AutoMatch dashboard (read-only).')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f'AutoMatch dashboard -> http://{args.host}:{args.port}/')
    print('Read-only. Ctrl+C to stop.')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
