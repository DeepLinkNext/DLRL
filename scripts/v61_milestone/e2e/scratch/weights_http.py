import hmac
import http.server
import pathlib
import re
import shutil
import sys
import urllib.parse

host, root, token_path = sys.argv[1:]
directory = pathlib.Path(root)
secret = pathlib.Path(token_path).read_text().strip()

class Weights(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if not hmac.compare_digest(self.headers.get('Authorization',''), 'Bearer '+secret):
            self.send_error(401)
            return
        name = urllib.parse.unquote(self.path.removeprefix('/'))
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in ('.','..'):
            self.send_error(404)
            return
        target=directory/name
        if not target.is_file():
            self.send_error(404)
            return
        size=target.stat().st_size
        self.send_response(200)
        self.send_header('Content-Length',str(size))
        self.end_headers()
        with target.open('rb') as source:
            shutil.copyfileobj(source,self.wfile,4*1024*1024)

http.server.ThreadingHTTPServer((host,18964),Weights).serve_forever()
