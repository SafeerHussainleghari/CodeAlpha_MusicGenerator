from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import webbrowser

from music import generate, midi
import base64
PORT=8053

def process(d):
    seed,temp,n,bpm=int(d['seed']),float(d['temp']),int(d['length']),int(d['bpm'])
    if not (0<=seed<=999999 and .5<=temp<=2 and n in (16,32,64) and 60<=bpm<=180):
        raise ValueError('Check the seed, variation, length and tempo.')
    notes=generate(seed,temp,n)
    return dict(notes=notes,bpm=bpm,file=base64.b64encode(midi(notes,bpm)).decode())

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path!='/':
            return self.send_error(404)
        self.reply(Path(__file__).with_name('index.html').read_bytes(),'text/html; charset=utf-8')

    def reply(self,data,mime='application/json',status=200):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path!='/api' or self.headers.get('Content-Type')!='application/json':
            return self.send_error(400)
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=8192:
                raise ValueError('Shorten your input.')
            result=process(json.loads(self.rfile.read(size)))
            self.reply(json.dumps(result).encode())
        except OSError:
            self.reply(b'{"error":"Connection failed. Check your internet and try again."}',status=503)
        except (TypeError,KeyError,AttributeError,ValueError) as e:
            message=str(e) if type(e)==ValueError else 'Invalid request or response.'
            self.reply(json.dumps(dict(error=message)).encode(),status=400)

if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',PORT),Handler) as server:
        url=f'http://127.0.0.1:{PORT}/'
        print(url,flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
