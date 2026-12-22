import http.server, json, subprocess, threading, time, os
class Fixture(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        p=json.loads(self.rfile.read(int(self.headers['Content-Length'])))['messages'][0]['content']
        time.sleep(.1)
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps(dict(model='lab',choices=[dict(message=dict(content=p),finish_reason='stop')],usage=None if p=='bad' else dict(prompt_tokens=2,completion_tokens=1,total_tokens=3))).encode())
with http.server.ThreadingHTTPServer(('127.0.0.1',0),Fixture) as server:
    threading.Thread(target=server.serve_forever,daemon=True).start()
    def call(width):
        return subprocess.run(['target/debug/tokenfoundry-core','pool',str(server.server_port),'lab',width],input=b'["x","bad","z"]',capture_output=True,env={'TF_SLOTS':'2'})
    rows=json.loads(call('4').stdout)
    assert [r['index'] for r in rows]==[0,1,2] and rows[1]['result'] is None
    assert rows[2]['result']['answer']=='z' and {r['worker'] for r in rows}=={0,1}
    assert call('5').returncode==2
    server.shutdown()
