"""HTTP and process lifecycle checks without real model weights/camera."""
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dashboard.server import serve
import dashboard.demo as demo


class DemoTests(unittest.TestCase):
    def test_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'configs').mkdir()
            (root / 'src/pipeline').mkdir(parents=True)
            (root / 'configs/zones.yaml').write_text('zones: []')
            (root / 'yolo11n-pose.pt').touch()
            (root / 'configs/rules_fusion_smoke.yaml').write_text('rules: {R1: {enabled: false}, R2: {enabled: false}, R3: {enabled: false}}')
            (root / 'src/pipeline/runner.py').write_text('''import sys,time,json
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--out')+1]); stop=Path(sys.argv[sys.argv.index('--stop-file')+1]); p=out/'status.json'
(out/'args.json').write_text(json.dumps(sys.argv))
p.write_text(json.dumps({'state':'running'}))
while not stop.exists(): time.sleep(.02)
p.write_text(json.dumps({'state':'stopped'}))
''')
            with patch.object(demo, 'ROOT', root):
                http = serve(str(root / 'runs'), port=0)
                t = threading.Thread(target=http.serve_forever, daemon=True); t.start()
                base = f'http://127.0.0.1:{http.server_port}'
                def req(path, body=None, headers=None):
                    r = urllib.request.Request(base+path, data=body, headers=headers or {})
                    with urllib.request.urlopen(r, timeout=5) as f: return json.load(f)
                def post(path, obj): return req(path, json.dumps(obj).encode(), {'Content-Type':'application/json'})
                try:
                    self.assertFalse(req('/api/demo/state')['active'])
                    with self.assertRaises(urllib.error.HTTPError): post('/api/demo/start', {'mode':'camera','camera':'bad'})
                    upload = req('/api/demo/upload', b'fake video', {'Content-Type':'application/octet-stream','X-Filename':'sample.mp4'})
                    self.assertTrue(Path(upload['video']).is_file())
                    start = post('/api/demo/start', {'mode':'video','video':upload['video'],'profile':'tracking'})
                    self.assertTrue(req('/api/demo/state')['active'])
                    self.assertEqual(req('/api/runs')['runs'][0]['name'], start['run'])
                    with self.assertRaises(urllib.error.HTTPError) as ex: post('/api/demo/start', {'mode':'camera','camera':1,'profile':'tracking'})
                    self.assertEqual(ex.exception.code,409)
                    post('/api/demo/stop', {})
                    for _ in range(100):
                        if not req('/api/demo/state')['active']: break
                        time.sleep(.03)
                    self.assertEqual(req('/api/demo/state')['state'],'stopped')
                    start = post('/api/demo/start', {'mode':'camera','camera':1,'profile':'tracking','pose_assist':True})
                    args_file = root/'runs'/start['run']/'args.json'
                    for _ in range(100):
                        if args_file.exists(): break
                        time.sleep(.03)
                    self.assertIn('--pose-assist', json.loads(args_file.read_text()))
                    self.assertIn('--pose-weights', json.loads(args_file.read_text()))
                    self.assertTrue(req('/api/demo/state')['active'])
                    post('/api/demo/stop', {})
                    for _ in range(100):
                        if not req('/api/demo/state')['active']: break
                        time.sleep(.03)
                    self.assertEqual(req('/api/demo/state')['state'],'stopped')
                finally:
                    http.demo.close(); http.shutdown(); http.server_close(); t.join(2)

if __name__ == '__main__': unittest.main()
