"""Zone editor API + real synthetic video, no YOLO or physical camera required."""
import base64
import json
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml
from dashboard.server import serve
import dashboard.demo as demo
from dashboard.zone_editor import clean_zones, snapshot
from tracking_rules import load_zones
from tracking_rules.geometry import point_in_polygon


def region(points=None, zid='restricted_1'):
    return {'zone_id':zid, 'type':'restricted', 'name':'Vùng cấm',
            'polygon':points if points is not None else [[.1,.1],[.8,.1],[.8,.8],[.1,.8]]}


class ZoneEditorTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(len(clean_zones([region([[0,0],[1,0],[1,1],[0,0]])])[0]['polygon']),3)
        for points in ([[0,0],[1,1],[0,1],[1,0]], [[0,0],[.5,.5],[1,1]], [[0,0],[1.2,0],[1,1]], [[0,0],[1,0],[1,0],[0,1]], [[0,0],[1,0],[float('nan'),1]]):
            with self.assertRaises(ValueError): clean_zones([region(points)])
        with self.assertRaises(ValueError): clean_zones([region(),region()])

    def test_camera_release_mock(self):
        with patch('cv2.VideoCapture') as capture:
            cap=capture.return_value
            cap.isOpened.return_value=True
            cap.read.return_value=(True,np.zeros((48,64,3),np.uint8))
            self.assertEqual(snapshot('1',True)['width'],64)
            cap.release.assert_called_once()

    def test_http_preview_save_read_and_snapshot_for_run(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/'configs').mkdir(); (root/'src/pipeline').mkdir(parents=True)
            original=root/'configs/zones.yaml'; original.write_text('zones: []')
            (root/'configs/rules_fusion_smoke.yaml').write_text('rules: {R1: {enabled: false}, R2: {enabled: false}, R3: {enabled: false}}')
            (root/'src/pipeline/runner.py').write_text("import sys,time\nfrom pathlib import Path\np=Path(sys.argv[sys.argv.index('--stop-file')+1])\nwhile not p.exists(): time.sleep(.02)\n")
            video=root/'sample.avi'; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(160,96))
            self.assertTrue(writer.isOpened())
            for i in range(20): writer.write(np.full((96,160,3),i*10,np.uint8))
            writer.release()
            with patch.object(demo,'ROOT',root):
                http=serve(str(root/'runs'),port=0); t=threading.Thread(target=http.serve_forever,daemon=True);t.start()
                def post(path,body):
                    r=urllib.request.Request(f'http://127.0.0.1:{http.server_port}'+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(r,timeout=5) as f: return json.load(f)
                try:
                    source={'mode':'video','video':str(video)}
                    preview=post('/api/demo/preview',{**source,'seconds':1})
                    self.assertEqual((preview['width'],preview['height']),(160,96))
                    im=cv2.imdecode(np.frombuffer(base64.b64decode(preview['image'].split(',')[1]),np.uint8),cv2.IMREAD_COLOR)
                    self.assertEqual(im.shape[:2],(96,160)); self.assertGreater(im.mean(),50)
                    with self.assertRaises(urllib.error.HTTPError): post('/api/demo/preview',{**source,'seconds':50})
                    payload={'width':160,'height':96,'zones':[region(),dict(region(zid='general_1'),type='general')]}
                    saved=post('/api/demo/zones/save',payload)
                    path=root/saved['path']; self.assertTrue(path.is_file()); self.assertEqual(original.read_text(),'zones: []')
                    self.assertEqual(yaml.safe_load(path.read_text())['reference_frame'],{'width':160,'height':96})
                    zones=load_zones(str(path)); self.assertTrue(point_in_polygon((.3,.3),zones[0].polygon_norm));self.assertFalse(point_in_polygon((.95,.95),zones[0].polygon_norm))
                    self.assertEqual(post('/api/demo/zones/read',{'path':saved['path']})['zones'],saved['zones'])
                    with self.assertRaises(urllib.error.HTTPError): post('/api/demo/zones/save',dict(payload,zones=[region([[0,0],[1,1],[0,1]]) ,region()]))
                    run=post('/api/demo/start',{**source,'profile':'tracking','zones':saved['path']})['run']
                    self.assertEqual((root/'runs'/run/'zones_used.yaml').read_bytes(),path.read_bytes())
                    for endpoint,body in [('/api/demo/preview',source),('/api/demo/zones/save',payload)]:
                        with self.assertRaises(urllib.error.HTTPError) as e: post(endpoint,body)
                        self.assertEqual(e.exception.code,409)
                finally:
                    http.demo.close();http.shutdown();http.server_close();t.join(2)
