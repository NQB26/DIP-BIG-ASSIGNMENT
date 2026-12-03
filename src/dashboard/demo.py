"""Local demo lifecycle. Run inference in a separate Python process, not HTTP threads."""
from __future__ import annotations

import subprocess
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

from dashboard.zone_editor import snapshot, save_profile
from pipeline.eventlog import STATUS_FILE, read_json, write_json_atomic

ROOT = Path(__file__).resolve().parents[2]
VIDEO_SUFFIXES = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.wmv'}
PROFILES = {'all': 'rules_dashboard_all.yaml', 'r1': 'rules_r1_test.yaml',
            'r2': 'rules_r2_test.yaml', 'r3': 'rules_r3_pose_test.yaml',
            'tracking': 'rules_fusion_smoke.yaml', 'original': 'rules.yaml'}


class DemoManager:
    def __init__(self, runs_dir):
        self.runs = Path(runs_dir).resolve()
        self.uploads = self.runs / '_uploads'
        self.lock = threading.RLock()
        self.proc = None
        self.run = None
        self.stopping = False

    def options(self):
        videos = sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'data').rglob('*')
                        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
        coat = 'runs/detect/runs/detect/labcoat_v3_baseline/weights/best.pt'
        if not (ROOT / coat).is_file():
            coat = 'models/labcoat_best.pt'
        zone_profiles = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / 'configs' / 'dashboard_zones').glob('*.yaml') if p.is_file())
        return {'videos': videos, 'zone_profiles': zone_profiles, 'coco_exists': (ROOT / 'yolo11n.pt').is_file(),
                'coat': coat, 'coat_exists': (ROOT / coat).is_file(), 'pose_exists': (ROOT / 'yolo11n-pose.pt').is_file()}

    def _path(self, value, suffixes):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Đường dẫn không hợp lệ.')
        p = (ROOT / value.strip()).resolve()
        if not p.is_file() or p.suffix.lower() not in suffixes:
            raise ValueError(f'Không tìm thấy file phù hợp: {value}')
        return p

    def state(self):
        with self.lock:
            active = self.proc is not None and self.proc.poll() is None
            st = read_json(self.run / STATUS_FILE) if self.run else None
            return {'active': active, 'stopping': active and self.stopping,
                    'run': self.run.name if self.run else None,
                    'state': (st or {}).get('state'), 'error': (st or {}).get('error')}

    def _source(self, data):
        mode = data.get('mode')
        if mode == 'camera':
            cam = str(data.get('camera', '1'))
            if not cam.isascii() or not cam.isdigit() or not 0 <= int(cam) <= 20:
                raise ValueError('Camera index phải từ 0 đến 20.')
            return str(int(cam))
        if mode == 'video':
            return str(self._path(data.get('video'), VIDEO_SUFFIXES))
        raise ValueError('Chọn video hoặc camera.')

    def preview(self, data):
        import math
        with self.lock:
            if self.state()['active']:
                raise RuntimeError('Hãy dừng demo trước khi lấy ảnh nguồn.')
            seconds = float(data.get('seconds', 0))
            if not math.isfinite(seconds) or not 0 <= seconds <= 86400:
                raise ValueError('Thời điểm không hợp lệ.')
            return snapshot(self._source(data), data.get('mode') == 'camera', seconds)

    def read_zones(self, data):
        import yaml
        from tracking_rules import load_zones
        path = self._path(data.get('path'), {'.yaml', '.yml'})
        load_zones(str(path))
        cfg = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
        zones = []
        for z in cfg.get('zones', []):
            points = z['polygon']
            if points[0] == points[-1]: points = points[:-1]
            zid = z.get('zone_id') or z.get('id')
            zones.append({'zone_id': zid, 'name': z.get('name', zid), 'type': z['type'], 'polygon': points})
        return {'zones': zones}

    def save_zones(self, data):
        with self.lock:
            if self.state()['active']:
                raise RuntimeError('Hãy dừng demo trước khi lưu vùng.')
            return save_profile(ROOT, data)

    def start(self, data):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                raise RuntimeError('Đã có demo đang chạy. Hãy dừng trước.')
            mode = data.get('mode')
            source = self._source(data)
            profile = data.get('profile', 'all')
            if profile not in PROFILES:
                raise ValueError('Cấu hình Rule không hợp lệ.')
            rules = ROOT / 'configs' / PROFILES[profile]
            zones = self._path(data.get('zones', 'configs/zones.yaml'), {'.yaml', '.yml'})
            device = data.get('device', 'cpu')
            if device not in ('cpu', '0'):
                raise ValueError('Thiết bị không hợp lệ.')
            imgsz, stride = int(data.get('imgsz', 512)), int(data.get('stride', 1))
            if imgsz not in (320, 416, 512, 640) or stride not in (1, 2, 3, 4):
                raise ValueError('Kích thước ảnh hoặc frame stride không hợp lệ.')
            coco = data.get('weights', 'yolo11n.pt')
            # Standard COCO name may be automatically downloaded by Ultralytics.
            if coco != 'yolo11n.pt':
                coco = str(self._path(coco, {'.pt'}))
            import yaml
            cfg = yaml.safe_load(rules.read_text(encoding='utf-8'))
            zone_cfg = yaml.safe_load(zones.read_text(encoding='utf-8-sig'))
            if not isinstance(zone_cfg, dict) or not isinstance(zone_cfg.get('zones'), list):
                raise ValueError('File zones phải chứa danh sách zones.')
            enabled = cfg['rules']
            warnings = []
            types = {z.get('type') for z in zone_cfg['zones'] if isinstance(z, dict)}
            for rid, typ in [('R1', 'general'), ('R2', 'restricted'), ('R3', 'general')]:
                if enabled[rid].get('enabled') and typ not in types:
                    warnings.append(f'{rid}: thiếu vùng {typ}, có thể không phát cảnh báo.')
            coat = None
            if enabled['R1'].get('enabled'):
                coat = self._path(data.get('coat', self.options()['coat']), {'.pt'})
            pose_assist = data.get('pose_assist', False)
            if not isinstance(pose_assist, bool):
                raise ValueError('Pose Assist phải là boolean.')
            pose = None
            if pose_assist or (enabled['R3'].get('enabled') and enabled['R3'].get('association_mode') == 'pose_hand'):
                pose = self._path(data.get('pose', 'yolo11n-pose.pt'), {'.pt'})
            run = self.runs / f'demo_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}'
            run.mkdir(parents=True)
            # Retain the exact configuration used in each demo.
            (run / 'rules_used.yaml').write_bytes(rules.read_bytes())
            (run / 'zones_used.yaml').write_bytes(zones.read_bytes())
            write_json_atomic(run / STATUS_FILE, {'state': 'starting', 'source': f'webcam:{source}' if mode == 'camera' else Path(source).name,
                                                   'is_live': mode == 'camera', 'processed_frames': 0})
            cmd = [sys.executable, '-u', str(ROOT / 'src/pipeline/runner.py'), '--source', source,
                   '--weights', coco, '--zones', str(run / 'zones_used.yaml'), '--rules', str(run / 'rules_used.yaml'),
                   '--out', str(run), '--imgsz', str(imgsz), '--device', device, '--frame-stride', str(stride),
                   '--stop-file', str(run / 'stop.request')]
            if coat: cmd += ['--lab-coat-weights', str(coat)]
            if pose: cmd += ['--pose-weights', str(pose)]
            if pose_assist: cmd += ['--pose-assist']
            if not data.get('save_video', mode == 'video'): cmd += ['--no-save-video']
            if mode == 'video' and data.get('realtime', True): cmd += ['--realtime']
            try:
                with (run / 'pipeline.log').open('wb') as log:
                    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            except OSError as exc:
                write_json_atomic(run / STATUS_FILE, {'state': 'error', 'error': str(exc)})
                raise RuntimeError(str(exc)) from exc
            self.proc, self.run, self.stopping = proc, run, False
            threading.Thread(target=self._watch, args=(proc, run), daemon=True).start()
            return {'run': run.name, 'warnings': warnings}

    def _watch(self, proc, run):
        code = proc.wait()
        with self.lock:
            st = read_json(run / STATUS_FILE) or {}
            if code != 0 or st.get('state') in (None, 'starting', 'running'):
                with (run / 'pipeline.log').open('rb') as f:
                    f.seek(max(0, (run / 'pipeline.log').stat().st_size - 5000))
                    tail = f.read().decode('utf-8', errors='replace').strip()
                st.update(state='error', error=st.get('error') or tail[-1800:] or f'Pipeline exit {code}')
                write_json_atomic(run / STATUS_FILE, st)
            if self.proc is proc:
                self.stopping = False

    def stop(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                (self.run / 'stop.request').touch()
                self.stopping = True
            return self.state()

    def close(self):
        self.stop()
        with self.lock:
            proc = self.proc
        if proc and proc.poll() is None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
