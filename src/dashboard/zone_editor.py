"""Source snapshots and validated zone profiles for the local dashboard."""
from __future__ import annotations

import base64
import math
import re
import sys
import uuid
from pathlib import Path


def snapshot(source: str, live: bool, seconds: float = 0):
    import cv2
    if live:
        backend = cv2.CAP_DSHOW if sys.platform.startswith('win') else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(source), backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(int(source), cv2.CAP_ANY)
    else:
        cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise ValueError('Không mở được nguồn. Kiểm tra video hoặc camera index và đóng ứng dụng đang dùng camera.')
        if not live and seconds:
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if fps > 0 and count > 0 and seconds * fps >= count:
                raise ValueError('Thời điểm vượt quá độ dài video.')
            if not cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000):
                raise ValueError('Video không hỗ trợ tua tới thời điểm này.')
        ok, frame = cap.read()
        if live:
            # Allow automatic exposure to settle; retain the last valid frame.
            for _ in range(7):
                good, newer = cap.read()
                if good and newer is not None:
                    ok, frame = good, newer
        if not ok or frame is None:
            raise ValueError('Không đọc được khung hình. Thử thời điểm hoặc nguồn khác.')
        h, w = frame.shape[:2]
        scale = min(1., 1280 / max(w, h))
        if scale < 1:
            frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError('Không mã hóa được ảnh xem trước.')
        return {'image': 'data:image/jpeg;base64,' + base64.b64encode(buf).decode('ascii'),
                'width': w, 'height': h}
    finally:
        cap.release()


def clean_zones(raw):
    if not isinstance(raw, list) or not 1 <= len(raw) <= 30:
        raise ValueError('Cần từ 1 đến 30 vùng.')
    result, ids = [], set()
    for z in raw:
        if not isinstance(z, dict):
            raise ValueError('Vùng không hợp lệ.')
        zid, typ, points = z.get('zone_id'), z.get('type'), z.get('polygon')
        if not isinstance(zid, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,48}', zid) or zid in ids:
            raise ValueError('ID vùng phải duy nhất, 1–48 ký tự chữ, số, _ hoặc -.')
        if typ not in ('general', 'restricted'):
            raise ValueError('Loại vùng không hợp lệ.')
        if not isinstance(points, list) or not 3 <= len(points) <= 81:
            raise ValueError(f'{zid}: cần 3–80 đỉnh.')
        p = []
        for pt in points:
            if not isinstance(pt, list) or len(pt) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in pt):
                raise ValueError(f'{zid}: tọa độ phải thuộc [0,1].')
            p.append(tuple(round(v, 6) for v in pt))
        if p[0] == p[-1]: p.pop()
        if not 3 <= len(p) <= 80 or len(set(p)) != len(p):
            raise ValueError(f'{zid}: đỉnh bị trùng hoặc số đỉnh không hợp lệ.')
        def cross(a,b,c): return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        def on(a,b,c): return abs(cross(a,b,c)) < 1e-12 and all(min(a[k],b[k])-1e-12 <= c[k] <= max(a[k],b[k])+1e-12 for k in (0,1))
        def intersects(a,b,c,d):
            return (cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0) or any((on(a,b,c),on(a,b,d),on(c,d,a),on(c,d,b)))
        for i in range(len(p)):
            for j in range(i+1,len(p)):
                if j == i+1 or (i == 0 and j == len(p)-1): continue
                if intersects(p[i],p[(i+1)%len(p)],p[j],p[(j+1)%len(p)]):
                    raise ValueError(f'{zid}: polygon tự cắt; hãy vẽ theo thứ tự quanh biên.')
        area = abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(p,p[1:]+p[:1])))/2
        if area <= 1e-9: raise ValueError(f'{zid}: diện tích vùng bằng 0.')
        name = z.get('name', zid)
        if not isinstance(name,str) or len(name)>80: raise ValueError('Tên vùng tối đa 80 ký tự.')
        ids.add(zid)
        result.append({'zone_id':zid, 'name':name.strip() or zid, 'type':typ, 'polygon':[list(pt) for pt in p]})
    return result


def save_profile(root: Path, data):
    import yaml
    from tracking_rules import load_zones
    zones = clean_zones(data.get('zones'))
    w,h = data.get('width'),data.get('height')
    if any(type(v) is not int or not 1 <= v <= 32768 for v in (w,h)):
        raise ValueError('Kích thước ảnh không hợp lệ.')
    path = root / 'configs' / 'dashboard_zones' / f'zones_{uuid.uuid4().hex[:12]}.yaml'
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {'camera_id': 'dashboard', 'reference_frame': {'width':w,'height':h}, 'zones':zones}
    try:
        with path.open('x', encoding='utf-8') as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        load_zones(str(path))
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return {'path': path.relative_to(root).as_posix(), 'zones': zones}
