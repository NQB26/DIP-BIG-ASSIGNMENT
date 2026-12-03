import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tracking_rules.schemas import Detection, PoseObservation
from tracking_rules.pose_fusion import PoseAssist
from pipeline.tracker_adapter import SimpleIoUTracker
from perception.pose_estimator import PoseEstimator

BOX = (10, 10, 110, 180)


def pose(box=BOX, conf=.86, shoulders=True):
    x, y, x2, y2 = box
    w, h = x2-x, y2-y
    points = [(0., 0., 0.)] * 17
    if shoulders:
        points[5] = (x+w*.25, y+h*.25, .9)
        points[6] = (x+w*.75, y+h*.25, .9)
    return PoseObservation(box, tuple(points), conf)


def test_missing_person_rescued_without_ankles_and_objects_preserved():
    assist = PoseAssist()
    phone = Detection('cell_phone', .8, (20, 20, 30, 40))
    coat = Detection('lab_coat', .7, BOX)
    out = assist.fuse([phone, coat], [pose()])
    assert out == [phone, coat, Detection('person', .86, BOX)]
    assert assist.stats.added == 1


def test_weak_detection_confirmed_preserves_box():
    assist = PoseAssist()
    b = (12, 12, 108, 175)
    original = [Detection('person', .35, b)]
    assert assist.fuse(original, [pose()]) == [Detection('person', .86, b)]
    assert original[0].confidence == .35
    assert assist.stats.confirmed == 1


def test_strong_detection_preserved_and_no_duplicate():
    d = Detection('person', .92, BOX)
    assist = PoseAssist()
    assert assist.fuse([d], [pose(), pose()]) == [d]
    assert assist.stats.added == 0


def test_duplicate_poses_and_separate_person():
    assist = PoseAssist()
    out = assist.fuse([], [pose(conf=.9), pose(), pose((210,10,310,180))])
    assert len(out) == 2
    assert assist.stats.added == 2 and assist.stats.suppressed == 1


@pytest.mark.parametrize('p', [pose(conf=.2), pose(conf=None), pose(shoulders=False), pose(conf=float('nan'))])
def test_unreliable_pose_not_used(p):
    assert PoseAssist().fuse([], [p]) == []


def test_partial_box_containment_does_not_spawn_duplicate():
    det = Detection('person', .8, (10,10,110,65))
    assert PoseAssist().fuse([det], [pose()]) == [det]


def test_ambiguous_crowd_no_promotion_or_extra_box():
    ds = [Detection('person', .35, (10,10,80,180)), Detection('person', .4, (40,10,110,180))]
    assert PoseAssist().fuse(ds, [pose()]) == ds


def test_synthetic_dropout_keeps_same_simple_tracker_id():
    # This is the fallback tracker, not a measured ByteTrack benchmark.
    tracker, assist = SimpleIoUTracker(max_age_frames=1), PoseAssist()
    ids = []
    for i in range(6):
        dets = [Detection('person', .9, BOX)] if i in (0,5) else []
        tracks = tracker.update(assist.fuse(dets, [pose()]), i, i/30, None, (320,240))
        assert len(tracks) == 1
        ids.append(tracks[0].track_id)
    assert len(set(ids)) == 1 and assist.stats.added == 4


def test_pose_estimator_extracts_actual_box_score(monkeypatch):
    class Model:
        task = 'pose'
        names = {0: 'person'}
        def predict(self, **kwargs):
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=np.array([BOX]), conf=np.array([.86])),
                                    keypoints=SimpleNamespace(data=np.array([pose().keypoints])))]
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=lambda _: Model()))
    obs = PoseEstimator()(None)
    assert len(obs) == 1 and obs[0].confidence == pytest.approx(.86)


def test_pose_assist_pipeline_calls_pose_once_per_frame(tmp_path):
    from pipeline.runner import SafetyPipeline
    from pipeline.event_manager import EvidenceManager
    from tracking_rules import RuleEngine, load_rules_config
    from pathlib import Path
    from tracking_rules.schemas import Zone
    cfg = load_rules_config(str(Path(__file__).resolve().parents[1] / 'configs/rules_fusion_smoke.yaml'))
    zones = [Zone('lab', 'general', [(0,0),(1,0),(1,1),(0,1)])]
    class Source:
        fps=30.; label='fake'; is_live=False; total_frames=4
        def __init__(self): self.i=0
        def read(self):
            i=self.i; self.i+=1
            return (i<4, np.zeros((240,320,3), np.uint8), i/30, i)
        def release(self): pass
    calls=[]
    def estimator(frame):
        calls.append(1); return [pose()]
    class Recorder(SimpleIoUTracker):
        def update(self, detections, *args):
            assert any(d.class_name=='person' for d in detections)
            return super().update(detections, *args)
    engine=RuleEngine(zones,cfg,event_id_db=str(tmp_path/'seq.sqlite3'))
    pipeline=SafetyPipeline(Source(),lambda f,i: [], Recorder(),engine,EvidenceManager(str(tmp_path)),str(tmp_path),zones,
                            pose_estimator=estimator,pose_assist=PoseAssist(),save_video=False)
    summary=pipeline.run()
    assert len(calls)==4 and summary['pose_assist']['added']==4
