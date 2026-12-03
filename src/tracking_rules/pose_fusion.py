"""Conservative detection-level pose assistance; ByteTrack still owns IDs.

Only current-frame measurements are used. No synthetic feet or stale poses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .geometry import bbox_area, intersection_area, point_in_bbox
from .pose_association import box_iou
from .schemas import Detection, PoseObservation


@dataclass
class PoseFusionStats:
    added: int = 0
    confirmed: int = 0
    suppressed: int = 0

    def as_dict(self):
        return vars(self).copy()


class PoseAssist:
    """Fuse reliable person poses into detector output, without changing IDs.

    Matched boxes keep detector geometry. An isolated pose may supply a missing
    detection. Ambiguous overlap is deliberately rejected, even if that costs
    recall. Confidence is a real model box score, not a sum or invented score.
    """

    def __init__(self, min_box_conf: float = 0.6, min_keypoint_conf: float = 0.5):
        for value in (min_box_conf, min_keypoint_conf):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Pose assist thresholds must be in [0, 1]')
        self.min_box_conf = min_box_conf
        self.min_keypoint_conf = min_keypoint_conf
        self.stats = PoseFusionStats()

    def _visible_upper(self, pose):
        return [(i, (x, y)) for i, (x, y, c) in enumerate(pose.keypoints[:13])
                if i in (0, 5, 6, 11, 12) and math.isfinite(c)
                and math.isfinite(x) and math.isfinite(y)
                and (x != 0 or y != 0) and c >= self.min_keypoint_conf
                and point_in_bbox((x, y), pose.bbox)]

    def _quality(self, pose):
        score = pose.confidence
        if (score is None or not math.isfinite(score) or not self.min_box_conf <= score <= 1
                or not all(math.isfinite(v) for v in pose.bbox) or bbox_area(pose.bbox) <= 0):
            return []
        points = self._visible_upper(pose)
        return points if len(points) >= 2 and any(i in (5, 6) for i, _ in points) else []

    @staticmethod
    def _ambiguous(pose, box, points):
        inter = intersection_area(pose.bbox, box)
        smaller = min(bbox_area(pose.bbox), bbox_area(box))
        return (box_iou(pose.bbox, box) >= 0.15
                or (smaller > 0 and inter / smaller >= 0.6)
                or sum(point_in_bbox(p, box) for _, p in points) >= 2)

    def fuse(self, detections: Sequence[Detection], poses: Sequence[PoseObservation]):
        result = list(detections)
        original = [i for i, d in enumerate(result) if d.class_name == 'person']
        used = set()
        candidates = [(pose, self._quality(pose)) for pose in poses]
        for pose, points in sorted((p for p in candidates if p[1]),
                                   key=lambda p: p[0].confidence, reverse=True):
            overlapping = [i for i, d in enumerate(result) if d.class_name == 'person'
                           and self._ambiguous(pose, d.bbox, points)]
            # Confirm a single, strongly aligned original detection; do not let
            # two poses boost the same detection or promote an ambiguous match.
            if len(overlapping) == 1:
                i = overlapping[0]
                d = result[i]
                if i in original and i not in used and box_iou(pose.bbox, d.bbox) >= 0.5:
                    used.add(i)
                    if d.confidence < self.min_box_conf <= pose.confidence:
                        result[i] = Detection('person', pose.confidence, d.bbox)
                        self.stats.confirmed += 1
                    continue
            if overlapping:
                self.stats.suppressed += 1
                continue
            result.append(Detection('person', pose.confidence, pose.bbox))
            self.stats.added += 1
        return result
