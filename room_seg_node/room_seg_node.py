#!/usr/bin/env python
"""room_seg_node.py — TopoRoom-Nav Phase 2+3+4 integrated node.

Responsibilities:
  Phase 2  watershed room segmentation from /grid_map/free + /grid_map/occupied_inflate
  Phase 3  multi-class object detection by hitting the existing GroundingDINO
           server on port 12181 with a 40-class home-vocabulary; per-room
           object bag maintained from agent-position + room labels.
  Phase 4  per-room LLM classification via DeepSeek, cached. RoomPrior(r, t)
           computed using offline cooccur table (Phase 1 JSON). Projected to a
           grid and published as nav_msgs/OccupancyGrid for both RViz and the
           C++ exploration_manager to consume.

Published topics:
  /room_seg/grid                nav_msgs/OccupancyGrid     — room labels
  /room_seg/colored_cloud       sensor_msgs/PointCloud2    — RGB per room
  /room_seg/centroids           geometry_msgs/PoseArray
  /room_seg/markers             visualization_msgs/MarkerArray
  /room_seg/segmentation_img    sensor_msgs/Image (mono16) — raw uint16
  /room_seg/room_prior_grid     nav_msgs/OccupancyGrid     — RoomPrior(r,t)*100

Subscribed:
  /grid_map/free, /grid_map/occupied_inflate, /habitat/camera_rgb,
  /habitat/odom, /topo_room/target_name
"""

from __future__ import annotations
import json
import os
import sys
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np
import rospy
from cv_bridge import CvBridge
from nav_msgs.msg import OccupancyGrid, Odometry
from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import PointCloud2, PointField, Image
from sensor_msgs import point_cloud2 as pc2
from std_msgs.msg import ColorRGBA, Header, String
from visualization_msgs.msg import Marker, MarkerArray

# Resolve repo root so `tools.room_seg_lib` is importable regardless of cwd.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_THIS_DIR))
from tools.room_seg_lib import RoomSegParams, segment, centroids  # noqa: E402

# 40-class household vocabulary used for multi-class GroundingDINO queries.
DETECTION_VOCAB = [
    "chair", "table", "desk", "bed", "sofa", "couch", "nightstand", "lamp",
    "bookshelf", "tv", "fridge", "microwave", "oven", "sink", "toilet",
    "bathtub", "shower", "mirror", "wardrobe", "cabinet", "kitchen counter",
    "dining table", "stool", "armchair", "ottoman", "carpet", "curtain",
    "plant", "picture", "vase", "computer", "keyboard", "monitor", "door",
    "window", "stove", "dishwasher", "washing machine", "trash can", "towel",
]
DETECTION_CAPTION = " . ".join(DETECTION_VOCAB) + " ."

ROOM_TYPES = ["kitchen", "bedroom", "bathroom", "living_room",
              "dining_room", "hallway", "office", "other"]
_TAB20 = np.array([
    [0.12, 0.47, 0.71], [1.00, 0.50, 0.05], [0.17, 0.63, 0.17],
    [0.84, 0.15, 0.16], [0.58, 0.40, 0.74], [0.55, 0.34, 0.29],
    [0.89, 0.47, 0.76], [0.50, 0.50, 0.50], [0.74, 0.74, 0.13],
    [0.09, 0.75, 0.81], [0.68, 0.78, 0.91], [1.00, 0.73, 0.47],
    [0.60, 0.87, 0.54], [1.00, 0.60, 0.59], [0.77, 0.69, 0.83],
    [0.77, 0.61, 0.58], [0.97, 0.71, 0.82], [0.78, 0.78, 0.78],
    [0.86, 0.86, 0.55], [0.62, 0.85, 0.90],
], dtype=np.float32)


def load_cooccur_table(path: str | None, targets_seed: list[str]) -> dict:
    """Returns {target: {room: P(t|c)}} from JSON if available, otherwise a
    uniform fallback so the pipeline keeps running even before Phase 1
    finishes."""
    if path and os.path.exists(path):
        try:
            blob = json.loads(Path(path).read_text())
            if "table" in blob:
                return blob["table"]
            return blob
        except Exception as e:
            rospy.logwarn("[room_seg] failed to load cooccur table %s: %s", path, e)
    rospy.logwarn("[room_seg] cooccur table not found — using uniform 1/N "
                  "fallback. Phase 1 will replace this once generated.")
    uniform = {t: {r: 1.0 / len(ROOM_TYPES) for r in ROOM_TYPES}
               for t in targets_seed}
    return uniform


class RoomSegNode:
    def __init__(self):
        rospy.init_node("room_seg_node")
        # ----- params (mirror sdf_map defaults) ----------------------------
        self.frame_id = rospy.get_param("~frame_id", "world")
        self.mpp = float(rospy.get_param("~resolution", 0.05))
        self.size_x = float(rospy.get_param("~map_size_x", 80.0))
        self.size_y = float(rospy.get_param("~map_size_y", 80.0))
        self.origin_x = float(rospy.get_param("~origin_x", -self.size_x / 2.0))
        self.origin_y = float(rospy.get_param("~origin_y", -self.size_y / 2.0))
        self.z_min = float(rospy.get_param("~z_min", -0.5))
        self.z_max = float(rospy.get_param("~z_max", 1.6))
        self.period_sec = float(rospy.get_param("~period_sec", 2.0))
        self.delta_cells = int(rospy.get_param("~delta_cells", 200))
        self.detect_period_sec = float(rospy.get_param("~detect_period_sec", 4.0))
        self.detect_box_thresh = float(rospy.get_param("~detect_box_thresh", 0.30))
        self.detect_text_thresh = float(rospy.get_param("~detect_text_thresh", 0.25))
        self.min_objs_to_classify = int(rospy.get_param("~min_objs_to_classify", 2))
        cooccur_path = rospy.get_param(
            "~cooccur_path",
            "/home/yangz/Nav/CAC/ApexNav/llm/answers/cooccur_table_hm3d.json")
        self.default_target = rospy.get_param("~default_target", "bed")
        self.gdino_port = int(rospy.get_param("~gdino_port", 12181))

        self.params = RoomSegParams(
            meters_per_pixel=self.mpp,
            wall_dilation_m=float(rospy.get_param("~wall_dilation_m", 0.30)),
            min_seed_dist_m=float(rospy.get_param("~min_seed_dist_m", 1.0)),
            seed_abs_m=float(rospy.get_param("~seed_abs_m", 0.5)),
            min_room_area_m2=float(rospy.get_param("~min_room_area_m2", 1.0)),
        )

        # ----- grid + state -------------------------------------------------
        self.H = int(round(self.size_y / self.mpp))
        self.W = int(round(self.size_x / self.mpp))
        self.free_grid = np.zeros((self.H, self.W), dtype=bool)
        self.occ_grid = np.zeros((self.H, self.W), dtype=bool)
        self.last_free_count = 0
        self.last_seg_time = 0.0
        self.last_detect_time = 0.0
        self.last_labels = np.zeros((self.H, self.W), dtype=np.int32)
        self.lock = Lock()

        # Stable IDs across frames via centroid spatial hash.
        self.id_history: "OrderedDict[tuple[int, int], int]" = OrderedDict()
        self.next_room_id = 1

        # Per-room observed-object bag and LLM-derived room-type distribution.
        self.room_objects: dict[int, Counter] = {}
        self.room_type_dist: dict[int, dict[str, float]] = {}  # room_id -> dist
        self.room_classify_inflight: set[int] = set()
        self.classify_cache: dict[tuple, dict[str, float]] = {}

        # Cooccurrence table P(t|c).
        self.cooccur = load_cooccur_table(cooccur_path,
                                          targets_seed=[self.default_target])

        # Agent pose, current target.
        self.agent_xy: tuple[float, float] | None = None
        self.target_name = self.default_target
        self.bridge = CvBridge()
        self.exec_pool = ThreadPoolExecutor(max_workers=2)

        # ----- ROS I/O ------------------------------------------------------
        self.pub_grid = rospy.Publisher("/room_seg/grid", OccupancyGrid, queue_size=1, latch=True)
        self.pub_centroids = rospy.Publisher("/room_seg/centroids", PoseArray, queue_size=1, latch=True)
        self.pub_markers = rospy.Publisher("/room_seg/markers", MarkerArray, queue_size=1, latch=True)
        self.pub_seg_img = rospy.Publisher("/room_seg/segmentation_img", Image, queue_size=1, latch=True)
        self.pub_cloud = rospy.Publisher("/room_seg/colored_cloud", PointCloud2, queue_size=1, latch=True)
        self.pub_prior = rospy.Publisher("/room_seg/room_prior_grid", OccupancyGrid, queue_size=1, latch=True)

        rospy.Subscriber("/grid_map/free", PointCloud2, self.cb_free, queue_size=1)
        rospy.Subscriber("/grid_map/occupied_inflate", PointCloud2, self.cb_occ, queue_size=1)
        rospy.Subscriber("/habitat/camera_rgb", Image, self.cb_rgb, queue_size=1)
        rospy.Subscriber("/habitat/odom", Odometry, self.cb_odom, queue_size=5)
        rospy.Subscriber("/topo_room/target_name", String, self.cb_target, queue_size=1)

        # Lazy import: only used when actually issuing requests (avoids
        # pulling lavis/groundingdino at module load).
        try:
            from vlm.detector.grounding_dino import GroundingDINOClient
            self.gdino = GroundingDINOClient(port=self.gdino_port)
        except Exception as e:
            rospy.logwarn("[room_seg] GroundingDINOClient unavailable: %s", e)
            self.gdino = None

        self.timer = rospy.Timer(rospy.Duration(0.5), self.maybe_segment)
        rospy.loginfo(
            "[room_seg] ready: frame=%s grid=%dx%d res=%.3f origin=(%.1f,%.1f) "
            "target=%s vocab=%d", self.frame_id, self.W, self.H, self.mpp,
            self.origin_x, self.origin_y, self.target_name, len(DETECTION_VOCAB))

    # ----- coordinates -----------------------------------------------------
    def world_to_grid(self, wx: float, wy: float) -> tuple[int, int] | None:
        cx = int((wx - self.origin_x) / self.mpp)
        cy = int((wy - self.origin_y) / self.mpp)
        if 0 <= cx < self.W and 0 <= cy < self.H:
            return cy, cx
        return None

    # ----- callbacks --------------------------------------------------------
    def _project_pc(self, msg: PointCloud2) -> np.ndarray:
        grid = np.zeros((self.H, self.W), dtype=bool)
        try:
            it = pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
            pts = np.fromiter(
                (v for p in it for v in p), dtype=np.float32).reshape(-1, 3)
        except Exception as e:
            rospy.logwarn_throttle(5, "[room_seg] read_points failed: %s", e)
            return grid
        if pts.size == 0:
            return grid
        m = (pts[:, 2] >= self.z_min) & (pts[:, 2] <= self.z_max)
        pts = pts[m]
        if pts.size == 0:
            return grid
        cx = ((pts[:, 0] - self.origin_x) / self.mpp).astype(np.int32)
        cy = ((pts[:, 1] - self.origin_y) / self.mpp).astype(np.int32)
        ok = (cx >= 0) & (cx < self.W) & (cy >= 0) & (cy < self.H)
        grid[cy[ok], cx[ok]] = True
        return grid

    def cb_free(self, msg: PointCloud2):
        g = self._project_pc(msg)
        with self.lock:
            self.free_grid = g

    def cb_occ(self, msg: PointCloud2):
        g = self._project_pc(msg)
        with self.lock:
            self.occ_grid = g

    def cb_odom(self, msg: Odometry):
        self.agent_xy = (float(msg.pose.pose.position.x),
                         float(msg.pose.pose.position.y))

    def cb_target(self, msg: String):
        if msg.data and msg.data != self.target_name:
            rospy.loginfo("[room_seg] target -> '%s'", msg.data)
            self.target_name = msg.data
            # Force re-publishing prior with new target.
            self.publish_prior_grid()

    def cb_rgb(self, msg: Image):
        if self.gdino is None:
            return
        now = time.time()
        if (now - self.last_detect_time) < self.detect_period_sec:
            return
        if self.agent_xy is None:
            return
        # Find agent's current room id.
        with self.lock:
            labels = self.last_labels
        if labels.max() == 0:
            return
        idx = self.world_to_grid(*self.agent_xy)
        if idx is None or labels[idx] == 0:
            return
        room_id = int(labels[idx])

        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, "rgb8")
        except Exception as e:
            rospy.logwarn_throttle(10, "[room_seg] cv_bridge fail: %s", e)
            return
        self.last_detect_time = now
        # Fire detection off the callback thread.
        self.exec_pool.submit(self._do_detection, rgb, room_id)

    # ----- multi-class detection -------------------------------------------
    def _do_detection(self, rgb: np.ndarray, room_id: int):
        try:
            det = self.gdino.predict(
                rgb,
                caption=DETECTION_CAPTION,
                box_threshold=self.detect_box_thresh,
                text_threshold=self.detect_text_thresh,
            )
            phrases = [p.strip().lower() for p in det.phrases] if det.phrases else []
        except Exception as e:
            rospy.logwarn_throttle(10, "[room_seg] gdino detect fail: %s", e)
            return
        if not phrases:
            return
        # Only count words that match our 40-class vocab.
        vocab = set(DETECTION_VOCAB)
        kept = []
        for p in phrases:
            # phrases may be multi-word; pick the longest matching token.
            words = p.split()
            best = None
            for n in (3, 2, 1):
                for i in range(len(words) - n + 1):
                    token = " ".join(words[i:i + n])
                    if token in vocab:
                        best = token
                        break
                if best:
                    break
            if best:
                kept.append(best)
        if not kept:
            return
        with self.lock:
            bag = self.room_objects.setdefault(room_id, Counter())
            for k in kept:
                bag[k] += 1
        rospy.loginfo_throttle(
            8, "[room_seg] room %d observed: %s (bag size=%d)",
            room_id, ", ".join(kept), sum(bag.values()))
        # Trigger LLM classify when this room has enough distinct observations.
        if len({k for k, v in bag.items() if v >= 2}) >= self.min_objs_to_classify:
            self.exec_pool.submit(self._classify_room, room_id)

    # ----- LLM room classification -----------------------------------------
    def _classify_room(self, room_id: int):
        if room_id in self.room_classify_inflight:
            return
        with self.lock:
            bag = dict(self.room_objects.get(room_id, Counter()))
        if not bag:
            return
        # Use a stable bag key (top-6 most frequent objects) for caching.
        items = sorted(bag.items(), key=lambda x: -x[1])[:6]
        cache_key = tuple(k for k, _ in items)
        if cache_key in self.classify_cache:
            dist = self.classify_cache[cache_key]
            with self.lock:
                self.room_type_dist[room_id] = dist
            self.publish_prior_grid()
            return
        self.room_classify_inflight.add(room_id)
        try:
            dist = self._call_llm_classify(list(cache_key))
        except Exception as e:
            rospy.logwarn("[room_seg] LLM classify fail: %s", e)
            dist = {r: 1.0 / len(ROOM_TYPES) for r in ROOM_TYPES}
        finally:
            self.room_classify_inflight.discard(room_id)
        self.classify_cache[cache_key] = dist
        with self.lock:
            self.room_type_dist[room_id] = dist
        rospy.loginfo(
            "[room_seg] room %d objects=%s -> top room: %s (%.2f)",
            room_id, ",".join(cache_key),
            max(dist, key=dist.get), max(dist.values()))
        self.publish_prior_grid()

    def _call_llm_classify(self, objects: list[str]) -> dict[str, float]:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            return {r: 1.0 / len(ROOM_TYPES) for r in ROOM_TYPES}
        try:
            from openai import OpenAI
        except Exception:
            return {r: 1.0 / len(ROOM_TYPES) for r in ROOM_TYPES}
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        prompt = (
            "A room in a typical residential home contains the following "
            f"observed objects: {objects}. Estimate the probability "
            "distribution over these room types: "
            f"{ROOM_TYPES}. Respond with ONLY a strict JSON object mapping "
            "each room type to a probability in [0,1] summing to 1, no "
            "explanation. Example: {\"kitchen\":0.6, \"bedroom\":0.05, ...}")
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        txt = resp.choices[0].message.content.strip()
        # Robust JSON extraction.
        import re
        m = re.search(r"\{[^{}]*\}", txt, flags=re.DOTALL)
        if not m:
            return {r: 1.0 / len(ROOM_TYPES) for r in ROOM_TYPES}
        try:
            d = json.loads(m.group(0))
        except Exception:
            return {r: 1.0 / len(ROOM_TYPES) for r in ROOM_TYPES}
        # Project onto our room types, clip, renormalize.
        out = {r: float(d.get(r, 0.0)) for r in ROOM_TYPES}
        s = sum(max(v, 0.0) for v in out.values())
        if s <= 0:
            return {r: 1.0 / len(ROOM_TYPES) for r in ROOM_TYPES}
        return {r: max(out[r], 0.0) / s for r in ROOM_TYPES}

    # ----- room prior grid --------------------------------------------------
    def publish_prior_grid(self):
        with self.lock:
            labels = self.last_labels.copy()
            type_dist = dict(self.room_type_dist)
            target = self.target_name
        n_rooms_seen = int(labels.max())
        if n_rooms_seen == 0:
            return
        cooccur_row = self.cooccur.get(target)
        if cooccur_row is None:
            # Try mapping unknown targets (e.g., "tv_monitor" → "tv").
            for k in (target, target.replace("_", " "),
                      target.split("_")[0], "other"):
                if k in self.cooccur:
                    cooccur_row = self.cooccur[k]
                    break
        if cooccur_row is None:
            return
        # Per-room prior: sum_c P(t|c) * P(c|O_r). Unclassified rooms use
        # uniform P(c)=1/N → constant prior = mean(P(t|c)).
        uniform_prior = float(sum(cooccur_row.values()) / len(ROOM_TYPES))
        prior_by_room: dict[int, float] = {}
        for rid in np.unique(labels):
            if rid == 0:
                continue
            d = type_dist.get(int(rid))
            if d is None:
                prior_by_room[int(rid)] = uniform_prior
            else:
                prior_by_room[int(rid)] = float(
                    sum(cooccur_row.get(c, 0.0) * d.get(c, 0.0) for c in ROOM_TYPES))
        # Normalise priors so the highest room cell has prior ~1.0; this keeps
        # the C++ value-bump bounded.
        if prior_by_room:
            mx = max(prior_by_room.values())
            if mx > 0:
                prior_by_room = {k: v / mx for k, v in prior_by_room.items()}

        grid = np.full((self.H, self.W), -1, dtype=np.int8)
        for rid, val in prior_by_room.items():
            mask = labels == rid
            grid[mask] = int(np.clip(round(val * 100), 0, 100))
        msg = OccupancyGrid()
        msg.header = Header(stamp=rospy.Time.now(), frame_id=self.frame_id)
        msg.info.resolution = self.mpp
        msg.info.width = self.W
        msg.info.height = self.H
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.flatten().tolist()
        self.pub_prior.publish(msg)

    # ----- segmentation -----------------------------------------------------
    def maybe_segment(self, _event):
        now = time.time()
        with self.lock:
            free = self.free_grid.copy()
            occ = self.occ_grid.copy()
        free_count = int(free.sum())
        if free_count < 200:
            return
        if (now - self.last_seg_time) < self.period_sec:
            return
        if abs(free_count - self.last_free_count) < self.delta_cells \
                and self.last_seg_time > 0:
            return

        t0 = time.perf_counter()
        free_mask = free & ~occ
        labels, _dist, _ = segment(free_mask, self.params)
        labels = self.stabilize_ids(labels)
        elapsed = (time.perf_counter() - t0) * 1000
        with self.lock:
            self.last_labels = labels
        self.last_seg_time = now
        self.last_free_count = free_count

        stamp = rospy.Time.now()
        self.publish_outputs(labels, stamp)
        self.publish_prior_grid()
        rospy.loginfo_throttle(
            5, "[room_seg] segmented: free=%d rooms=%d %.0fms",
            free_count, int(labels.max()), elapsed)

    # ----- stable room ids --------------------------------------------------
    def stabilize_ids(self, labels: np.ndarray) -> np.ndarray:
        out = np.zeros_like(labels, dtype=np.int32)
        for rid, my, mx, _ in centroids(labels):
            wy = self.origin_y + (my + 0.5) * self.mpp
            wx = self.origin_x + (mx + 0.5) * self.mpp
            bucket = (int(round(wx / 0.5)), int(round(wy / 0.5)))
            stable = self.id_history.get(bucket)
            if stable is None:
                stable = self.next_room_id
                self.id_history[bucket] = stable
                self.next_room_id += 1
            out[labels == rid] = stable
        return out

    # ----- publishing -------------------------------------------------------
    def publish_outputs(self, labels: np.ndarray, stamp):
        # 1) OccupancyGrid
        grid_msg = OccupancyGrid()
        grid_msg.header = Header(stamp=stamp, frame_id=self.frame_id)
        grid_msg.info.resolution = self.mpp
        grid_msg.info.width = self.W
        grid_msg.info.height = self.H
        grid_msg.info.origin.position.x = self.origin_x
        grid_msg.info.origin.position.y = self.origin_y
        grid_msg.info.origin.orientation.w = 1.0
        scaled = np.where(
            labels > 0, 1 + ((labels - 1) % 99).astype(np.int16), -1)
        grid_msg.data = scaled.astype(np.int8).flatten().tolist()
        self.pub_grid.publish(grid_msg)

        # 2) PoseArray + MarkerArray
        pa = PoseArray()
        pa.header = Header(stamp=stamp, frame_id=self.frame_id)
        centroid_list = centroids(labels)
        type_dist = dict(self.room_type_dist)
        for rid, my, mx, _ in centroid_list:
            p = Pose()
            p.position.x = self.origin_x + (mx + 0.5) * self.mpp
            p.position.y = self.origin_y + (my + 0.5) * self.mpp
            p.position.z = 0.0
            p.orientation.w = 1.0
            pa.poses.append(p)
        self.pub_centroids.publish(pa)

        ma = MarkerArray()
        del_all = Marker(); del_all.header = pa.header; del_all.action = Marker.DELETEALL
        ma.markers.append(del_all)
        for rid, my, mx, npx in centroid_list:
            wx = self.origin_x + (mx + 0.5) * self.mpp
            wy = self.origin_y + (my + 0.5) * self.mpp
            color = _TAB20[(rid - 1) % len(_TAB20)]
            txt = Marker(); txt.header = pa.header; txt.ns = "room_label"
            txt.id = int(rid); txt.type = Marker.TEXT_VIEW_FACING; txt.action = Marker.ADD
            txt.pose.position.x = wx; txt.pose.position.y = wy; txt.pose.position.z = 1.6
            txt.pose.orientation.w = 1.0; txt.scale.z = 0.5
            txt.color = ColorRGBA(1.0, 1.0, 1.0, 1.0)
            area_m2 = npx * self.mpp * self.mpp
            d = type_dist.get(int(rid))
            label_str = ""
            if d:
                top = max(d, key=d.get)
                label_str = f"\n{top}({d[top]:.2f})"
            txt.text = f"R{rid} ({area_m2:.1f}m²){label_str}"
            ma.markers.append(txt)
            sp = Marker(); sp.header = pa.header; sp.ns = "room_dot"
            sp.id = int(rid); sp.type = Marker.SPHERE; sp.action = Marker.ADD
            sp.pose.position.x = wx; sp.pose.position.y = wy; sp.pose.position.z = 0.1
            sp.pose.orientation.w = 1.0
            sp.scale.x = sp.scale.y = sp.scale.z = 0.35
            sp.color = ColorRGBA(float(color[0]), float(color[1]), float(color[2]), 1.0)
            ma.markers.append(sp)
        self.pub_markers.publish(ma)

        # 3) Colored PointCloud2
        ys, xs = np.where(labels > 0)
        if len(ys) > 0:
            rids = labels[ys, xs]
            wxs = self.origin_x + (xs.astype(np.float32) + 0.5) * self.mpp
            wys = self.origin_y + (ys.astype(np.float32) + 0.5) * self.mpp
            wzs = np.full_like(wxs, 0.02)
            ci = (rids - 1) % len(_TAB20)
            rgb_tab = (_TAB20 * 255).astype(np.uint32)
            rs = rgb_tab[ci, 0]; gs = rgb_tab[ci, 1]; bs = rgb_tab[ci, 2]
            rgb_packed = (rs << 16) | (gs << 8) | bs
            rgb_float = np.frombuffer(rgb_packed.astype(np.uint32).tobytes(),
                                      dtype=np.float32)
            cd = np.zeros(len(ys), dtype=[
                ("x", np.float32), ("y", np.float32),
                ("z", np.float32), ("rgb", np.float32)])
            cd["x"] = wxs; cd["y"] = wys; cd["z"] = wzs; cd["rgb"] = rgb_float
            fields = [
                PointField("x", 0, PointField.FLOAT32, 1),
                PointField("y", 4, PointField.FLOAT32, 1),
                PointField("z", 8, PointField.FLOAT32, 1),
                PointField("rgb", 12, PointField.FLOAT32, 1),
            ]
            pc_msg = PointCloud2()
            pc_msg.header = pa.header
            pc_msg.height = 1; pc_msg.width = len(ys)
            pc_msg.fields = fields
            pc_msg.is_bigendian = False
            pc_msg.point_step = 16; pc_msg.row_step = 16 * len(ys)
            pc_msg.is_dense = True
            pc_msg.data = cd.tobytes()
            self.pub_cloud.publish(pc_msg)

        # 4) Raw uint16 image
        img = Image(); img.header = pa.header
        img.height = self.H; img.width = self.W
        img.encoding = "mono16"; img.step = self.W * 2
        img.is_bigendian = 0
        img.data = labels.astype(np.uint16).tobytes()
        self.pub_seg_img.publish(img)


def main():
    try:
        node = RoomSegNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == "__main__":
    main()
