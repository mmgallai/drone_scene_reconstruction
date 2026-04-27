#!/usr/bin/env python3
"""
SAM3 Detector Node
==================
Uses Meta's Segment Anything Model 3 (SAM3) via Ultralytics to detect
and segment the target object in the drone's camera feed using a text prompt.
No training or fiducial markers required — zero-shot detection.

Topics published:
  /sam3/detected     (std_msgs/Bool)     - True when target is visible
  /sam3/debug_image  (sensor_msgs/Image) - annotated frame with mask overlay
  /sam3/centroid_x   (std_msgs/Float32)  - target centroid X, normalized [0,1]
  /sam3/centroid_y   (std_msgs/Float32)  - target centroid Y, normalized [0,1]
  /sam3/distance     (std_msgs/Float32)  - estimated distance to target (meters)

Topics subscribed:
  /drone/camera/image_raw  (sensor_msgs/Image)        - drone camera feed
  /drone/pose              (geometry_msgs/PoseStamped) - drone world pose
  /mission/state           (std_msgs/String)           - current mission state

Detection strategy:
  SEARCH / APPROACH  → SAM3 runs every DETECTION_STRIDE frames (~800ms inference)
  ORBIT_LOW / HIGH   → OpenCV CSRT tracker (~1ms), SAM3 only on tracker loss
"""

import os
import time
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, String
from geometry_msgs.msg import PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
# cv_bridge is NOT used here — its C extension is compiled against numpy 1.x
# and fails with our numpy 2.x PYTHONPATH injection. Images are decoded manually.

from ultralytics.models.sam import SAM, SAM3SemanticPredictor
from ultralytics.engine.model import Model as _UltralyticsModel

from drone_recon import targets as _targets


class SAM3Semantic(SAM):
    """
    SAM subclass wired to SAM3SemanticPredictor so that text-prompted
    (zero-shot) segmentation works with the facebook/sam3 weights.

    The stock SAM class selects SAM3Predictor (interactive / geometric) for
    any file whose stem contains 'sam3', but the facebook/sam3 checkpoint is
    for the semantic (vision-language) architecture.  The two differences:
      1. _load  → calls build_sam3_image_model instead of build_interactive_sam3
      2. task_map → returns SAM3SemanticPredictor
      3. predict → passes 'text' via the prompts dict (the only path that
                   reaches SAM3SemanticPredictor.inference's text= parameter)
    """

    def _load(self, weights: str, task=None):
        from ultralytics.models.sam.build_sam3 import build_sam3_image_model
        self.model = build_sam3_image_model(weights)

    @property
    def task_map(self):
        return {'segment': {'predictor': SAM3SemanticPredictor}}

    def predict(self, source, stream=False, text=None, **kwargs):
        prompts = {'text': text} if text else {}
        return _UltralyticsModel.predict(self, source, stream,
                                         prompts=prompts, **kwargs)


# ── Parameters ────────────────────────────────────────────────────────────────

# SAM3 stride: run every Nth frame during search/approach (~800ms inference)
DETECTION_STRIDE = 2

# Keep detected=True for this many seconds after the last positive hit.
STICKY_SECS = 2.0

# States in which we use the tracker instead of SAM3
TRACKER_STATES = {'ORBIT_LOW', 'ORBIT_HIGH', 'CLIMB'}

# How many consecutive tracker failures before we fall back to SAM3
TRACKER_FAIL_LIMIT = 5

# message_filters sync window. RGB at 15Hz, depth at 10Hz, pose at 20Hz
# means the worst-case gap between an RGB frame and the nearest depth
# frame is ~50ms. 100ms slop is comfortable headroom.
SYNC_QUEUE_SIZE = 10
SYNC_SLOP_SECS  = 0.10

# RGB camera: must match SDF (1280×720, hfov=90°)
IMG_W, IMG_H = 1280, 720
FX = IMG_W / (2.0 * np.tan(np.radians(45.0)))  # = 640.0 px

# Depth camera: must match SDF (640×480, hfov=90°, near 0.05, far 20)
DEPTH_W, DEPTH_H = 640, 480
DEPTH_FX = DEPTH_W / 2.0      # = 320 px (hfov=90 → fx = w/2)
DEPTH_NEAR, DEPTH_FAR = 0.05, 20.0
DEPTH_PATCH_HALF = 5          # 11×11 sample patch around the centroid


# ── Node ──────────────────────────────────────────────────────────────────────

class SAM3DetectorNode(Node):
    """
    Runs SAM3 on the drone camera stream.
    Detects the target via text prompt and publishes segmentation results.

    Text-prompted segmentation means:
      - We describe the target in plain English (e.g. "fire hydrant")
      - SAM3 segments ALL matching instances in the frame
      - We pick the largest mask as the primary target
    """

    def __init__(self):
        super().__init__('sam3_detector')

        # ── ROS Parameters ──────────────────────────────────────────────
        self.declare_parameter('target_prompt', 'fire hydrant')
        self.declare_parameter('model_size',    'b')   # 'b' (base) or 'l' (large)
        self.declare_parameter('confidence',    0.35)
        self.declare_parameter('model_path',
            os.path.expanduser('~/ros2_ws/build/drone_recon/sam3/sam3.pt'))

        prompt     = self.get_parameter('target_prompt').value
        model_size = self.get_parameter('model_size').value
        self.conf  = self.get_parameter('confidence').value

        # Normalize prompt and pull target config (height, prune box, etc.)
        # from the shared targets table.
        self.target_prompt = prompt.strip()
        self.target_cfg    = _targets.get(self.target_prompt)
        self.target_height = self.target_cfg['height_m']

        # ── Load SAM3 ───────────────────────────────────────────────────
        # Path is configurable via the 'model_path' ROS parameter so it works
        # both on the host (~/ros2_ws/...) and inside Docker (/root/ros2_ws/...).
        sam3_path = self.get_parameter('model_path').value
        self.get_logger().info(f'Loading SAM3 from {sam3_path} ...')
        self.model = SAM3Semantic(sam3_path)
        self.model.to('cuda')
        self.get_logger().info(
            f'SAM3 ready  |  target: "{self.target_prompt}"  '
            f'|  target height: {self.target_height}m')

        # ── Publishers ──────────────────────────────────────────────────
        self.pub_detected   = self.create_publisher(Bool,   '/sam3/detected',    10)
        self.pub_debug      = self.create_publisher(Image,  '/sam3/debug_image', 10)
        self.pub_centroid_x = self.create_publisher(Float32,'/sam3/centroid_x',  10)
        self.pub_centroid_y = self.create_publisher(Float32,'/sam3/centroid_y',  10)
        self.pub_distance   = self.create_publisher(Float32,'/sam3/distance',    10)

        # ── Subscribers ─────────────────────────────────────────────────
        # Synchronized image / depth / pose via message_filters so we
        # process triplets that share a timestamp (within SYNC_SLOP_SECS).
        # This replaces the previous "snapshot self._latest_depth at SAM3
        # input time" hack with proper timestamp-based pairing.
        self._mf_image = Subscriber(self, Image,       '/drone/camera/image_raw')
        self._mf_depth = Subscriber(self, Image,       '/drone/depth_camera/image_raw')
        self._mf_pose  = Subscriber(self, PoseStamped, '/drone/pose')
        self._sync = ApproximateTimeSynchronizer(
            [self._mf_image, self._mf_depth, self._mf_pose],
            queue_size=SYNC_QUEUE_SIZE,
            slop=SYNC_SLOP_SECS,
        )
        self._sync.registerCallback(self._cb_synced)
        # State changes are infrequent and don't need to share a timestamp
        # with the camera stream — keep this as a plain subscriber.
        self.sub_state = self.create_subscription(
            String, '/mission/state', self._cb_mission_state, 10)
        # Emit a warning if no synced triplet has arrived for this long.
        # Catches the "depth topic stopped publishing → sync stalls" failure.
        self._last_sync_time = 0.0
        self._sync_warned    = False
        self._stall_check    = self.create_timer(2.0, self._check_sync_stall)

        # ── Internal state ──────────────────────────────────────────────
        self.frame_count       = 0
        self.drone_z           = 0.0
        self._detected         = False
        self._last_detect_time = 0.0
        self._total_detections = 0
        # Latest depth image as float32 (H, W) array, plus the depth frame
        # captured at SAM3 input time (so we sample the depth that matches
        # the RGB SAM3 actually saw — the drone moves during inference).
        self._latest_depth     = None
        self._depth_for_sam3   = None
        # Counters for distance-source telemetry
        self._n_dist_depth     = 0
        self._n_dist_bbox      = 0

        # ── Tracker state ────────────────────────────────────────────────
        self._mission_state    = 'SEARCH'
        self._tracker          = None   # OpenCV CSRT tracker instance
        self._tracker_failures = 0      # consecutive frames tracker lost target

    # ──────────────────────────────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────────────────────────────

    def _check_sync_stall(self):
        """Periodic sentinel: if the ATS sync hasn't fired in a while,
        warn so the user knows depth or pose isn't flowing."""
        now = time.monotonic()
        if self._last_sync_time == 0.0:
            return  # haven't received our first triplet yet — startup grace
        if (now - self._last_sync_time) > 5.0 and not self._sync_warned:
            self._sync_warned = True
            self.get_logger().warn(
                'No synced image/depth/pose triplet for >5s — check that '
                '/drone/camera/image_raw, /drone/depth_camera/image_raw, '
                'and /drone/pose are all publishing with valid stamps.')

    @staticmethod
    def _decode_depth(msg: Image):
        """Decode a 32FC1 depth image as an (H,W) float32 numpy array.
        Returns None on shape/encoding error."""
        if msg.height == 0 or msg.width == 0 or len(msg.data) == 0:
            return None
        try:
            arr = np.frombuffer(bytes(msg.data), dtype=np.float32)
            return arr.reshape(msg.height, msg.width)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _rgb_norm_to_depth_pixel(cx_norm: float, cy_norm: float):
        """Map a SAM3 mask centroid in normalized RGB coords [0,1]² to a
        pixel in the depth image. Both cameras share an optical center and
        hfov=90°, so horizontal coords scale linearly. Vertically the depth
        camera sees a wider FOV (480/320 vs 720/640), so we recover the
        common ray angle and reproject it through the depth camera's
        focal length.
            angle_y = (ry_rgb - cy_rgb) / fy_rgb
            ry_depth = cy_depth + angle_y * fy_depth
        """
        # Horizontal: same hfov → preserve normalized X
        dx = int(round(cx_norm * DEPTH_W))
        # Vertical: ry_rgb in pixels → angle → depth pixel
        ry_rgb_px = cy_norm * IMG_H
        angle_y = (ry_rgb_px - IMG_H / 2.0) / FX        # fx == fy for square pixels
        dy = int(round(DEPTH_H / 2.0 + angle_y * DEPTH_FX))
        # Clamp inside the depth image
        dx = max(0, min(DEPTH_W - 1, dx))
        dy = max(0, min(DEPTH_H - 1, dy))
        return dx, dy

    def _depth_distance(self, cx_norm: float, cy_norm: float) -> float:
        """
        Sample the depth image at the SAM3 mask centroid, return slant
        range from the camera to the target in meters. Returns NaN if no
        depth is available or the patch is mostly invalid (NaN / 0 /
        beyond far clip).

        The depth camera reports Z (distance along the optical axis), but
        mission_node consumes `dist` as a slant range along the world ray.
        We multiply Z by sqrt(rx² + ry² + 1) where rx,ry are the optical-
        frame ray offsets, which is exactly Z / cos(angle_off_axis).
        """
        depth = self._depth_for_sam3
        if depth is None:
            return float('nan')

        dx, dy = self._rgb_norm_to_depth_pixel(cx_norm, cy_norm)
        H, W = depth.shape
        x0, x1 = max(0, dx - DEPTH_PATCH_HALF), min(W, dx + DEPTH_PATCH_HALF + 1)
        y0, y1 = max(0, dy - DEPTH_PATCH_HALF), min(H, dy + DEPTH_PATCH_HALF + 1)
        patch = depth[y0:y1, x0:x1]
        valid = patch[(patch > DEPTH_NEAR) & (patch < DEPTH_FAR) & np.isfinite(patch)]
        # Need a minimum number of samples to be robust to single-pixel noise
        if valid.size < max(3, patch.size // 4):
            return float('nan')

        z = float(np.median(valid))
        # Convert Z → slant range
        rx = (dx - DEPTH_W / 2.0) / DEPTH_FX
        ry = (dy - DEPTH_H / 2.0) / DEPTH_FX  # square pixels: fy == fx
        return z * float(np.sqrt(rx * rx + ry * ry + 1.0))

    def _cb_mission_state(self, msg: String):
        prev = self._mission_state
        self._mission_state = msg.data
        # Reset tracker when leaving orbit (e.g. re-running the mission)
        if prev in TRACKER_STATES and msg.data not in TRACKER_STATES:
            self._tracker = None
            self._tracker_failures = 0

    def _cb_synced(self, img_msg: Image, depth_msg: Image, pose_msg: PoseStamped):
        """
        Synchronized callback. Fires when an RGB frame, a depth frame,
        and a drone pose all share a timestamp within SYNC_SLOP_SECS.

        The previous architecture used three independent subscribers and
        cached the latest of each, which meant SAM3 could process an image
        from T0 against pose from T0+50ms and depth from T0+100ms (and even
        worse during the ~800ms SAM3 inference). Now all three come from
        the same instant — depth-derived distance, pose-derived target ray,
        and the SAM3 mask all describe the same moment in time.
        """
        self._last_sync_time = time.monotonic()
        self._sync_warned    = False

        self.frame_count += 1

        # Guard: skip empty/zero-dimension frames
        if len(img_msg.data) == 0 or img_msg.width == 0 or img_msg.height == 0:
            return

        # Decode image manually (avoids cv_bridge numpy 1.x/2.x ABI conflict).
        # ros_gz_bridge publishes rgb8; we need BGR for OpenCV/SAM3.
        raw = np.frombuffer(bytes(img_msg.data), dtype=np.uint8)
        frame = raw.reshape(img_msg.height, img_msg.width, 3)[:, :, ::-1].copy()

        # Decode the matched depth frame and bind it for _depth_distance.
        self._depth_for_sam3 = self._decode_depth(depth_msg)

        # Pose is also synced to this same instant.
        self.drone_z = pose_msg.pose.position.z

        use_tracker = (
            self._mission_state in TRACKER_STATES
            and self._tracker is not None
            and self._tracker_failures < TRACKER_FAIL_LIMIT
        )

        if use_tracker:
            detected, cx, cy, dist, debug = self._track(frame)
            elapsed_ms = 0.0
            mode = 'TRK'
        else:
            # SAM3 stride only applies outside orbit (during orbit we only
            # reach here when the tracker is absent or has failed)
            if (self._mission_state not in TRACKER_STATES
                    and self.frame_count % DETECTION_STRIDE != 0):
                return

            t0 = time.monotonic()
            results = self.model.predict(
                source=frame,
                text=[self.target_prompt],
                conf=self.conf,
                imgsz=644,
                verbose=False,
                device='cuda',
            )
            elapsed_ms = (time.monotonic() - t0) * 1000
            detected, cx, cy, dist, debug, bbox = self._parse(results, frame)

            # Initialize / re-initialize tracker on every successful SAM3 hit
            if detected and bbox is not None:
                self._tracker = cv2.TrackerMIL_create()
                self._tracker.init(frame, bbox)
                self._tracker_failures = 0
            mode = 'SAM3'

        # Sticky flag logic
        now = time.monotonic()
        if detected:
            self._last_detect_time = now
            if not self._detected:
                self._total_detections += 1
                total = self._n_dist_depth + self._n_dist_bbox
                src_mix = (f'  depth/bbox={self._n_dist_depth}/{self._n_dist_bbox}'
                           if total > 0 else '')
                self.get_logger().info(
                    f' [{mode}] #{self._total_detections} detected '
                    f'"{self.target_prompt}"  '
                    f'dist={dist:.2f}m  cx={cx:.2f}'
                    + (f'  inference={elapsed_ms:.0f}ms' if elapsed_ms else '')
                    + src_mix)
            self._detected = True
        else:
            if now - self._last_detect_time > STICKY_SECS:
                self._detected = False

        self._publish(img_msg.header, detected, debug, cx, cy, dist)

    # ──────────────────────────────────────────────────────────────────────
    # Result Parsing
    # ──────────────────────────────────────────────────────────────────────

    def _parse(self, results, frame):
        """
        Extract the best mask from SAM3 results.
        Returns: (detected, cx_norm, cy_norm, distance_m, debug_frame, bbox_xywh)
        bbox_xywh is the bounding rect (x,y,w,h) for tracker init, or None.
        """
        h, w = frame.shape[:2]
        debug = frame.copy()
        cx_norm = cy_norm = 0.5
        dist = 0.0
        bbox = None

        if not results or results[0].masks is None:
            return False, cx_norm, cy_norm, dist, debug, bbox

        masks_tensor = results[0].masks.data
        if masks_tensor.shape[0] == 0:
            return False, cx_norm, cy_norm, dist, debug, bbox

        # Pick the largest mask
        areas   = [m.sum().item() for m in masks_tensor]
        best_i  = int(np.argmax(areas))
        mask_np = masks_tensor[best_i].cpu().numpy().astype(np.uint8)

        if mask_np.shape != (h, w):
            mask_np = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)

        M = cv2.moments(mask_np)
        if M['m00'] < 1:
            return False, cx_norm, cy_norm, dist, debug, bbox

        cx_px = M['m10'] / M['m00']
        cy_px = M['m01'] / M['m00']
        cx_norm = cx_px / w
        cy_norm = cy_px / h

        contours, _ = cv2.findContours(
            mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
            bbox = (x, y, bw, bh)

            # Primary: depth camera reading at the mask centroid.
            # Fallback: bbox height + assumed real-world target height.
            dist_src = 'bbox'
            d_depth = self._depth_distance(cx_norm, cy_norm)
            if np.isfinite(d_depth) and d_depth > DEPTH_NEAR:
                dist = d_depth
                dist_src = 'depth'
                self._n_dist_depth += 1
            elif bh > 5:
                dist = (self.target_height * FX) / bh
                self._n_dist_bbox += 1

            overlay = debug.copy()
            overlay[mask_np == 1] = (0, 200, 80)
            cv2.addWeighted(overlay, 0.4, debug, 0.6, 0, debug)
            cv2.rectangle(debug, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.circle(debug, (int(cx_px), int(cy_px)), 7, (0, 255, 255), -1)
            label = f'[SAM3:{dist_src}] {self.target_prompt}  {dist:.1f}m'
            cv2.putText(debug, label, (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        return True, cx_norm, cy_norm, dist, debug, bbox

    def _track(self, frame):
        """
        Run one step of the CSRT tracker.
        Returns: (detected, cx_norm, cy_norm, distance_m, debug_frame)
        Updates self._tracker_failures on loss.
        """
        h, w = frame.shape[:2]
        debug = frame.copy()
        cx_norm = cy_norm = 0.5
        dist = 0.0

        success, (x, y, bw, bh) = self._tracker.update(frame)

        if not success or bw < 4 or bh < 4:
            self._tracker_failures += 1
            if self._tracker_failures >= TRACKER_FAIL_LIMIT:
                self.get_logger().warn(
                    f'Tracker lost target ({self._tracker_failures} failures) '
                    '— falling back to SAM3')
            return False, cx_norm, cy_norm, dist, debug

        self._tracker_failures = 0
        x, y, bw, bh = int(x), int(y), int(bw), int(bh)
        cx_px = x + bw / 2.0
        cy_px = y + bh / 2.0
        cx_norm = cx_px / w
        cy_norm = cy_px / h

        # Tracker runs every frame (no inference latency), so the latest
        # depth image already matches the RGB frame we're tracking on.
        dist_src = 'bbox'
        self._depth_for_sam3 = self._latest_depth   # alias for the helper
        d_depth = self._depth_distance(cx_norm, cy_norm)
        if np.isfinite(d_depth) and d_depth > DEPTH_NEAR:
            dist = d_depth
            dist_src = 'depth'
            self._n_dist_depth += 1
        elif bh > 5:
            dist = (self.target_height * FX) / bh
            self._n_dist_bbox += 1

        cv2.rectangle(debug, (x, y), (x + bw, y + bh), (255, 140, 0), 2)
        cv2.circle(debug, (int(cx_px), int(cy_px)), 7, (0, 255, 255), -1)
        label = f'[TRK:{dist_src}] {self.target_prompt}  {dist:.1f}m'
        cv2.putText(debug, label, (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 140, 0), 2)

        return True, cx_norm, cy_norm, dist, debug

    # ──────────────────────────────────────────────────────────────────────
    # Publishing
    # ──────────────────────────────────────────────────────────────────────

    def _publish(self, header, detected, debug, cx, cy, dist):
        det_msg      = Bool();    det_msg.data   = self._detected
        cx_msg       = Float32(); cx_msg.data    = float(cx)
        cy_msg       = Float32(); cy_msg.data    = float(cy)
        dist_msg     = Float32(); dist_msg.data  = float(dist)

        self.pub_detected.publish(det_msg)
        self.pub_centroid_x.publish(cx_msg)
        self.pub_centroid_y.publish(cy_msg)
        self.pub_distance.publish(dist_msg)

        # Encode debug image manually (same reason — avoid cv_bridge)
        debug_ros          = Image()
        debug_ros.header   = header
        debug_ros.height   = debug.shape[0]
        debug_ros.width    = debug.shape[1]
        debug_ros.encoding = 'bgr8'
        debug_ros.step     = debug.shape[1] * 3
        debug_ros.data     = debug.tobytes()
        self.pub_debug.publish(debug_ros)


# ──────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = SAM3DetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
