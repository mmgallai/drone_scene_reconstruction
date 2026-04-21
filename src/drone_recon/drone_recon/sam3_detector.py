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
# cv_bridge is NOT used here — its C extension is compiled against numpy 1.x
# and fails with our numpy 2.x PYTHONPATH injection. Images are decoded manually.

from ultralytics.models.sam import SAM, SAM3SemanticPredictor
from ultralytics.engine.model import Model as _UltralyticsModel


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

# Camera: must match SDF (1280×720, hfov=90°)
IMG_W, IMG_H = 1280, 720
FX = IMG_W / (2.0 * np.tan(np.radians(45.0)))  # = 640.0 px

# Approximate real-world height of each target for distance estimation
TARGET_HEIGHTS_M = {
    'fire hydrant': 0.60,
    'car':          1.50,
}
DEFAULT_TARGET_HEIGHT_M = 0.80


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

        # Normalize prompt: strip whitespace, lowercase for dict lookup
        self.target_prompt = prompt.strip()
        self.target_height = TARGET_HEIGHTS_M.get(
            self.target_prompt.lower(), DEFAULT_TARGET_HEIGHT_M)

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
        self.sub_image = self.create_subscription(
            Image, '/drone/camera/image_raw', self._cb_image, 10)
        self.sub_pose = self.create_subscription(
            PoseStamped, '/drone/pose', self._cb_pose, 10)
        self.sub_state = self.create_subscription(
            String, '/mission/state', self._cb_mission_state, 10)

        # ── Internal state ──────────────────────────────────────────────
        self.frame_count       = 0
        self.drone_z           = 0.0
        self._detected         = False
        self._last_detect_time = 0.0
        self._total_detections = 0

        # ── Tracker state ────────────────────────────────────────────────
        self._mission_state    = 'SEARCH'
        self._tracker          = None   # OpenCV CSRT tracker instance
        self._tracker_failures = 0      # consecutive frames tracker lost target

    # ──────────────────────────────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────────────────────────────

    def _cb_pose(self, msg: PoseStamped):
        self.drone_z = msg.pose.position.z

    def _cb_mission_state(self, msg: String):
        prev = self._mission_state
        self._mission_state = msg.data
        # Reset tracker when leaving orbit (e.g. re-running the mission)
        if prev in TRACKER_STATES and msg.data not in TRACKER_STATES:
            self._tracker = None
            self._tracker_failures = 0

    def _cb_image(self, msg: Image):
        self.frame_count += 1

        # Guard: skip empty/zero-dimension frames
        if len(msg.data) == 0 or msg.width == 0 or msg.height == 0:
            return

        # Decode image manually (avoids cv_bridge numpy 1.x/2.x ABI conflict).
        # ros_gz_bridge publishes rgb8; we need BGR for OpenCV/SAM3.
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        frame = raw.reshape(msg.height, msg.width, 3)[:, :, ::-1].copy()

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
                self.get_logger().info(
                    f' [{mode}] #{self._total_detections} detected '
                    f'"{self.target_prompt}"  '
                    f'dist={dist:.2f}m  cx={cx:.2f}'
                    + (f'  inference={elapsed_ms:.0f}ms' if elapsed_ms else ''))
            self._detected = True
        else:
            if now - self._last_detect_time > STICKY_SECS:
                self._detected = False

        self._publish(msg.header, detected, debug, cx, cy, dist)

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
            if bh > 5:
                dist = (self.target_height * FX) / bh

            overlay = debug.copy()
            overlay[mask_np == 1] = (0, 200, 80)
            cv2.addWeighted(overlay, 0.4, debug, 0.6, 0, debug)
            cv2.rectangle(debug, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.circle(debug, (int(cx_px), int(cy_px)), 7, (0, 255, 255), -1)
            label = f'[SAM3] {self.target_prompt}  {dist:.1f}m'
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
        if bh > 5:
            dist = (self.target_height * FX) / bh

        cv2.rectangle(debug, (x, y), (x + bw, y + bh), (255, 140, 0), 2)
        cv2.circle(debug, (int(cx_px), int(cy_px)), 7, (0, 255, 255), -1)
        label = f'[TRK] {self.target_prompt}  {dist:.1f}m'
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
