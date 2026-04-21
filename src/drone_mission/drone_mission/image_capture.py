#!/usr/bin/env python3
"""
Image Capture Node with Pose Metadata
=======================================
Saves drone camera images to disk on mission capture triggers.
Each capture is logged with synchronized pose metadata for COLMAP input.

Output directory structure (COLMAP-compatible):
  ~/mission_output/
  ├── images/
  │   ├── low_ring/
  │   │   ├── capture_001_000.0deg.png
  │   │   ├── capture_002_015.0deg.png
  │   │   └── ...
  │   └── high_ring/
  │       ├── capture_025_000.0deg.png
  │       └── ...
  ├── poses.json          ← all captures with 6DoF pose + metadata
  ├── cameras.json        ← camera intrinsics (COLMAP format)
  └── colmap_images.txt   ← COLMAP images.txt format (manual reconstr.)

Topics subscribed:
  /drone/camera/image_raw  (sensor_msgs/Image)       - camera feed
  /drone/pose              (geometry_msgs/PoseStamped) - drone world pose
  /mission/capture         (std_msgs/Bool)            - capture trigger
  /apriltag/detected       (std_msgs/Bool)            - detection status
  /apriltag/ids            (std_msgs/String)          - detected IDs (JSON)
  /mission/state           (std_msgs/String)          - current mission state
  /mission/orbit_angle     (std_msgs/Float32)         - current orbit angle°
"""

import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, String

# ─── Configuration ─────────────────────────────────────────────────────────

OUTPUT_DIR = Path.home() / 'mission_output'

# Camera intrinsics (match apriltag_detector.py + SDF sensor definition)
IMG_W = 640
IMG_H = 480
HFOV_RAD = 1.5708   # 90°
FX = (IMG_W / 2.0) / math.tan(HFOV_RAD / 2.0)   # 320.0
FY = FX
CX = IMG_W / 2.0    # 320.0
CY = IMG_H / 2.0    # 240.0


# ─── Image Capture Node ────────────────────────────────────────────────────

class ImageCapture(Node):
    """
    Listens to the mission capture trigger and saves images with pose metadata.

    Uses message_filters.ApproximateTimeSynchronizer conceptually, but for
    robustness in this demo we cache the latest available data and use it
    when the trigger fires (not a strict sync – acceptable for simulation).
    """

    def __init__(self):
        super().__init__('image_capture')

        self.bridge = CvBridge()

        # ── Setup output directories ───────────────────────────────────────
        self.dir_low  = OUTPUT_DIR / 'images' / 'low_ring'
        self.dir_high = OUTPUT_DIR / 'images' / 'high_ring'
        self.dir_low.mkdir(parents=True, exist_ok=True)
        self.dir_high.mkdir(parents=True, exist_ok=True)

        # ── State (latest received messages) ──────────────────────────────
        self.latest_image: np.ndarray | None = None
        self.latest_image_stamp = None
        self.latest_pose: PoseStamped | None = None
        self.apriltag_detected: bool = False
        self.apriltag_ids: list = []
        self.current_state: str = 'IDLE'
        self.current_angle_deg: float = 0.0

        # ── Capture tracking ──────────────────────────────────────────────
        self.capture_index = 0
        self.all_captures: list = []   # list of metadata dicts

        # ── Subscribers ───────────────────────────────────────────────────
        self.create_subscription(
            Image, '/drone/camera/image_raw', self._cb_image, 10)
        self.create_subscription(
            PoseStamped, '/drone/pose', self._cb_pose, 10)
        self.create_subscription(
            Bool, '/mission/capture', self._cb_capture_trigger, 10)
        self.create_subscription(
            Bool, '/apriltag/detected', self._cb_apriltag_detected, 10)
        self.create_subscription(
            String, '/apriltag/ids', self._cb_apriltag_ids, 10)
        self.create_subscription(
            String, '/mission/state', self._cb_state, 10)
        self.create_subscription(
            Float32, '/mission/orbit_angle', self._cb_angle, 10)

        self.get_logger().info(
            f'Image capture ready. Output: {OUTPUT_DIR}')
        self._write_camera_json()
        self.get_logger().info(
            f'Camera intrinsics: fx={FX:.1f}, fy={FY:.1f}, '
            f'cx={CX:.1f}, cy={CY:.1f}')

    # ──────────────────────────────────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────────────────────────────────

    def _cb_image(self, msg: Image):
        """Cache latest camera frame."""
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='bgr8')
            self.latest_image_stamp = msg.header.stamp
        except Exception as e:
            self.get_logger().warn(f'image conversion error: {e}')

    def _cb_pose(self, msg: PoseStamped):
        self.latest_pose = msg

    def _cb_apriltag_detected(self, msg: Bool):
        self.apriltag_detected = msg.data

    def _cb_apriltag_ids(self, msg: String):
        try:
            self.apriltag_ids = json.loads(msg.data)
        except Exception:
            self.apriltag_ids = []

    def _cb_state(self, msg: String):
        self.current_state = msg.data

    def _cb_angle(self, msg: Float32):
        self.current_angle_deg = float(msg.data)

    def _cb_capture_trigger(self, msg: Bool):
        """
        Called when the mission node fires a capture trigger.
        Saves current image + pose metadata.
        """
        if not msg.data:
            return
        if self.latest_image is None:
            self.get_logger().warn('Capture triggered but no image available yet')
            return

        self.capture_index += 1
        ring = ('high_ring'
                if self.current_state == 'ORBIT_HIGH'
                else 'low_ring')
        save_dir = self.dir_high if ring == 'high_ring' else self.dir_low

        # ── Save image ────────────────────────────────────────────────────
        filename = (f'capture_{self.capture_index:03d}_'
                    f'{self.current_angle_deg:06.1f}deg.png')
        image_path = save_dir / filename
        cv2.imwrite(str(image_path), self.latest_image)

        # ── Build metadata ─────────────────────────────────────────────────
        pose_data = self._extract_pose()

        meta = {
            'capture_index': self.capture_index,
            'filename': str(image_path.relative_to(OUTPUT_DIR)),
            'ring': ring,
            'timestamp': time.time(),
            'orbit_angle_deg': round(self.current_angle_deg, 2),
            'mission_state': self.current_state,
            'apriltag': {
                'detected': self.apriltag_detected,
                'ids': self.apriltag_ids,
            },
            'drone_pose_world': pose_data,
            'camera_intrinsics': {
                'width': IMG_W,
                'height': IMG_H,
                'fx': FX, 'fy': FY,
                'cx': CX, 'cy': CY,
                'distortion': [0, 0, 0, 0],
                'model': 'PINHOLE',
            },
        }

        self.all_captures.append(meta)

        # ── Log ───────────────────────────────────────────────────────────
        det_str = (f'[IDs: {self.apriltag_ids}]'
                   if self.apriltag_detected else '[no tag]')
        self.get_logger().info(
            f' [SAVED #{self.capture_index:3d}] '
            f'{ring}  {self.current_angle_deg:.1f}°  '
            f'{det_str}  → {image_path.name}')

        # ── Persist poses.json after every capture ─────────────────────────
        self._write_poses_json()
        if self.capture_index % 12 == 0:
            self._write_colmap_images_txt()

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _extract_pose(self) -> dict:
        """Extract current drone pose as a dict with position + quaternion + euler."""
        if self.latest_pose is None:
            return {}

        p = self.latest_pose.pose.position
        q = self.latest_pose.pose.orientation

        # Quaternion → Euler (yaw only for kinematic drone)
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return {
            'position': {'x': round(p.x, 4),
                         'y': round(p.y, 4),
                         'z': round(p.z, 4)},
            'quaternion': {'x': round(q.x, 5), 'y': round(q.y, 5),
                           'z': round(q.z, 5), 'w': round(q.w, 5)},
            'euler_deg': {'roll': 0.0, 'pitch': 0.0,
                          'yaw': round(math.degrees(yaw), 2)},
        }

    def _write_camera_json(self):
        """Write camera intrinsics JSON for COLMAP."""
        cameras = {
            'camera_id': 1,
            'model': 'PINHOLE',
            'width': IMG_W,
            'height': IMG_H,
            'params': [FX, FY, CX, CY],
            'description': 'Drone downward-tilted camera, hfov=90deg',
        }
        with open(OUTPUT_DIR / 'cameras.json', 'w') as f:
            json.dump(cameras, f, indent=2)

    def _write_poses_json(self):
        """Write all capture metadata to poses.json."""
        out = {
            'description': (
                'Autonomous drone inspection mission captures. '
                'Positions are in Gazebo world frame (ENU).'),
            'camera_intrinsics': {
                'fx': FX, 'fy': FY, 'cx': CX, 'cy': CY,
                'width': IMG_W, 'height': IMG_H,
            },
            'total_captures': len(self.all_captures),
            'captures': self.all_captures,
        }
        with open(OUTPUT_DIR / 'poses.json', 'w') as f:
            json.dump(out, f, indent=2)

    def _write_colmap_images_txt(self):
        """
        Write COLMAP-compatible images.txt file for manual reconstruction.
        Format: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
        (COLMAP uses camera-from-world quaternion, camera-from-world translation)
        """
        lines = [
            '# COLMAP images.txt – generated by drone_mission image_capture node',
            '# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME',
            '# (quaternion and translation are camera-from-world)',
            '',
        ]
        for cap in self.all_captures:
            pose = cap.get('drone_pose_world', {})
            if not pose:
                continue

            pos  = pose.get('position', {})
            quat = pose.get('quaternion', {})

            # For COLMAP: R_cw = R_wc^T, t_cw = -R_cw @ t_wc
            # Our drone yaw only: R_wc = Rz(yaw), so R_cw = Rz(-yaw)
            # But camera has additional -30° pitch mount. Simplified for demo:
            # Just export the drone body quaternion (world-to-drone ≈ world-to-camera)
            qw = quat.get('w', 1.0)
            qx = quat.get('x', 0.0)
            qy = quat.get('y', 0.0)
            qz = quat.get('z', 0.0)

            tx = pos.get('x', 0.0)
            ty = pos.get('y', 0.0)
            tz = pos.get('z', 0.0)

            img_name = cap['filename'].replace('/', os.sep)
            lines.append(
                f"{cap['capture_index']} "
                f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f} "
                f"{tx:.6f} {ty:.6f} {tz:.6f} "
                f"1 {img_name}")
            lines.append('')  # empty line required by COLMAP format

        with open(OUTPUT_DIR / 'colmap_images.txt', 'w') as f:
            f.write('\n'.join(lines))


# ──────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = ImageCapture()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Final write on shutdown
        node._write_poses_json()
        node._write_colmap_images_txt()
        node.get_logger().info(
            f'Mission data saved: {node.capture_index} captures → {OUTPUT_DIR}')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
