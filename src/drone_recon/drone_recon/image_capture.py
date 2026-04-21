#!/usr/bin/env python3
"""
Image Capture Node — drone_recon
==================================
Saves images and pose metadata when triggered by the mission node.
Output is formatted for 3D Gaussian Splatting (nerfstudio / gsplat).

Output structure:
  ~/recon_output/
    images/
      low_ring/   capture_001_000.0deg.png ...
      high_ring/  capture_025_000.0deg.png ...
    poses.json          — per-image position + orientation + SAM3 metadata
    cameras.json        — camera intrinsics
    transforms.json     — NeRF/3DGS standard camera transform format

Topics subscribed:
  /drone/camera/image_raw  (sensor_msgs/Image)        - live camera feed
  /drone/pose              (geometry_msgs/PoseStamped) - drone world pose
  /mission/capture         (std_msgs/Bool)             - save trigger
  /mission/state           (std_msgs/String)           - current ring (LOW/HIGH)
  /sam3/detected           (std_msgs/Bool)             - SAM3 detection flag
  /sam3/distance           (std_msgs/Float32)          - estimated distance
"""

import os
import json
import math
from pathlib import Path

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String, Float32
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge


# ── Camera intrinsics (must match SDF: 1280×720, hfov=90°) ───────────────────
IMG_W, IMG_H = 1280, 720
HFOV_DEG     = 90.0
FX = FY      = IMG_W / (2.0 * math.tan(math.radians(HFOV_DEG / 2.0)))  # = 640.0
CX, CY       = IMG_W / 2.0, IMG_H / 2.0   # principal point

# Output root (default — overridable via ROS param 'output_dir')
DEFAULT_OUTPUT_DIR = str(Path.home() / 'recon_output')


class ImageCaptureNode(Node):

    def __init__(self):
        super().__init__('image_capture')

        self.declare_parameter('output_dir', DEFAULT_OUTPUT_DIR)
        OUTPUT_DIR = Path(self.get_parameter('output_dir').value)
        self.output_dir = OUTPUT_DIR

        # ── Output directories ──────────────────────────────────────────
        (OUTPUT_DIR / 'images' / 'low_ring').mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / 'images' / 'high_ring').mkdir(parents=True, exist_ok=True)

        # ── Subscribers ─────────────────────────────────────────────────
        self.create_subscription(Image,       '/drone/camera/image_raw', self._cb_image,    10)
        self.create_subscription(PoseStamped, '/drone/pose',             self._cb_pose,     10)
        self.create_subscription(Bool,        '/mission/capture',        self._cb_capture,  10)
        self.create_subscription(String,      '/mission/state',          self._cb_state,    10)
        self.create_subscription(Bool,        '/sam3/detected',          self._cb_detected, 10)
        self.create_subscription(Float32,     '/sam3/distance',          self._cb_distance, 10)

        # ── State cache ─────────────────────────────────────────────────
        self.bridge       = CvBridge()
        self._latest_img  = None
        self._pose        = None
        self._ring        = 'low_ring'
        self._detected    = False
        self._distance    = 0.0
        self._count       = 0

        # Accumulated metadata for final JSON export
        self._poses_list  = []
        self._frames_list = []   # for transforms.json (3DGS format)

        self._write_cameras_json()
        self.get_logger().info(
            f' Image capture ready — output: {self.output_dir}')

    # ──────────────────────────────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────────────────────────────

    def _cb_image(self,   msg): self._latest_img = msg
    def _cb_pose(self,    msg): self._pose       = msg
    def _cb_detected(self,msg): self._detected   = msg.data
    def _cb_distance(self,msg): self._distance   = msg.data

    def _cb_state(self, msg: String):
        s = msg.data
        if 'LOW'  in s: self._ring = 'low_ring'
        if 'HIGH' in s: self._ring = 'high_ring'

    def _cb_capture(self, msg: Bool):
        if not msg.data:
            return
        if self._latest_img is None or self._pose is None:
            self.get_logger().warn('Capture triggered but no image/pose cached yet')
            return

        self._count += 1
        self._save()

    # ──────────────────────────────────────────────────────────────────────
    # Save
    # ──────────────────────────────────────────────────────────────────────

    def _save(self):
        # ── Decode image ────────────────────────────────────────────────
        frame = self.bridge.imgmsg_to_cv2(self._latest_img, desired_encoding='bgr8')

        # ── Extract pose ────────────────────────────────────────────────
        p   = self._pose.pose.position
        q   = self._pose.pose.orientation
        yaw = 2.0 * math.atan2(q.z, q.w)

        # ── Filename ─────────────────────────────────────────────────────
        # Encode orbit angle from yaw relative to target (approx)
        angle_deg = math.degrees(math.atan2(p.y, p.x)) % 360.0
        fname = f'capture_{self._count:03d}_{angle_deg:06.1f}deg.png'
        fpath = self.output_dir / 'images' / self._ring / fname
        cv2.imwrite(str(fpath), frame)

        # ── Metadata ─────────────────────────────────────────────────────
        meta = {
            'n':            self._count,
            'file':         str(fpath.relative_to(self.output_dir)),
            'ring':         self._ring,
            'angle_deg':    round(angle_deg, 2),
            'position':     {'x': round(p.x, 4),
                             'y': round(p.y, 4),
                             'z': round(p.z, 4)},
            'yaw_rad':      round(yaw, 5),
            'sam3_detected':self._detected,
            'sam3_dist_m':  round(self._distance, 2),
        }
        self._poses_list.append(meta)

        # ── transforms.json frame (3DGS / NeRF standard) ─────────────────
        # Camera-to-world 4×4 matrix (c2w)
        c2w = self._pose_to_c2w(p.x, p.y, p.z, yaw)
        self._frames_list.append({
            'file_path':        str(fpath.relative_to(self.output_dir)),
            'transform_matrix': c2w.tolist(),
        })

        # ── Write JSONs after every capture ──────────────────────────────
        self._write_poses_json()
        self._write_transforms_json()

        self.get_logger().info(
            f' [SAVED #{self._count:3d}] {self._ring}  {angle_deg:.1f}°  '
            f'SAM3:{"✓" if self._detected else "✗"}  '
            f'→ {fname}')

    # ──────────────────────────────────────────────────────────────────────
    # Pose → camera-to-world matrix
    # ──────────────────────────────────────────────────────────────────────

    def _pose_to_c2w(self, tx, ty, tz, yaw) -> np.ndarray:
        """
        Build a 4×4 camera-to-world matrix from drone position and yaw.
        Camera is mounted at -30° pitch (facing slightly downward).
        This is the format expected by nerfstudio / gsplat transforms.json.
        """
        cam_pitch = -0.5236   # -30° (matches SDF camera mount)

        # Rotation matrices
        Rz = np.array([[ math.cos(yaw), -math.sin(yaw), 0],
                        [ math.sin(yaw),  math.cos(yaw), 0],
                        [0,              0,              1]])
        Ry = np.array([[ math.cos(cam_pitch), 0, math.sin(cam_pitch)],
                        [0,                   1, 0                  ],
                        [-math.sin(cam_pitch),0, math.cos(cam_pitch)]])

        R = Rz @ Ry

        c2w = np.eye(4)
        c2w[:3, :3] = R
        c2w[:3,  3] = [tx, ty, tz]
        return c2w

    # ──────────────────────────────────────────────────────────────────────
    # JSON writers
    # ──────────────────────────────────────────────────────────────────────

    def _write_cameras_json(self):
        data = {
            'camera_model': 'PINHOLE',
            'width':  IMG_W, 'height': IMG_H,
            'fx': FX, 'fy': FY,
            'cx': CX, 'cy': CY,
            'hfov_deg': HFOV_DEG,
        }
        with open(self.output_dir / 'cameras.json', 'w') as f:
            json.dump(data, f, indent=2)

    def _write_poses_json(self):
        with open(self.output_dir / 'poses.json', 'w') as f:
            json.dump(self._poses_list, f, indent=2)

    def _write_transforms_json(self):
        """
        transforms.json — standard format for nerfstudio / gsplat.
        Can be used directly with: ns-train gaussian-splatting
        """
        data = {
            'camera_model': 'OPENCV',
            'fl_x': FX, 'fl_y': FY,
            'cx':   CX, 'cy':   CY,
            'w':    IMG_W, 'h': IMG_H,
            'k1': 0.0, 'k2': 0.0,
            'p1': 0.0, 'p2': 0.0,
            'frames': self._frames_list,
        }
        with open(self.output_dir / 'transforms.json', 'w') as f:
            json.dump(data, f, indent=2)


# ──────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = ImageCaptureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
