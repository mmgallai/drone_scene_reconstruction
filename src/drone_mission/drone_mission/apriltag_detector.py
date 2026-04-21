#!/usr/bin/env python3
"""
AprilTag Detector Node
=======================
Detects AprilTag 36h11 markers in the drone's camera feed using OpenCV ArUco.

For each frame:
  1. Convert ROS Image → OpenCV BGR
  2. Detect ArUco/AprilTag markers
  3. Estimate 6-DoF pose for each detected marker (PnP)
  4. Publish detection status + annotated debug image

Topics subscribed:
  /drone/camera/image_raw   (sensor_msgs/Image)    - raw camera feed from drone

Topics published:
  /apriltag/detected         (std_msgs/Bool)             - True if any tag visible
  /apriltag/ids              (std_msgs/String)            - JSON list of detected IDs
  /apriltag/debug_image      (sensor_msgs/Image)          - annotated image for rqt_image_view
  /apriltag/pose             (geometry_msgs/PoseStamped)  - pose of first detected tag

Camera intrinsics (from SDF camera: hfov=90°, 640×480):
  fx = fy = 320 px (= (width/2) / tan(hfov/2))
  cx = 320, cy = 240
"""

import json
import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String


# ─── Camera Intrinsics (from SDF sensor definition) ──────────────────────────

# Horizontal FOV = 90° → fx = (640/2) / tan(45°) = 320
IMG_W = 640
IMG_H = 480
HFOV_RAD = 1.5708  # 90°
FX = (IMG_W / 2.0) / math.tan(HFOV_RAD / 2.0)  # ≈ 320
FY = FX                                            # square pixels
CX = IMG_W / 2.0   # 320
CY = IMG_H / 2.0   # 240

CAMERA_MATRIX = np.array([
    [FX,   0, CX],
    [ 0,  FY, CY],
    [ 0,   0,  1],
], dtype=np.float64)

DIST_COEFFS = np.zeros((4, 1), dtype=np.float64)

# Physical marker size in meters (each marker is ~0.3m × 0.3m on the 0.8m board)
# Board is 0.8m, 2 markers per row with small gap → each marker ≈ 0.3m
MARKER_SIZE_M = 0.30


# ─── AprilTag Detector Node ───────────────────────────────────────────────────

class AprilTagDetector(Node):
    """
    Detects AprilTag 36h11 markers in the drone camera stream.
    Uses the OpenCV ArUco module (cv2.aruco.DICT_APRILTAG_36h11).
    """

    def __init__(self):
        super().__init__('apriltag_detector')

        self.bridge = CvBridge()

        # ArUco dictionary + detector parameters (OpenCV 4.6 API)
        self.aruco_dict = cv2.aruco.Dictionary_get(
            cv2.aruco.DICT_APRILTAG_36h11)
        self.aruco_params = cv2.aruco.DetectorParameters_create()

        # Tune parameters for robustness at distance
        self.aruco_params.adaptiveThreshWinSizeMin = 3
        self.aruco_params.adaptiveThreshWinSizeMax = 23
        self.aruco_params.adaptiveThreshWinSizeStep = 4
        self.aruco_params.minMarkerPerimeterRate = 0.02  # allow small markers
        self.aruco_params.maxMarkerPerimeterRate = 4.0
        self.aruco_params.cornerRefinementMethod = \
            cv2.aruco.CORNER_REFINE_SUBPIX

        # ── Subscribers ──────────────────────────────────────────────────────
        self.sub_image = self.create_subscription(
            Image, '/drone/camera/image_raw',
            self._cb_image, 10)

        # ── Publishers ───────────────────────────────────────────────────────
        self.pub_detected = self.create_publisher(Bool, '/apriltag/detected', 10)
        self.pub_ids      = self.create_publisher(String, '/apriltag/ids', 10)
        self.pub_debug    = self.create_publisher(Image, '/apriltag/debug_image', 10)
        self.pub_pose     = self.create_publisher(
            PoseStamped, '/apriltag/pose', 10)

        # ── Statistics ───────────────────────────────────────────────────────
        self.frame_count = 0
        self.detection_count = 0

        self.get_logger().info(
            'AprilTag detector ready  '
            f'(DICT_APRILTAG_36h11, marker_size={MARKER_SIZE_M}m)')
        self.get_logger().info(
            f'Camera: {IMG_W}×{IMG_H}, '
            f'fx={FX:.1f}, fy={FY:.1f}, cx={CX}, cy={CY}')

    # ──────────────────────────────────────────────────────────────────────────

    def _cb_image(self, msg: Image):
        """Process incoming camera frame: detect AprilTags and publish results."""
        self.frame_count += 1

        # ── Convert ROS Image → OpenCV ────────────────────────────────────
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge error: {e}')
            return

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # ── Detect markers ────────────────────────────────────────────────
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray, self.aruco_dict, parameters=self.aruco_params)

        detected = ids is not None and len(ids) > 0

        # ── Publish detection flag ────────────────────────────────────────
        det_msg = Bool()
        det_msg.data = detected
        self.pub_detected.publish(det_msg)

        # ── Publish detected IDs (JSON list) ─────────────────────────────
        ids_msg = String()
        if detected:
            ids_msg.data = json.dumps(ids.flatten().tolist())
        else:
            ids_msg.data = '[]'
        self.pub_ids.publish(ids_msg)

        # ── Draw detections on debug image ────────────────────────────────
        debug = bgr.copy()

        if detected:
            self.detection_count += 1

            # Draw marker outlines
            cv2.aruco.drawDetectedMarkers(debug, corners, ids)

            # ── Pose estimation per marker ────────────────────────────────
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, MARKER_SIZE_M, CAMERA_MATRIX, DIST_COEFFS)

            for i, (rvec, tvec) in enumerate(zip(rvecs, tvecs)):
                marker_id = int(ids[i][0])

                # Draw 3D axis on marker (length = 0.1 of marker size)
                axis_len = MARKER_SIZE_M * 0.5
                try:
                    cv2.drawFrameAxes(
                        debug, CAMERA_MATRIX, DIST_COEFFS,
                        rvec, tvec, axis_len)
                except AttributeError:
                    # Older OpenCV fallback
                    pass

                # Label with ID and distance
                dist_m = float(np.linalg.norm(tvec))
                corner_pt = tuple(corners[i][0][0].astype(int))
                cv2.putText(
                    debug,
                    f'ID:{marker_id} d={dist_m:.2f}m',
                    (corner_pt[0], corner_pt[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Publish pose of FIRST detected marker
            self._publish_marker_pose(rvecs[0], tvecs[0], msg.header.stamp)

            # Log periodically
            if self.detection_count % 10 == 1:
                n_ids = ids.flatten().tolist()
                self.get_logger().info(
                    f' [Detector] Frame {self.frame_count}: '
                    f'detected IDs={n_ids}  '
                    f'dist={np.linalg.norm(tvecs[0]):.2f}m')

        # ── Draw HUD on debug image ───────────────────────────────────────
        state_color = (0, 200, 0) if detected else (100, 100, 100)
        state_text  = 'DETECTED' if detected else 'searching...'
        cv2.putText(debug, f'AprilTag: {state_text}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color, 2)
        cv2.putText(debug,
                    f'Frame: {self.frame_count}  '
                    f'Detections: {self.detection_count}',
                    (10, IMG_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        # Crosshair at image center
        cx_int, cy_int = int(CX), int(CY)
        cv2.line(debug, (cx_int - 15, cy_int), (cx_int + 15, cy_int),
                 (128, 128, 128), 1)
        cv2.line(debug, (cx_int, cy_int - 15), (cx_int, cy_int + 15),
                 (128, 128, 128), 1)

        # ── Publish debug image ───────────────────────────────────────────
        try:
            debug_msg = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
            debug_msg.header = msg.header
            self.pub_debug.publish(debug_msg)
        except Exception as e:
            self.get_logger().warn(f'debug image publish error: {e}')

    # ──────────────────────────────────────────────────────────────────────────

    def _publish_marker_pose(self, rvec, tvec, stamp):
        """
        Convert OpenCV pose (rvec, tvec) to ROS PoseStamped in camera frame.
        The pose represents the marker's position/orientation in camera frame.
        """
        # tvec is the marker position in camera frame (x right, y down, z forward)
        tx, ty, tz = float(tvec[0][0]), float(tvec[0][1]), float(tvec[0][2])

        # Convert rotation vector to quaternion via rotation matrix
        R, _ = cv2.Rodrigues(rvec)

        # Quaternion from rotation matrix
        trace = R[0, 0] + R[1, 1] + R[2, 2]
        if trace > 0:
            s = 0.5 / math.sqrt(trace + 1.0)
            qw = 0.25 / s
            qx = (R[2, 1] - R[1, 2]) * s
            qy = (R[0, 2] - R[2, 0]) * s
            qz = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s

        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp
        pose_msg.header.frame_id = 'drone_camera'
        pose_msg.pose.position.x = tx
        pose_msg.pose.position.y = ty
        pose_msg.pose.position.z = tz
        pose_msg.pose.orientation.x = qx
        pose_msg.pose.orientation.y = qy
        pose_msg.pose.orientation.z = qz
        pose_msg.pose.orientation.w = qw

        self.pub_pose.publish(pose_msg)


# ──────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = AprilTagDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
