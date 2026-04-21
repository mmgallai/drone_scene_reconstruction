#!/usr/bin/env python3
"""
Autonomous Drone Mission Node
==============================
Implements the full mission state machine for the autonomous drone inspection demo.

Architecture:
  - Kinematic drone control: poses are set directly via "gz service set_pose"
  - Two-height orbit: LOW (2m) and HIGH (4m) at radius 3m
  - Angle-based image capture: every 15° = 24 captures per orbit ring
  - Publishes drone pose, mission state, and capture triggers to ROS 2 topics

State Machine:
  IDLE → TAKEOFF → ORBIT_LOW → CLIMB → ORBIT_HIGH → RETURN_HOME → LAND → DONE

Topics published:
  /drone/pose          (geometry_msgs/PoseStamped) - current drone pose in world frame
  /mission/state       (std_msgs/String)           - current state machine state
  /mission/capture     (std_msgs/Bool)             - capture trigger (True = capture now)
  /mission/orbit_angle (std_msgs/Float32)          - current orbit angle in degrees

Topics subscribed:
  /apriltag/detected   (std_msgs/Bool)             - whether AprilTag is currently visible
"""

import math
import subprocess
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String, Bool, Float32


# ─── Mission Parameters ──────────────────────────────────────────────────────

# Target position (center of orbit = center of scene = AprilTag board base)
TARGET_X = 0.0
TARGET_Y = 0.0
TARGET_Z = 1.0   # AprilTag board center height

# Orbit geometry
ORBIT_RADIUS = 3.0       # meters
ORBIT_ALT_LOW = 2.0      # meters (low ring altitude)
ORBIT_ALT_HIGH = 4.0     # meters (high ring altitude)
ORBIT_SPEED = 0.18       # rad/s (~35s per orbit)

# Capture grid: one image every CAPTURE_STEP_DEG degrees
CAPTURE_STEP_DEG = 15.0
NUM_CAPTURES = int(360.0 / CAPTURE_STEP_DEG)   # = 24 per ring

# State machine timing
TAKEOFF_ALT = ORBIT_ALT_LOW      # target altitude for takeoff
POSITION_THRESHOLD = 0.15        # meters (close enough to start orb)
CONTROL_HZ = 20                  # Hz, main control loop frequency
POSE_UPDATE_DIVISOR = 5          # call set_pose every N control cycles (= 4 Hz)
# NOTE: 4 Hz is sufficient — drone moves ~0.14m/step at orbit speed.
# Higher rates create too many concurrent gz subprocesses.

# Sticky detection window: once the AprilTag is seen, keep the flag True for
# this many seconds even if subsequent frames miss it (intermittent detection
# at HIGH altitude is common due to worse viewing geometry at 4m).
DETECTION_STICKY_SECS = 2.0

# Home position (where drone starts in SDF)
HOME_X = 3.0
HOME_Y = 0.0
HOME_Z = 0.2   # ground level

# Gz world name (must match SDF <world name="...">)
WORLD_NAME = 'mission_world'
MODEL_NAME = 'x3'


# ─── State Enumeration ───────────────────────────────────────────────────────

class MissionState:
    IDLE         = 'IDLE'
    TAKEOFF      = 'TAKEOFF'
    ORBIT_LOW    = 'ORBIT_LOW'
    CLIMB        = 'CLIMB'
    ORBIT_HIGH   = 'ORBIT_HIGH'
    RETURN_HOME  = 'RETURN_HOME'
    LAND         = 'LAND'
    DONE         = 'DONE'
    ABORTED      = 'ABORTED'


# ─── Mission Node ─────────────────────────────────────────────────────────────

class MissionNode(Node):
    """
    Main autonomous mission controller.

    The drone is kinematically controlled by directly setting its world pose
    via the Gazebo UserCommands service (set_pose). The mission follows a
    two-ring orbit pattern around the AprilTag target.
    """

    def __init__(self):
        super().__init__('mission_node')

        # ── Publishers ──────────────────────────────────────────────────────
        self.pub_pose = self.create_publisher(
            PoseStamped, '/drone/pose', 10)
        self.pub_state = self.create_publisher(
            String, '/mission/state', 10)
        self.pub_capture = self.create_publisher(
            Bool, '/mission/capture', 10)
        self.pub_angle = self.create_publisher(
            Float32, '/mission/orbit_angle', 10)

        # ── Subscribers ─────────────────────────────────────────────────────
        self.sub_detected = self.create_subscription(
            Bool, '/apriltag/detected', self._cb_detected, 10)

        # ── State ───────────────────────────────────────────────────────────
        self.state = MissionState.IDLE
        self.apriltag_detected = False

        # Current drone pose (we track it ourselves since we set it directly)
        self.drone_x = HOME_X
        self.drone_y = HOME_Y
        self.drone_z = HOME_Z
        self.drone_yaw = math.pi  # facing -X toward target

        # Orbit progress
        self.orbit_angle = 0.0          # radians, current orbit angle
        self.orbit_start_angle = 0.0    # angle when this orbit ring started
        self.orbit_alt = ORBIT_ALT_LOW  # current orbit altitude
        self.orbit_laps_done = 0        # how many full rings completed

        # Capture tracking: which angle slots have been captured this ring
        # Slot i = angle i * CAPTURE_STEP_DEG degrees
        self.capture_slots_done: set = set()
        self.captures_low: list = []   # [(angle_deg, x, y, z, yaw, detected)]
        self.captures_high: list = []

        # Control timing
        self.control_cycle = 0
        self._pose_proc = None  # current gz subprocess (fire-and-forget)
        self._last_detected_time = 0.0  # monotonic time of last True detection

        # Mission statistics
        self.mission_start_time = None
        self.detection_count = 0
        self.total_capture_count = 0

        # ── Control Timer ───────────────────────────────────────────────────
        self.timer = self.create_timer(
            1.0 / CONTROL_HZ, self._control_loop)

        self.get_logger().info(
            '─────────────────────────────────────────────────────')
        self.get_logger().info(
            ' Autonomous Drone Mission Node started')
        self.get_logger().info(
            f' Target: ({TARGET_X}, {TARGET_Y}, {TARGET_Z})')
        self.get_logger().info(
            f' Orbit: R={ORBIT_RADIUS}m, LOW={ORBIT_ALT_LOW}m, '
            f'HIGH={ORBIT_ALT_HIGH}m')
        self.get_logger().info(
            f' Captures: {NUM_CAPTURES}/ring ({CAPTURE_STEP_DEG}° spacing)')
        self.get_logger().info(
            '─────────────────────────────────────────────────────')
        self.get_logger().info(' Waiting 3s for Gazebo to initialize...')

        # Delay start by 3 seconds to allow Gazebo + bridge to be ready
        self._start_timer = self.create_timer(3.0, self._delayed_start)

    # ──────────────────────────────────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────────────────────────────────

    def _delayed_start(self):
        """Called once after 3s startup delay to begin the mission."""
        self._start_timer.cancel()
        self.get_logger().info(' Starting mission: IDLE → TAKEOFF')
        self.mission_start_time = time.time()
        self._transition(MissionState.TAKEOFF)

    def _cb_detected(self, msg: Bool):
        """Receive AprilTag detection status from detector node.

        Sticky logic: once detected, keep apriltag_detected=True for
        DETECTION_STICKY_SECS even if subsequent frames miss the tag.
        At HIGH altitude detection is intermittent; without stickiness the
        flag flickers False at capture time despite the tag being visible.
        """
        now = time.monotonic()
        if msg.data:
            self._last_detected_time = now
            if not self.apriltag_detected:
                self.detection_count += 1
                self.get_logger().info(
                    f' [AprilTag] Detected! (total detections: {self.detection_count})')
            self.apriltag_detected = True
        else:
            # Only clear the flag after the sticky window has expired
            if now - self._last_detected_time > DETECTION_STICKY_SECS:
                self.apriltag_detected = False

    # ──────────────────────────────────────────────────────────────────────────
    # Main Control Loop
    # ──────────────────────────────────────────────────────────────────────────

    def _control_loop(self):
        """20 Hz control loop: update pose + advance state machine."""
        self.control_cycle += 1

        # ── State Machine ─────────────────────────────────────────────────
        if self.state == MissionState.IDLE:
            pass  # waiting for delayed start

        elif self.state == MissionState.TAKEOFF:
            self._run_takeoff()

        elif self.state == MissionState.ORBIT_LOW:
            self._run_orbit()

        elif self.state == MissionState.CLIMB:
            self._run_climb()

        elif self.state == MissionState.ORBIT_HIGH:
            self._run_orbit()

        elif self.state == MissionState.RETURN_HOME:
            self._run_return_home()

        elif self.state == MissionState.LAND:
            self._run_land()

        elif self.state in (MissionState.DONE, MissionState.ABORTED):
            pass  # terminal states

        # ── Pose Publishing ───────────────────────────────────────────────
        self._publish_pose()

        # ── Gz Pose Update ────────────────────────────────────────────────
        # Only call gz service every POSE_UPDATE_DIVISOR cycles to avoid overload
        if self.control_cycle % POSE_UPDATE_DIVISOR == 0:
            self._gz_set_pose(
                self.drone_x, self.drone_y, self.drone_z, self.drone_yaw)

    # ──────────────────────────────────────────────────────────────────────────
    # State Handlers
    # ──────────────────────────────────────────────────────────────────────────

    def _run_takeoff(self):
        """
        Ascend from HOME_Z to ORBIT_ALT_LOW directly above the start position.
        Then move horizontally to the orbit entry point.
        """
        target_z = ORBIT_ALT_LOW
        # Move up
        if self.drone_z < target_z - 0.05:
            self.drone_z += 0.04  # ~0.8 m/s climb at 20Hz
            self.drone_z = min(self.drone_z, target_z)
            return

        # At altitude: move to orbit start position (angle=0 → (R, 0, alt))
        orbit_entry_x = TARGET_X + ORBIT_RADIUS
        orbit_entry_y = TARGET_Y
        dx = orbit_entry_x - self.drone_x
        dy = orbit_entry_y - self.drone_y
        dist = math.hypot(dx, dy)

        if dist > POSITION_THRESHOLD:
            speed = 1.5  # m/s approach speed
            step = speed / CONTROL_HZ
            self.drone_x += (dx / dist) * min(step, dist)
            self.drone_y += (dy / dist) * min(step, dist)
            # Always face target
            self.drone_yaw = math.atan2(
                TARGET_Y - self.drone_y, TARGET_X - self.drone_x)
        else:
            # Arrived at orbit entry
            self.drone_x = orbit_entry_x
            self.drone_y = orbit_entry_y
            self.drone_z = target_z
            self.orbit_angle = 0.0
            self.orbit_start_angle = 0.0
            self.orbit_alt = ORBIT_ALT_LOW
            self.capture_slots_done = set()
            self.get_logger().info(
                f' Takeoff complete. Altitude: {self.drone_z:.1f}m')
            self._transition(MissionState.ORBIT_LOW)

    def _run_orbit(self):
        """
        Orbit around the target at current altitude.
        Advance angle at ORBIT_SPEED rad/s.
        Trigger image capture every CAPTURE_STEP_DEG degrees.
        Transition when one full revolution is complete.
        """
        dt = 1.0 / CONTROL_HZ
        self.orbit_angle += ORBIT_SPEED * dt

        # Compute new drone position on orbit circle
        self.drone_x = TARGET_X + ORBIT_RADIUS * math.cos(self.orbit_angle)
        self.drone_y = TARGET_Y + ORBIT_RADIUS * math.sin(self.orbit_angle)
        self.drone_z = self.orbit_alt

        # Yaw: always face the target center
        self.drone_yaw = math.atan2(
            TARGET_Y - self.drone_y,
            TARGET_X - self.drone_x)

        # ── Capture Trigger ──────────────────────────────────────────────
        angle_deg = math.degrees(self.orbit_angle) % 360.0
        # Find which slot we're in
        slot = int(angle_deg / CAPTURE_STEP_DEG)
        slot_center = (slot + 0.5) * CAPTURE_STEP_DEG

        if slot not in self.capture_slots_done:
            # We just entered a new capture zone
            self.capture_slots_done.add(slot)
            self._trigger_capture(angle_deg)

        # Publish current orbit angle
        angle_msg = Float32()
        angle_msg.data = float(angle_deg)
        self.pub_angle.publish(angle_msg)

        # ── Check Orbit Completion ────────────────────────────────────────
        laps = (self.orbit_angle - self.orbit_start_angle) / (2.0 * math.pi)
        if laps >= 1.0:
            ring_name = 'LOW' if self.state == MissionState.ORBIT_LOW else 'HIGH'
            n_caps = len(self.captures_low if self.state == MissionState.ORBIT_LOW
                         else self.captures_high)
            self.get_logger().info(
                f' {ring_name} orbit complete. '
                f'Captures: {n_caps}/{NUM_CAPTURES}')

            if self.state == MissionState.ORBIT_LOW:
                self._transition(MissionState.CLIMB)
            else:
                self._transition(MissionState.RETURN_HOME)

    def _run_climb(self):
        """Ascend from ORBIT_ALT_LOW to ORBIT_ALT_HIGH."""
        if self.drone_z < ORBIT_ALT_HIGH - 0.05:
            self.drone_z += 0.03  # ~0.6 m/s climb
            self.drone_z = min(self.drone_z, ORBIT_ALT_HIGH)
        else:
            self.drone_z = ORBIT_ALT_HIGH
            self.orbit_alt = ORBIT_ALT_HIGH
            self.orbit_start_angle = self.orbit_angle
            self.capture_slots_done = set()
            self.get_logger().info(
                f' Climb complete. New altitude: {self.drone_z:.1f}m')
            self._transition(MissionState.ORBIT_HIGH)

    def _run_return_home(self):
        """Return to home XY position before landing."""
        target_x = HOME_X
        target_y = HOME_Y
        dx = target_x - self.drone_x
        dy = target_y - self.drone_y
        dist = math.hypot(dx, dy)

        if dist > POSITION_THRESHOLD:
            speed = 2.0
            step = speed / CONTROL_HZ
            self.drone_x += (dx / dist) * min(step, dist)
            self.drone_y += (dy / dist) * min(step, dist)
            self.drone_yaw = math.atan2(dy, dx)
        else:
            self._transition(MissionState.LAND)

    def _run_land(self):
        """Descend to ground level."""
        if self.drone_z > 0.25:
            self.drone_z -= 0.025  # ~0.5 m/s descent
            self.drone_z = max(self.drone_z, 0.2)
        else:
            self.drone_z = 0.2
            self._mission_complete()

    # ──────────────────────────────────────────────────────────────────────────
    # Capture & State Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _trigger_capture(self, angle_deg: float):
        """Publish capture trigger and log capture metadata."""
        self.total_capture_count += 1

        meta = {
            'angle_deg': round(angle_deg, 2),
            'x': round(self.drone_x, 4),
            'y': round(self.drone_y, 4),
            'z': round(self.drone_z, 4),
            'yaw_rad': round(self.drone_yaw, 4),
            'apriltag_detected': self.apriltag_detected,
            'ring': 'LOW' if self.state == MissionState.ORBIT_LOW else 'HIGH',
        }

        if self.state == MissionState.ORBIT_LOW:
            self.captures_low.append(meta)
        else:
            self.captures_high.append(meta)

        detected_str = '✓ detected' if self.apriltag_detected else '✗ not detected'
        self.get_logger().info(
            f' [CAPTURE #{self.total_capture_count}] '
            f'{meta["ring"]} ring, {angle_deg:.1f}°  '
            f'pos=({self.drone_x:.2f},{self.drone_y:.2f},{self.drone_z:.2f})  '
            f'AprilTag: {detected_str}')

        # Publish capture trigger
        msg = Bool()
        msg.data = True
        self.pub_capture.publish(msg)

    def _transition(self, new_state: str):
        """Transition the state machine to a new state."""
        old_state = self.state
        self.state = new_state
        self.get_logger().info(
            f' ── State: {old_state} → {new_state} ──')

        # Publish state update
        msg = String()
        msg.data = new_state
        self.pub_state.publish(msg)

    def _mission_complete(self):
        """Called when the full mission is done."""
        elapsed = time.time() - self.mission_start_time
        total_caps = len(self.captures_low) + len(self.captures_high)

        self.get_logger().info('')
        self.get_logger().info(
            '═══════════════════ MISSION COMPLETE ═══════════════════')
        self.get_logger().info(
            f'  Duration:         {elapsed:.1f}s')
        self.get_logger().info(
            f'  Total captures:   {total_caps} '
            f'({len(self.captures_low)} LOW + {len(self.captures_high)} HIGH)')
        self.get_logger().info(
            f'  AprilTag detections: {self.detection_count}')
        self.get_logger().info(
            f'  Coverage LOW:  {len(self.captures_low)}/{NUM_CAPTURES} '
            f'({100*len(self.captures_low)//NUM_CAPTURES}%)')
        self.get_logger().info(
            f'  Coverage HIGH: {len(self.captures_high)}/{NUM_CAPTURES} '
            f'({100*len(self.captures_high)//NUM_CAPTURES}%)')
        self.get_logger().info(
            '  Output saved to: ~/mission_output/')
        self.get_logger().info(
            '═════════════════════════════════════════════════════════')

        self._transition(MissionState.DONE)

    # ──────────────────────────────────────────────────────────────────────────
    # Pose Publishing & Gz Service
    # ──────────────────────────────────────────────────────────────────────────

    def _publish_pose(self):
        """Publish current drone pose for downstream nodes (detector, capture)."""
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'

        msg.pose.position.x = self.drone_x
        msg.pose.position.y = self.drone_y
        msg.pose.position.z = self.drone_z

        # Yaw-only quaternion (pure rotation about Z)
        half_yaw = self.drone_yaw / 2.0
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = math.sin(half_yaw)
        msg.pose.orientation.w = math.cos(half_yaw)

        self.pub_pose.publish(msg)

    def _gz_set_pose(self, x: float, y: float, z: float, yaw: float):
        """
        Set the Gazebo drone model pose via the UserCommands service.
        Fire-and-forget (non-blocking subprocess) at ~4 Hz.

        The "Host unreachable" errors in Gazebo's output are EXPECTED and BENIGN:
        Gazebo executes the set_pose handler successfully but cannot send the
        response back because the subprocess already exited. The pose IS set.
        """
        # Reap any completed previous subprocess to avoid zombie accumulation
        if self._pose_proc is not None:
            self._pose_proc.poll()  # non-blocking check

        half_yaw = yaw / 2.0
        qz = math.sin(half_yaw)
        qw = math.cos(half_yaw)

        req = (
            f'name: "{MODEL_NAME}" '
            f'position: {{x: {x:.4f} y: {y:.4f} z: {z:.4f}}} '
            f'orientation: {{x: 0.0 y: 0.0 z: {qz:.5f} w: {qw:.5f}}}'
        )

        try:
            self._pose_proc = subprocess.Popen(
                ['gz', 'service',
                 '-s', f'/world/{WORLD_NAME}/set_pose',
                 '--reqtype', 'gz.msgs.Pose',
                 '--reptype', 'gz.msgs.Boolean',
                 '--timeout', '150',
                 '--req', req],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            self.get_logger().warn(
                'gz binary not found – pose not updated in Gazebo', once=True)


# ──────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
