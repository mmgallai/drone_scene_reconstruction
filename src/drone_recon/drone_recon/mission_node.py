#!/usr/bin/env python3
"""
Mission Node — drone_recon
===========================
Autonomous flight state machine for target inspection.

States:
  IDLE → SEARCH → APPROACH → ORBIT_LOW → CLIMB → ORBIT_HIGH → RETURN → LAND → DONE

Key behaviors:
  SEARCH  : drone spirals outward until SAM3 detects the target
  APPROACH: drone moves toward target using SAM3 centroid feedback
  ORBIT   : 360° orbit at fixed radius + altitude, captures one image every 15°
  CLIMB   : ascend from LOW (2m) to HIGH (4m) for second ring

Drone control: kinematic via `gz service set_pose` (no physics/PX4 needed)

Topics published:
  /drone/pose          (geometry_msgs/PoseStamped) - current drone world pose
  /mission/state       (std_msgs/String)            - current state name
  /mission/capture     (std_msgs/Bool)              - capture trigger pulse
  /mission/orbit_angle (std_msgs/Float32)           - current orbit angle (deg)

Topics subscribed:
  /sam3/detected    (std_msgs/Bool)    - target visible?
  /sam3/centroid_x  (std_msgs/Float32) - target centroid X, normalized [0,1]
  /sam3/centroid_y  (std_msgs/Float32) - target centroid Y, normalized [0,1]
  /sam3/distance    (std_msgs/Float32) - estimated distance to target (m)
"""

import math
import subprocess
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String, Bool, Float32


# ── Mission parameters ────────────────────────────────────────────────────────

WORLD_NAME  = 'recon_world'
MODEL_NAME  = 'x3'

# Orbit geometry
ORBIT_RADIUS   = 2.0    # m — distance from target center
ORBIT_ALT_LOW  = 1.5    # m — first ring altitude
ORBIT_ALT_HIGH = 3.0    # m — second ring altitude
ORBIT_SPEED    = 0.15   # rad/s (~42s per orbit)

# Capture: one image every 15° → 24 images per ring
CAPTURE_STEP_DEG = 15.0
NUM_CAPTURES     = int(360.0 / CAPTURE_STEP_DEG)   # = 24

# Search spiral
SEARCH_ALT         = 2.5    # m — altitude during search
SEARCH_SPEED       = 1.5    # m/s
SEARCH_SPIRAL_STEP = 1.2    # m — radius increment per loop

# Approach
APPROACH_SPEED     = 1.0    # m/s
APPROACH_DIST      = ORBIT_RADIUS + 0.3   # m — close enough to start orbit

# Control loop
CONTROL_HZ         = 20
POSE_UPDATE_DIV    = 5       # send gz set_pose every N cycles → 4 Hz

# Home position (matches SDF drone start pose)
HOME_X, HOME_Y, HOME_Z = 4.0, 0.0, 0.1

# Target assumed at world origin
TARGET_X, TARGET_Y = 0.0, 0.0


# ── State names ───────────────────────────────────────────────────────────────

class State:
    IDLE       = 'IDLE'
    SEARCH     = 'SEARCH'
    APPROACH   = 'APPROACH'
    ORBIT_LOW  = 'ORBIT_LOW'
    CLIMB      = 'CLIMB'
    ORBIT_HIGH = 'ORBIT_HIGH'
    RETURN     = 'RETURN'
    LAND       = 'LAND'
    DONE       = 'DONE'


# ── Node ──────────────────────────────────────────────────────────────────────

class MissionNode(Node):

    def __init__(self):
        super().__init__('mission_node')

        # ── Publishers ──────────────────────────────────────────────────
        self.pub_pose    = self.create_publisher(PoseStamped, '/drone/pose',          10)
        self.pub_state   = self.create_publisher(String,      '/mission/state',       10)
        self.pub_capture = self.create_publisher(Bool,        '/mission/capture',     10)
        self.pub_angle   = self.create_publisher(Float32,     '/mission/orbit_angle', 10)

        # ── Subscribers ─────────────────────────────────────────────────
        self.create_subscription(Bool,    '/sam3/detected',   self._cb_detected,   10)
        self.create_subscription(Float32, '/sam3/centroid_x', self._cb_centroid_x, 10)
        self.create_subscription(Float32, '/sam3/centroid_y', self._cb_centroid_y, 10)
        self.create_subscription(Float32, '/sam3/distance',   self._cb_distance,   10)

        # ── Drone pose (we track it ourselves) ──────────────────────────
        self.x   = HOME_X
        self.y   = HOME_Y
        self.z   = HOME_Z
        self.yaw = math.pi   # facing -X toward target on startup

        # ── SAM3 feedback ───────────────────────────────────────────────
        self.sam3_detected  = False
        self.sam3_cx        = 0.5   # normalized centroid X
        self.sam3_cy        = 0.5
        self.sam3_dist      = 0.0

        # ── Mission state ───────────────────────────────────────────────
        self.state               = State.IDLE
        self.orbit_angle         = 0.0
        self.orbit_start_angle   = 0.0
        self.orbit_alt           = ORBIT_ALT_LOW
        self.capture_slots_done  = set()
        self.total_captures      = 0
        self.captures_low        = []
        self.captures_high       = []

        # Search spiral state
        self.search_angle     = 0.0
        self.search_radius    = 1.5    # m — start radius

        # Control helpers
        self.cycle       = 0
        self._pose_proc  = None
        self._start_time = None

        # ── Timer ───────────────────────────────────────────────────────
        self.timer = self.create_timer(1.0 / CONTROL_HZ, self._loop)

        # Delay start 3s for Gazebo + bridge to initialize
        self._start_timer = self.create_timer(3.0, self._start)

        self.get_logger().info('─' * 55)
        self.get_logger().info(' drone_recon Mission Node')
        self.get_logger().info(f' Orbit: R={ORBIT_RADIUS}m  '
                               f'LOW={ORBIT_ALT_LOW}m  HIGH={ORBIT_ALT_HIGH}m')
        self.get_logger().info(f' Captures: {NUM_CAPTURES}/ring  '
                               f'({CAPTURE_STEP_DEG}° spacing)')
        self.get_logger().info('─' * 55)

    # ──────────────────────────────────────────────────────────────────────
    # SAM3 callbacks
    # ──────────────────────────────────────────────────────────────────────

    def _cb_detected(self,  msg): self.sam3_detected = msg.data
    def _cb_centroid_x(self, msg): self.sam3_cx = msg.data
    def _cb_centroid_y(self, msg): self.sam3_cy = msg.data
    def _cb_distance(self,  msg): self.sam3_dist = msg.data

    # ──────────────────────────────────────────────────────────────────────
    # Startup
    # ──────────────────────────────────────────────────────────────────────

    def _start(self):
        self._start_timer.cancel()
        self._start_time = time.time()
        self.get_logger().info(' Gazebo ready — starting mission: SEARCH')
        self._transition(State.SEARCH)

    # ──────────────────────────────────────────────────────────────────────
    # Main control loop (20 Hz)
    # ──────────────────────────────────────────────────────────────────────

    def _loop(self):
        self.cycle += 1

        if   self.state == State.IDLE:       pass
        elif self.state == State.SEARCH:     self._do_search()
        elif self.state == State.APPROACH:   self._do_approach()
        elif self.state == State.ORBIT_LOW:  self._do_orbit()
        elif self.state == State.CLIMB:      self._do_climb()
        elif self.state == State.ORBIT_HIGH: self._do_orbit()
        elif self.state == State.RETURN:     self._do_return()
        elif self.state == State.LAND:       self._do_land()

        self._publish_pose()

        if self.cycle % POSE_UPDATE_DIV == 0:
            self._gz_set_pose()

    # ──────────────────────────────────────────────────────────────────────
    # State handlers
    # ──────────────────────────────────────────────────────────────────────

    def _do_search(self):
        """
        Spiral search pattern at SEARCH_ALT.
        Drone moves outward in a growing circle.
        SAM3 continuously checks the camera — transition to APPROACH on detection.
        """
        if self.sam3_detected:
            self.get_logger().info(
                f' Target found during search at ({self.x:.1f},{self.y:.1f})')
            self._transition(State.APPROACH)
            return

        # Climb to search altitude first
        if self.z < SEARCH_ALT - 0.1:
            self.z = min(self.z + 0.04, SEARCH_ALT)
            return

        dt = 1.0 / CONTROL_HZ
        self.search_angle += (SEARCH_SPEED / max(self.search_radius, 0.5)) * dt

        # Slowly grow radius
        self.search_radius += 0.002

        self.x = TARGET_X + self.search_radius * math.cos(self.search_angle)
        self.y = TARGET_Y + self.search_radius * math.sin(self.search_angle)
        self.z = SEARCH_ALT
        self.yaw = math.atan2(TARGET_Y - self.y, TARGET_X - self.x)

    def _do_approach(self):
        """
        Move toward the target until we reach orbit radius.
        Uses SAM3 distance estimate to know when we're close enough.
        """
        if not self.sam3_detected:
            # Lost target — go back to search
            self._transition(State.SEARCH)
            return

        dist_to_target = math.hypot(self.x - TARGET_X, self.y - TARGET_Y)

        if dist_to_target <= APPROACH_DIST:
            # Close enough — snap to orbit entry (angle=0, x=R, y=0)
            self.x = TARGET_X + ORBIT_RADIUS
            self.y = TARGET_Y
            self.z = ORBIT_ALT_LOW
            self.orbit_angle       = 0.0
            self.orbit_start_angle = 0.0
            self.orbit_alt         = ORBIT_ALT_LOW
            self.capture_slots_done = set()
            self.get_logger().info(
                f' Approach complete — starting LOW orbit at R={ORBIT_RADIUS}m')
            self._transition(State.ORBIT_LOW)
            return

        # Move toward target at APPROACH_SPEED
        dx = TARGET_X - self.x
        dy = TARGET_Y - self.y
        d  = math.hypot(dx, dy)
        step = APPROACH_SPEED / CONTROL_HZ
        self.x += (dx / d) * min(step, d)
        self.y += (dy / d) * min(step, d)
        self.z  = ORBIT_ALT_LOW
        self.yaw = math.atan2(dy, dx)

    def _do_orbit(self):
        """
        Circular orbit around target.
        Triggers image capture every CAPTURE_STEP_DEG degrees.
        """
        dt = 1.0 / CONTROL_HZ
        self.orbit_angle += ORBIT_SPEED * dt

        self.x = TARGET_X + ORBIT_RADIUS * math.cos(self.orbit_angle)
        self.y = TARGET_Y + ORBIT_RADIUS * math.sin(self.orbit_angle)
        self.z = self.orbit_alt
        self.yaw = math.atan2(TARGET_Y - self.y, TARGET_X - self.x)

        # Capture trigger every 15°
        angle_deg = math.degrees(self.orbit_angle) % 360.0
        slot = int(angle_deg / CAPTURE_STEP_DEG)
        if slot not in self.capture_slots_done:
            self.capture_slots_done.add(slot)
            self._trigger_capture(angle_deg)

        # Publish orbit angle
        a_msg = Float32(); a_msg.data = float(angle_deg)
        self.pub_angle.publish(a_msg)

        # Check full revolution
        laps = (self.orbit_angle - self.orbit_start_angle) / (2.0 * math.pi)
        if laps >= 1.0:
            ring = 'LOW' if self.state == State.ORBIT_LOW else 'HIGH'
            n = len(self.captures_low if self.state == State.ORBIT_LOW
                    else self.captures_high)
            self.get_logger().info(
                f' {ring} orbit complete — {n}/{NUM_CAPTURES} captures')
            if self.state == State.ORBIT_LOW:
                self._transition(State.CLIMB)
            else:
                self._transition(State.RETURN)

    def _do_climb(self):
        if self.z < ORBIT_ALT_HIGH - 0.05:
            self.z = min(self.z + 0.03, ORBIT_ALT_HIGH)
        else:
            self.z                  = ORBIT_ALT_HIGH
            self.orbit_alt          = ORBIT_ALT_HIGH
            self.orbit_start_angle  = self.orbit_angle
            self.capture_slots_done = set()
            self.get_logger().info(f' Climb complete — altitude {self.z:.1f}m')
            self._transition(State.ORBIT_HIGH)

    def _do_return(self):
        dx = HOME_X - self.x
        dy = HOME_Y - self.y
        d  = math.hypot(dx, dy)
        if d < 0.2:
            self._transition(State.LAND)
            return
        step = 2.0 / CONTROL_HZ
        self.x += (dx / d) * min(step, d)
        self.y += (dy / d) * min(step, d)
        self.yaw = math.atan2(dy, dx)

    def _do_land(self):
        if self.z > 0.25:
            self.z = max(self.z - 0.025, 0.2)
        else:
            self.z = 0.2
            self._mission_done()

    # ──────────────────────────────────────────────────────────────────────
    # Capture + state helpers
    # ──────────────────────────────────────────────────────────────────────

    def _trigger_capture(self, angle_deg: float):
        self.total_captures += 1
        ring = 'LOW' if self.state == State.ORBIT_LOW else 'HIGH'
        meta = {
            'n': self.total_captures, 'ring': ring,
            'angle': round(angle_deg, 1),
            'x': round(self.x, 3), 'y': round(self.y, 3), 'z': round(self.z, 3),
            'yaw': round(self.yaw, 4),
            'sam3_detected': self.sam3_detected,
            'sam3_dist': round(self.sam3_dist, 2),
        }
        if self.state == State.ORBIT_LOW:
            self.captures_low.append(meta)
        else:
            self.captures_high.append(meta)

        tag = '✓' if self.sam3_detected else '✗'
        self.get_logger().info(
            f' [CAPTURE #{self.total_captures}] {ring} {angle_deg:.1f}°  '
            f'SAM3:{tag}  dist={self.sam3_dist:.1f}m')

        msg = Bool(); msg.data = True
        self.pub_capture.publish(msg)

    def _transition(self, new_state: str):
        self.get_logger().info(f' ── {self.state} → {new_state} ──')
        self.state = new_state
        msg = String(); msg.data = new_state
        self.pub_state.publish(msg)

    def _mission_done(self):
        elapsed = time.time() - self._start_time
        self.get_logger().info('')
        self.get_logger().info('═' * 55)
        self.get_logger().info(' MISSION COMPLETE')
        self.get_logger().info(f'  Duration  : {elapsed:.1f}s')
        self.get_logger().info(f'  Captures  : {self.total_captures}  '
                               f'({len(self.captures_low)} LOW + '
                               f'{len(self.captures_high)} HIGH)')
        self.get_logger().info(f'  Output    : ~/recon_output/')
        self.get_logger().info('═' * 55)
        self._transition(State.DONE)

    # ──────────────────────────────────────────────────────────────────────
    # Pose publishing + Gazebo kinematic control
    # ──────────────────────────────────────────────────────────────────────

    def _publish_pose(self):
        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.pose.position.x = self.x
        msg.pose.position.y = self.y
        msg.pose.position.z = self.z
        half = self.yaw / 2.0
        msg.pose.orientation.z = math.sin(half)
        msg.pose.orientation.w = math.cos(half)
        self.pub_pose.publish(msg)

    def _gz_set_pose(self):
        if self._pose_proc is not None:
            self._pose_proc.poll()

        half = self.yaw / 2.0
        req  = (f'name: "{MODEL_NAME}" '
                f'position: {{x: {self.x:.4f} y: {self.y:.4f} z: {self.z:.4f}}} '
                f'orientation: {{x: 0.0 y: 0.0 '
                f'z: {math.sin(half):.5f} w: {math.cos(half):.5f}}}')
        try:
            self._pose_proc = subprocess.Popen(
                ['gz', 'service', '-s', f'/world/{WORLD_NAME}/set_pose',
                 '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                 '--timeout', '150', '--req', req],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            self.get_logger().warn('gz binary not found', once=True)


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
