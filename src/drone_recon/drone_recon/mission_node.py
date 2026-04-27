#!/usr/bin/env python3
"""
Mission Node — drone_recon
===========================
Autonomous flight state machine for target inspection.

States:
  IDLE → SEARCH → APPROACH → ORBIT_LOW → CLIMB → ORBIT_HIGH → RETURN → LAND → DONE

Drone control: kinematic via `gz service set_pose` (no physics/PX4 needed).
  Position is tracked internally and teleported to Gazebo at 4 Hz.

Topics published:
  /drone/pose          (geometry_msgs/PoseStamped) - current drone world pose
  /mission/state       (std_msgs/String)            - current state name
  /mission/capture     (std_msgs/Bool)              - capture trigger pulse
  /mission/orbit_angle (std_msgs/Float32)           - current orbit angle (deg)

Topics subscribed:
  /sam3/detected    (std_msgs/Bool)     - target visible?
  /sam3/centroid_x  (std_msgs/Float32)  - target centroid X, normalized [0,1]
  /sam3/centroid_y  (std_msgs/Float32)  - target centroid Y, normalized [0,1]
  /sam3/distance    (std_msgs/Float32)  - estimated distance to target (m)
"""

import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Pose, Twist
from std_msgs.msg import String, Bool, Float32
from ros_gz_interfaces.srv import SetEntityPose

from drone_recon._singleton import acquire_singleton
from drone_recon import scene_config as _scenes


# ── Mission parameters ────────────────────────────────────────────────────────
# Scene geometry (waypoints, home, orbit radius/altitudes/speed) is loaded
# from drone_recon.scene_config at runtime via the `scene` ROS parameter.
# Anything below this point is scene-independent control-loop tuning.

WORLD_NAME  = 'recon_world'
MODEL_NAME  = 'x3'

# Capture: one image every 15° → 24 images per ring
CAPTURE_STEP_DEG = 15.0
NUM_CAPTURES     = int(360.0 / CAPTURE_STEP_DEG)  # 24

# How fast the drone moves between waypoints (m per control cycle)
SEARCH_STEP = 2.5 / 20.0   # 2.5 m/s at 20 Hz

WAYPOINT_THRESH_XY = 0.4  # m
WAYPOINT_THRESH_Z  = 0.3  # m

# Approach speed only — the approach distance threshold is derived per-scene
# from orbit_radius (orbit_radius + 0.3 m).
APPROACH_SPEED = 1.5    # m/s

# Control loop
CONTROL_HZ     = 20
POSE_UPDATE_DIV = 5     # send set_pose every N cycles → 4 Hz

# Velocity-mode controller gains. Used only when control_mode is
# 'velocity_kinematic'. P gains are per-axis; we add a feedforward term
# equal to the commanded-position rate of change so the drone tracks the
# state-machine trajectory instead of lagging behind a step.
VEL_KP_XY     = 2.0    # 1/s
VEL_KP_Z      = 2.0    # 1/s
VEL_KP_YAW    = 2.0    # 1/s
VEL_MAX_LIN   = 2.5    # m/s — clamp on linear velocity command
VEL_MAX_ANG   = 1.5    # rad/s — clamp on angular velocity command

# ── Target-position estimation (real search) ──────────────────────────────────
# Camera pitch matches SDF <pose>... 0.5236 ...</pose> (30° downward tilt).
# IMG dimensions and focal length must match sam3_detector.py / image_capture.py.
_CAM_PITCH      = 0.5236          # radians
_IMG_H_DIV_FX   = 720.0 / 640.0  # = 1.125; vertical / horizontal normalisation

# Require this many SAM3 detection hits accumulated into the estimate buffer
# before locking in the target position and transitioning to APPROACH.
# At 20 Hz and SAM3 stride=2, ~3 real SAM3 hits ≈ 0.5–1.5 s of viewing time.
_CONFIRM_HITS    = 5
_ESTIMATE_WINDOW = 20   # rolling window size for averaging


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

        # ── Scene config (declares all per-world geometry) ──────────────
        self.declare_parameter('scene', 'scene1_hydrant')
        scene_name = self.get_parameter('scene').value
        try:
            self.scene = _scenes.get(scene_name)
        except KeyError as e:
            self.get_logger().error(str(e))
            raise

        # ── Mission mode ────────────────────────────────────────────────
        # 'inspection' (default) — find target with SAM3, orbit it twice,
        #                          land. Produces hydrant-quality close-up
        #                          captures.
        # 'mapping'             — altitude-stratified lawnmower of the
        #                          whole search area, no SAM3 dependence,
        #                          no orbit. Captures continuously. Pair
        #                          with auto_prune=false to get a
        #                          whole-scene splat.
        self.declare_parameter('mission_mode', 'inspection')
        self.mission_mode = self.get_parameter('mission_mode').value
        if self.mission_mode not in ('inspection', 'mapping'):
            self.get_logger().warn(
                f'Unknown mission_mode "{self.mission_mode}" — '
                f'falling back to inspection')
            self.mission_mode = 'inspection'

        # ── Control mode ────────────────────────────────────────────────
        # 'kinematic'           — teleport via SetEntityPose (default; works
        #                         today without any flight controller).
        # 'velocity_kinematic'  — Tier 1 of the flight-controller plan.
        #                         Publishes Twist to /drone/cmd_vel and uses
        #                         gz pose feedback. SDF must include the
        #                         VelocityControl plugin (it does as of
        #                         this commit).
        self.declare_parameter('control_mode', 'kinematic')
        self.control_mode = self.get_parameter('control_mode').value
        if self.control_mode not in ('kinematic', 'velocity_kinematic'):
            self.get_logger().warn(
                f'Unknown control_mode "{self.control_mode}" — '
                f'falling back to kinematic')
            self.control_mode = 'kinematic'

        # Pull the values mission_node uses out of the scene dict so the
        # control loop reads instance attributes instead of module globals.
        self.HOME_X, self.HOME_Y, self.HOME_Z = self.scene['home']
        self.SEARCH_ALT       = self.scene['search_altitude']
        self.ORBIT_RADIUS     = self.scene['orbit_radius']
        self.ORBIT_ALT_LOW    = self.scene['orbit_alt_low']
        self.ORBIT_ALT_HIGH   = self.scene['orbit_alt_high']
        self.ORBIT_SPEED      = self.scene['orbit_speed']
        self.APPROACH_DIST    = self.ORBIT_RADIUS + 0.3
        if self.mission_mode == 'mapping':
            self.SEARCH_WAYPOINTS = _scenes.mapping_waypoints(self.scene)
        else:
            self.SEARCH_WAYPOINTS = _scenes.search_waypoints(self.scene)

        # ── Publishers ──────────────────────────────────────────────────
        self.pub_pose    = self.create_publisher(PoseStamped, '/drone/pose',          10)
        self.pub_target  = self.create_publisher(PoseStamped, '/mission/target',      10)
        self.pub_state   = self.create_publisher(String,      '/mission/state',       10)
        self.pub_capture = self.create_publisher(Bool,        '/mission/capture',     10)
        self.pub_angle   = self.create_publisher(Float32,     '/mission/orbit_angle', 10)

        # ── Subscribers ─────────────────────────────────────────────────
        self.create_subscription(Bool,    '/sam3/detected',   self._cb_detected,   10)
        self.create_subscription(Float32, '/sam3/centroid_x', self._cb_centroid_x, 10)
        self.create_subscription(Float32, '/sam3/centroid_y', self._cb_centroid_y, 10)
        self.create_subscription(Float32, '/sam3/distance',   self._cb_distance,   10)
        # In velocity_kinematic mode we close the loop on actual gz pose
        # (bridged from /model/x3/pose via ros_gz_bridge as a Pose).
        self.create_subscription(Pose,    '/drone/pose_actual', self._cb_pose_actual, 10)
        # Twist publisher — only used in velocity_kinematic mode. Always
        # created so the topic exists for inspection (e.g. ros2 topic echo).
        self.pub_cmd_vel = self.create_publisher(Twist, '/drone/cmd_vel', 10)

        # ── Drone pose (tracked internally, pushed to Gazebo via set_pose) ──
        self.x   = self.HOME_X
        self.y   = self.HOME_Y
        self.z   = self.HOME_Z
        self.yaw = math.pi   # facing -X toward target on startup

        # ── SAM3 feedback ───────────────────────────────────────────────
        self.sam3_detected = False
        self.sam3_cx       = 0.5
        self.sam3_cy       = 0.5
        self.sam3_dist     = 0.0

        # ── Target position (estimated via SAM3 ray-casting) ────────────
        # Defaults to origin so APPROACH works even if SAM3 never fires.
        self.target_x          = 0.0
        self.target_y          = 0.0
        self._target_confirmed = False   # True once enough hits accumulated
        self._target_buf       = []      # rolling buffer of (tx,ty) estimates

        # ── Mission state ───────────────────────────────────────────────
        self.state              = State.IDLE
        self.orbit_angle        = 0.0
        self.orbit_start_angle  = 0.0
        self.orbit_alt          = self.ORBIT_ALT_LOW
        self.capture_slots_done = set()
        self.total_captures     = 0
        self.captures_low       = []
        self.captures_high      = []

        # Search / return waypoint indices
        self.search_wp_idx = 0
        self.return_wp_idx = 0
        self._return_wps   = []   # computed when entering RETURN

        # Mapping-mode capture cadence: fire every N seconds during the
        # sweep so the splat has photo coverage of every patch of floor,
        # not just the orbit ring. Sized so a 2.5 m/s sweep gives ~1 image
        # per 3.75 m of travel — overlap depends on camera FOV.
        self._mapping_capture_period = 1.5  # seconds
        self._mapping_last_capture   = 0.0

        # Control helpers
        self.cycle      = 0
        self._start_time = None
        # Pose service client — bridged from /world/<world>/set_pose by
        # ros_gz_bridge. We call it asynchronously so the control loop
        # never blocks waiting for Gazebo to ack. _pose_pending is set to
        # the Future of an in-flight call; we skip the next call while it's
        # still pending instead of stacking up service calls.
        self._pose_cli     = self.create_client(
            SetEntityPose, f'/world/{WORLD_NAME}/set_pose')
        self._pose_pending = None
        self._pose_warned  = False

        # Velocity-mode state. actual_* are populated from /drone/pose_actual.
        # cmd_prev_* tracks the previous commanded position so we can
        # build a feedforward velocity (commanded rate of change).
        self.actual_x   = self.HOME_X
        self.actual_y   = self.HOME_Y
        self.actual_z   = self.HOME_Z
        self.actual_yaw = self.yaw
        self._actual_recv = False
        self._cmd_prev_x   = self.x
        self._cmd_prev_y   = self.y
        self._cmd_prev_z   = self.z
        self._cmd_prev_yaw = self.yaw

        # ── Timer ───────────────────────────────────────────────────────
        self.timer = self.create_timer(1.0 / CONTROL_HZ, self._loop)

        # Delay start 5 s for Gazebo + bridge to initialize
        self._start_timer = self.create_timer(5.0, self._start)

        self.get_logger().info('─' * 55)
        self.get_logger().info(f' drone_recon Mission Node  (scene={scene_name})')
        self.get_logger().info(f' Orbit: R={self.ORBIT_RADIUS}m  '
                               f'LOW={self.ORBIT_ALT_LOW}m  HIGH={self.ORBIT_ALT_HIGH}m')
        self.get_logger().info(f' Captures: {NUM_CAPTURES}/ring  '
                               f'({CAPTURE_STEP_DEG}° spacing)')
        self.get_logger().info(f' Search: {len(self.SEARCH_WAYPOINTS)}-waypoint lawnmower '
                               f'(real SAM3 detection, confirm={_CONFIRM_HITS} hits)')
        self.get_logger().info('─' * 55)

    # ──────────────────────────────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────────────────────────────

    def _cb_detected(self,   msg): self.sam3_detected = msg.data
    def _cb_centroid_x(self, msg): self.sam3_cx = msg.data
    def _cb_centroid_y(self, msg): self.sam3_cy = msg.data
    def _cb_distance(self,   msg): self.sam3_dist = msg.data

    def _cb_pose_actual(self, msg: Pose):
        """Actual drone pose from gz, bridged via ros_gz_bridge (Pose msg).
        Used by the velocity-mode controller as the closed-loop feedback."""
        self.actual_x = msg.position.x
        self.actual_y = msg.position.y
        self.actual_z = msg.position.z
        # quaternion → yaw (Z-axis rotation)
        q = msg.orientation
        self.actual_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self._actual_recv = True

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

        if self.control_mode == 'kinematic':
            if self.cycle % POSE_UPDATE_DIV == 0:
                self._gz_set_pose()
        else:   # 'velocity_kinematic'
            self._publish_cmd_vel()

    # ──────────────────────────────────────────────────────────────────────
    # Target position estimation
    # ──────────────────────────────────────────────────────────────────────

    def _estimate_target_pos(self):
        """
        Project the SAM3 detection into world coordinates via ray-casting.

        The camera coordinate system (from image_capture.py / SDF):
          optical +X (right)   in drone body = [0,        -1,       0       ]
          optical +Y (down)    in drone body = [-sin(p),   0,      -cos(p)  ]
          optical +Z (forward) in drone body = [ cos(p),   0,      -sin(p)  ]
        where p = 0.5236 rad (camera pitch down).

        A pixel (cx_norm, cy_norm) ∈ [0,1]² produces a ray in optical frame:
          r_x = (cx_norm - 0.5) * 2.0            (horizontal, right=+)
          r_y = (cy_norm - 0.5) * IMG_H/FX       (vertical,   down=+)
          r_z = 1.0                               (forward)

        That ray in body frame = r_x*opt_X + r_y*opt_Y + r_z*opt_Z.
        After rotating by drone yaw we get the world-frame ray direction.
        We then scale by SAM3 distance (or fall back to ground-plane
        intersection when distance is unavailable).
        """
        p   = _CAM_PITCH
        r_x = (self.sam3_cx - 0.5) * 2.0
        r_y = (self.sam3_cy - 0.5) * _IMG_H_DIV_FX

        # Ray in drone body frame
        bx = r_x * 0.0           + r_y * (-math.sin(p)) + 1.0 * math.cos(p)
        by = r_x * (-1.0)        + r_y * 0.0            + 1.0 * 0.0
        bz = r_x * 0.0           + r_y * (-math.cos(p)) + 1.0 * (-math.sin(p))

        mag = math.sqrt(bx**2 + by**2 + bz**2)
        bx, by, bz = bx / mag, by / mag, bz / mag

        # Rotate to world frame by drone yaw
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        wx = cy * bx - sy * by
        wy = sy * bx + cy * by
        wz = bz

        dist = self.sam3_dist
        if dist > 0.2:
            # Primary: use SAM3 depth estimate directly
            tx = self.x + dist * wx
            ty = self.y + dist * wy
        elif wz < -0.01:
            # Fallback: intersect ray with ground plane z = 0
            t  = -self.z / wz
            tx = self.x + t * wx
            ty = self.y + t * wy
        else:
            # Degenerate (ray nearly horizontal, no depth) — skip
            return None

        return tx, ty

    # ──────────────────────────────────────────────────────────────────────
    # State handlers
    # ──────────────────────────────────────────────────────────────────────

    def _do_search(self):
        # ── Mapping mode: no SAM3 dependence, capture continuously ───────
        if self.mission_mode == 'mapping':
            now = time.time()
            if (now - self._mapping_last_capture) >= self._mapping_capture_period:
                self._mapping_last_capture = now
                # Use the current search-altitude waypoint angle as a label;
                # mapping captures aren't tied to a "ring" so we just dump
                # them all into low_ring/.
                self._trigger_capture(0.0)

            # Walk the mapping waypoints. When done, return home directly
            # (no APPROACH/ORBIT — there's no target to orbit).
            if self.search_wp_idx >= len(self.SEARCH_WAYPOINTS):
                self.get_logger().info(
                    f' Mapping sweep complete — {self.total_captures} captures')
                self._return_wps   = self._compute_return_waypoints()
                self.return_wp_idx = 0
                self._transition(State.RETURN)
                return

            wp = self.SEARCH_WAYPOINTS[self.search_wp_idx]
            tx, ty, tz = wp
            dx, dy, dz = tx - self.x, ty - self.y, tz - self.z
            dxy = math.hypot(dx, dy)
            if abs(dz) > WAYPOINT_THRESH_Z:
                step_z = min(abs(dz), 0.04)
                self.z += math.copysign(step_z, dz)
                self.yaw = math.atan2(ty - self.y, tx - self.x)
                return
            if dxy > WAYPOINT_THRESH_XY:
                step = min(SEARCH_STEP, dxy)
                self.x += (dx / dxy) * step
                self.y += (dy / dxy) * step
                self.yaw = math.atan2(dy, dx)
                return
            self.search_wp_idx += 1
            if self.search_wp_idx < len(self.SEARCH_WAYPOINTS):
                nxt = self.SEARCH_WAYPOINTS[self.search_wp_idx]
                self.get_logger().info(
                    f' Map WP {self.search_wp_idx}/{len(self.SEARCH_WAYPOINTS)}'
                    f' → ({nxt[0]:.1f},{nxt[1]:.1f},{nxt[2]:.1f})')
            return

        # ── Inspection mode (default) — accumulate SAM3 hits, then APPROACH
        # ── Accumulate target estimates while SAM3 is detecting ──────────
        if self.sam3_detected and not self._target_confirmed:
            est = self._estimate_target_pos()
            if est is not None:
                self._target_buf.append(est)
                if len(self._target_buf) > _ESTIMATE_WINDOW:
                    self._target_buf.pop(0)

                if len(self._target_buf) >= _CONFIRM_HITS:
                    avg_x = sum(e[0] for e in self._target_buf) / len(self._target_buf)
                    avg_y = sum(e[1] for e in self._target_buf) / len(self._target_buf)
                    self.target_x = avg_x
                    self.target_y = avg_y
                    self._target_confirmed = True
                    self.get_logger().info(
                        f' TARGET CONFIRMED at ({avg_x:.2f}, {avg_y:.2f}) m  '
                        f'[{len(self._target_buf)} estimates, '
                        f'drone at ({self.x:.1f},{self.y:.1f},{self.z:.1f})]')
                    self._transition(State.APPROACH)
                    return
                else:
                    self.get_logger().info(
                        f' Target detected — estimate ({est[0]:.2f},{est[1]:.2f})'
                        f'  hits={len(self._target_buf)}/{_CONFIRM_HITS}',
                        throttle_duration_sec=1.0)

        # ── Waypoint navigation ──────────────────────────────────────────
        if self.search_wp_idx >= len(self.SEARCH_WAYPOINTS):
            # All waypoints exhausted without enough detections
            if self._target_buf:
                avg_x = sum(e[0] for e in self._target_buf) / len(self._target_buf)
                avg_y = sum(e[1] for e in self._target_buf) / len(self._target_buf)
                self.target_x = avg_x
                self.target_y = avg_y
                self.get_logger().warn(
                    f' Search exhausted — best estimate ({avg_x:.2f},{avg_y:.2f})')
            else:
                self.get_logger().warn(
                    ' Search exhausted — target NOT found; defaulting to origin (0,0)')
            self._transition(State.APPROACH)
            return

        wp = self.SEARCH_WAYPOINTS[self.search_wp_idx]
        tx, ty, tz = wp

        dx, dy, dz = tx - self.x, ty - self.y, tz - self.z
        dxy = math.hypot(dx, dy)

        # Rise to search altitude before moving laterally
        if abs(dz) > WAYPOINT_THRESH_Z:
            step_z = min(abs(dz), 0.04)
            self.z += math.copysign(step_z, dz)
            self.yaw = math.atan2(ty - self.y, tx - self.x)
            return

        if dxy > WAYPOINT_THRESH_XY:
            step = min(SEARCH_STEP, dxy)
            self.x += (dx / dxy) * step
            self.y += (dy / dxy) * step
            self.yaw = math.atan2(dy, dx)
            return

        # Waypoint reached
        self.search_wp_idx += 1
        if self.search_wp_idx < len(self.SEARCH_WAYPOINTS):
            nxt = self.SEARCH_WAYPOINTS[self.search_wp_idx]
            self.get_logger().info(
                f' Search WP {self.search_wp_idx}/{len(self.SEARCH_WAYPOINTS)}'
                f' → ({nxt[0]:.1f},{nxt[1]:.1f},{nxt[2]:.1f})')

    def _do_approach(self):
        tx, ty = self.target_x, self.target_y
        dist = math.hypot(self.x - tx, self.y - ty)

        if not self.sam3_detected and dist > self.ORBIT_RADIUS * 2.5:
            self.search_wp_idx = len(self.SEARCH_WAYPOINTS) - 1
            self._transition(State.SEARCH)
            return

        if dist <= self.APPROACH_DIST:
            entry_angle = math.atan2(self.y - ty, self.x - tx)
            self.orbit_angle        = entry_angle
            self.orbit_start_angle  = entry_angle
            self.orbit_alt          = self.ORBIT_ALT_LOW
            self.capture_slots_done = set()
            self.x = tx + self.ORBIT_RADIUS * math.cos(entry_angle)
            self.y = ty + self.ORBIT_RADIUS * math.sin(entry_angle)
            self.z = self.ORBIT_ALT_LOW
            self.get_logger().info(
                f' Approach complete — starting LOW orbit at R={self.ORBIT_RADIUS}m '
                f'around ({tx:.2f},{ty:.2f})')
            self._transition(State.ORBIT_LOW)
            return

        dx = tx - self.x
        dy = ty - self.y
        d  = math.hypot(dx, dy)
        step = APPROACH_SPEED / CONTROL_HZ
        self.x += (dx / d) * min(step, d)
        self.y += (dy / d) * min(step, d)
        self.z  = self.ORBIT_ALT_LOW
        self.yaw = math.atan2(dy, dx)

    def _do_orbit(self):
        tx, ty = self.target_x, self.target_y
        dt = 1.0 / CONTROL_HZ
        self.orbit_angle += self.ORBIT_SPEED * dt

        self.x = tx + self.ORBIT_RADIUS * math.cos(self.orbit_angle)
        self.y = ty + self.ORBIT_RADIUS * math.sin(self.orbit_angle)
        self.z = self.orbit_alt
        self.yaw = math.atan2(ty - self.y, tx - self.x)

        angle_deg = math.degrees(self.orbit_angle) % 360.0
        slot = int(angle_deg / CAPTURE_STEP_DEG)
        if slot not in self.capture_slots_done:
            self.capture_slots_done.add(slot)
            self._trigger_capture(angle_deg)

        a_msg = Float32(); a_msg.data = float(angle_deg)
        self.pub_angle.publish(a_msg)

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
                self._return_wps   = self._compute_return_waypoints()
                self.return_wp_idx = 0
                self._transition(State.RETURN)

    def _do_climb(self):
        if self.z < self.ORBIT_ALT_HIGH - 0.05:
            self.z = min(self.z + 0.03, self.ORBIT_ALT_HIGH)
        else:
            self.z                  = self.ORBIT_ALT_HIGH
            self.orbit_alt          = self.ORBIT_ALT_HIGH
            self.orbit_start_angle  = self.orbit_angle
            self.capture_slots_done = set()
            self.get_logger().info(f' Climb complete — altitude {self.z:.1f}m')
            self._transition(State.ORBIT_HIGH)

    def _compute_return_waypoints(self):
        """Build a return path from the discovered target back to home,
        using the scene's exit_corridor (e.g. the gap in a barrier).
        Delegates to scene_config.return_waypoints so the rule is shared
        across scenes."""
        return _scenes.return_waypoints(self.scene,
                                        (self.target_x, self.target_y))

    def _do_return(self):
        if self.return_wp_idx >= len(self._return_wps):
            self._transition(State.LAND)
            return

        wp = self._return_wps[self.return_wp_idx]
        tx, ty, tz = wp

        dx, dy, dz = tx - self.x, ty - self.y, tz - self.z
        dxy = math.hypot(dx, dy)

        # Rise to safe altitude first before moving laterally
        if abs(dz) > WAYPOINT_THRESH_Z:
            step_z = min(abs(dz), 0.04)
            self.z += math.copysign(step_z, dz)
            return

        if dxy > WAYPOINT_THRESH_XY:
            step = min(SEARCH_STEP, dxy)
            self.x += (dx / dxy) * step
            self.y += (dy / dxy) * step
            self.yaw = math.atan2(dy, dx)
            return

        # Waypoint reached
        self.return_wp_idx += 1
        if self.return_wp_idx < len(self._return_wps):
            nxt = self._return_wps[self.return_wp_idx]
            self.get_logger().info(
                f' Return WP {self.return_wp_idx}/{len(self._return_wps)}'
                f' → ({nxt[0]:.1f},{nxt[1]:.1f},{nxt[2]:.1f})')

    def _do_land(self):
        self.x = self.HOME_X
        self.y = self.HOME_Y
        if self.z > 0.2:
            self.z = max(self.z - 0.025, 0.15)
        else:
            self.z = 0.15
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

        tag = '+' if self.sam3_detected else '-'
        self.get_logger().info(
            f' [CAPTURE #{self.total_captures}] {ring} {angle_deg:.1f}°  '
            f'SAM3:{tag}  dist={self.sam3_dist:.1f}m')

        msg = Bool(); msg.data = True
        self.pub_capture.publish(msg)

    def _transition(self, new_state: str):
        self.get_logger().info(f' -- {self.state} -> {new_state} --')
        self.state = new_state
        msg = String(); msg.data = new_state
        self.pub_state.publish(msg)

    def _mission_done(self):
        elapsed = time.time() - self._start_time
        self.get_logger().info('')
        self.get_logger().info('=' * 55)
        self.get_logger().info(' MISSION COMPLETE')
        self.get_logger().info(f'  Target pos : ({self.target_x:.2f}, {self.target_y:.2f}) m')
        self.get_logger().info(f'  Duration   : {elapsed:.1f}s')
        self.get_logger().info(f'  Captures   : {self.total_captures}  '
                               f'({len(self.captures_low)} LOW + '
                               f'{len(self.captures_high)} HIGH)')
        self.get_logger().info(f'  Output     : ~/recon_output/')
        self.get_logger().info('=' * 55)
        self._transition(State.DONE)
        # Stop the control loop so this instance no longer calls _gz_set_pose()
        # or publishes /drone/pose. Without this, an old mission_node left over
        # from a previous launch fights the new one for control of the drone.
        self.timer.cancel()

    # ──────────────────────────────────────────────────────────────────────
    # Pose publishing + Gazebo kinematic control
    # ──────────────────────────────────────────────────────────────────────

    def _publish_pose(self):
        now = self.get_clock().now().to_msg()

        # In kinematic mode the commanded pose IS the actual pose (after
        # set_pose propagates), so use self.x/y/z. In velocity mode we
        # publish the actual gz pose so downstream consumers
        # (image_capture, sam3_detector, flight_logger) see where the
        # drone really is. Until the first feedback arrives, fall back
        # to commanded — better to publish something than block startup.
        if self.control_mode == 'velocity_kinematic' and self._actual_recv:
            px, py, pz, pyaw = (self.actual_x, self.actual_y,
                                self.actual_z, self.actual_yaw)
        else:
            px, py, pz, pyaw = self.x, self.y, self.z, self.yaw

        msg = PoseStamped()
        msg.header.stamp    = now
        msg.header.frame_id = 'world'
        msg.pose.position.x = px
        msg.pose.position.y = py
        msg.pose.position.z = pz
        half = pyaw / 2.0
        msg.pose.orientation.z = math.sin(half)
        msg.pose.orientation.w = math.cos(half)
        self.pub_pose.publish(msg)

        tgt = PoseStamped()
        tgt.header.stamp    = now
        tgt.header.frame_id = 'world'
        tgt.pose.position.x = self.target_x
        tgt.pose.position.y = self.target_y
        tgt.pose.position.z = self.ORBIT_ALT_LOW
        self.pub_target.publish(tgt)

    def _publish_cmd_vel(self):
        """
        Velocity-kinematic controller (Tier 1).

        Reads:  self.x/y/z/yaw      — commanded trajectory from the state
                                      machine (same nudging behavior as
                                      kinematic mode)
                self.actual_*       — feedback from /drone/pose_actual
        Writes: /drone/cmd_vel      — Twist applied by the gz
                                      VelocityControl plugin to the link

        Output = K_p · (commanded − actual) + d/dt(commanded)
        Linear and angular components clamped to VEL_MAX_*.
        Falls back to a safe zero-Twist while we're still waiting for the
        first actual-pose feedback message.
        """
        msg = Twist()

        if not self._actual_recv:
            # No feedback yet — publish zero so the drone holds. Capture
            # the commanded "previous" so the first feedforward step is sane.
            self._cmd_prev_x   = self.x
            self._cmd_prev_y   = self.y
            self._cmd_prev_z   = self.z
            self._cmd_prev_yaw = self.yaw
            self.pub_cmd_vel.publish(msg)
            return

        dt = 1.0 / CONTROL_HZ

        # Feedforward: commanded position is moving — drone needs that
        # velocity even if error is zero.
        ff_x = (self.x - self._cmd_prev_x) / dt
        ff_y = (self.y - self._cmd_prev_y) / dt
        ff_z = (self.z - self._cmd_prev_z) / dt
        ff_yaw = ((self.yaw - self._cmd_prev_yaw + math.pi)
                  % (2 * math.pi) - math.pi) / dt   # wrap

        # Closed-loop position error → velocity
        vx = VEL_KP_XY  * (self.x - self.actual_x) + ff_x
        vy = VEL_KP_XY  * (self.y - self.actual_y) + ff_y
        vz = VEL_KP_Z   * (self.z - self.actual_z) + ff_z

        yaw_err = (self.yaw - self.actual_yaw + math.pi) % (2 * math.pi) - math.pi
        wz = VEL_KP_YAW * yaw_err + ff_yaw

        # Clamp linear velocity magnitude (preserve direction)
        v_mag = math.sqrt(vx * vx + vy * vy + vz * vz)
        if v_mag > VEL_MAX_LIN:
            scale = VEL_MAX_LIN / v_mag
            vx *= scale; vy *= scale; vz *= scale

        # Clamp angular velocity
        if abs(wz) > VEL_MAX_ANG:
            wz = math.copysign(VEL_MAX_ANG, wz)

        msg.linear.x  = float(vx)
        msg.linear.y  = float(vy)
        msg.linear.z  = float(vz)
        msg.angular.z = float(wz)
        self.pub_cmd_vel.publish(msg)

        self._cmd_prev_x   = self.x
        self._cmd_prev_y   = self.y
        self._cmd_prev_z   = self.z
        self._cmd_prev_yaw = self.yaw

    def _gz_set_pose(self):
        """
        Send a kinematic teleport command to Gazebo via the bridged
        SetEntityPose service. Non-blocking: we track the previous call's
        Future and skip the next call if Gazebo hasn't responded yet,
        instead of queueing up service calls when the world is slow.
        """
        # Skip if a previous call is still in flight — better than stacking
        # up async requests if Gazebo briefly stalls.
        if self._pose_pending is not None and not self._pose_pending.done():
            return

        if not self._pose_cli.service_is_ready():
            if not self._pose_warned:
                self.get_logger().warn(
                    f'/world/{WORLD_NAME}/set_pose service not yet ready — '
                    'is ros_gz_bridge running and the service bridge configured?',
                    once=True)
                self._pose_warned = True
            return

        req = SetEntityPose.Request()
        req.entity.name = MODEL_NAME
        req.entity.type = 2   # ros_gz_interfaces/Entity.MODEL
        req.pose.position.x = float(self.x)
        req.pose.position.y = float(self.y)
        req.pose.position.z = float(self.z)
        half = self.yaw / 2.0
        req.pose.orientation.x = 0.0
        req.pose.orientation.y = 0.0
        req.pose.orientation.z = math.sin(half)
        req.pose.orientation.w = math.cos(half)
        self._pose_pending = self._pose_cli.call_async(req)


# ──────────────────────────────────────────────────────────────────────────────

def main(args=None):
    # Refuse to start if another mission_node is already running. Otherwise
    # both instances race on /world/.../set_pose and the drone wobbles.
    _lock = acquire_singleton('mission_node')   # noqa: F841 (held for lifetime)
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
