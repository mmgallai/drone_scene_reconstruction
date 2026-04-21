#!/usr/bin/env python3
"""
Prepare COLMAP Workspace from Mission Output
=============================================
Takes the captured images and pose metadata from ~/mission_output/
and sets up a COLMAP workspace for Structure-from-Motion reconstruction.

Usage:
  python3 prepare_colmap.py [--mission-dir ~/mission_output] [--run-colmap]

Output structure:
  ~/mission_output/colmap/
  ├── images/         ← symlinks or copies of all captured images
  ├── sparse/         ← output directory for COLMAP sparse reconstruction
  ├── dense/          ← output directory for dense MVS reconstruction
  ├── database.db     ← COLMAP feature database
  ├── cameras.txt     ← COLMAP camera model
  ├── images.txt      ← COLMAP image poses (if known poses mode)
  └── points3D.txt    ← (empty, filled by COLMAP)

COLMAP reconstruction commands (after this script):
  # Option A: Automatic reconstruction (recommended)
  colmap automatic_reconstructor \
      --workspace_path ~/mission_output/colmap \
      --image_path ~/mission_output/colmap/images \
      --single_camera 1

  # Option B: Manual pipeline (SfM + MVS)
  colmap feature_extractor --database_path .../database.db --image_path .../images
  colmap exhaustive_matcher --database_path .../database.db
  colmap mapper --database_path .../database.db --image_path .../images --output_path .../sparse
  colmap image_undistorter --image_path .../images --input_path .../sparse/0 --output_path .../dense
  colmap patch_match_stereo --workspace_path .../dense
  colmap stereo_fusion --workspace_path .../dense --output_path .../dense/fused.ply
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path


# ─── COLMAP Cameras.txt format ────────────────────────────────────────────────

def write_colmap_cameras_txt(cameras_json: dict, output_path: Path):
    """Write COLMAP cameras.txt in PINHOLE format."""
    content = (
        '# COLMAP cameras.txt\n'
        '# Camera list with one line of data per camera:\n'
        '#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n'
        '# PINHOLE: fx, fy, cx, cy\n\n'
    )
    params = cameras_json.get('params', [320, 320, 320, 240])
    w = cameras_json.get('width', 640)
    h = cameras_json.get('height', 480)
    content += f"1 PINHOLE {w} {h} {params[0]:.4f} {params[1]:.4f} {params[2]:.4f} {params[3]:.4f}\n"

    with open(output_path, 'w') as f:
        f.write(content)
    print(f'  Written: {output_path}')


def write_colmap_images_txt(captures: list, output_path: Path):
    """
    Write COLMAP images.txt.
    Format: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
    Then empty line + POINTS2D[] line (empty for known-pose mode).

    Note: COLMAP uses camera-from-world (Rcw, tcw) convention.
    Our poses are world-from-camera (Rwc, twc = drone position).
    Conversion: Rcw = Rwc^T, tcw = -Rcw @ twc
    """
    lines = [
        '# COLMAP images.txt',
        '# Image list with two lines of data per image:',
        '#   IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME',
        '#   POINTS2D[] as (X, Y, POINT3D_ID)',
        '# Number of images: ' + str(len(captures)),
        '',
    ]

    for cap in captures:
        pose = cap.get('drone_pose_world', {})
        if not pose:
            continue

        pos = pose.get('position', {'x': 0, 'y': 0, 'z': 0})
        quat = pose.get('quaternion', {'x': 0, 'y': 0, 'z': 0, 'w': 1})

        # World-to-drone quaternion (inverse of drone-to-world)
        # q_inv = conjugate for unit quaternion
        qw =  quat.get('w', 1.0)
        qx = -quat.get('x', 0.0)
        qy = -quat.get('y', 0.0)
        qz = -quat.get('z', 0.0)

        # Drone position in world frame
        tx_w = pos['x']
        ty_w = pos['y']
        tz_w = pos['z']

        # Camera-from-world translation: t_cw = -R_cw @ t_w
        # R_cw from quaternion q_inv = (qw, qx, qy, qz)
        # R_cw @ v for pure yaw rotation:
        yaw = 2 * math.atan2(quat.get('z', 0), quat.get('w', 1))
        R_cw = [
            [ math.cos(yaw), math.sin(yaw), 0],
            [-math.sin(yaw), math.cos(yaw), 0],
            [0, 0, 1],
        ]
        tx_c = -(R_cw[0][0]*tx_w + R_cw[0][1]*ty_w + R_cw[0][2]*tz_w)
        ty_c = -(R_cw[1][0]*tx_w + R_cw[1][1]*ty_w + R_cw[1][2]*tz_w)
        tz_c = -(R_cw[2][0]*tx_w + R_cw[2][1]*ty_w + R_cw[2][2]*tz_w)

        img_name = Path(cap['filename']).name
        img_id = cap['capture_index']

        lines.append(
            f"{img_id} {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f} "
            f"{tx_c:.6f} {ty_c:.6f} {tz_c:.6f} 1 {img_name}")
        lines.append('')  # Empty POINTS2D line

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'  Written: {output_path}')


def write_colmap_points3d_txt(output_path: Path):
    """Write empty points3D.txt (COLMAP will fill it during reconstruction)."""
    with open(output_path, 'w') as f:
        f.write('# COLMAP points3D.txt (empty - populated by COLMAP mapper)\n')
    print(f'  Written: {output_path}')


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Prepare COLMAP workspace from drone mission output')
    parser.add_argument(
        '--mission-dir', default=str(Path.home() / 'mission_output'),
        help='Path to mission output directory')
    parser.add_argument(
        '--run-colmap', action='store_true',
        help='Also run COLMAP automatic reconstruction (requires colmap installed)')
    args = parser.parse_args()

    mission_dir = Path(args.mission_dir)
    if not mission_dir.exists():
        print(f'ERROR: Mission directory not found: {mission_dir}')
        print('Run the drone mission first: ros2 launch drone_mission demo.launch.py')
        sys.exit(1)

    poses_file = mission_dir / 'poses.json'
    cameras_file = mission_dir / 'cameras.json'
    if not poses_file.exists():
        print(f'ERROR: poses.json not found in {mission_dir}')
        sys.exit(1)

    # ── Load mission data ──────────────────────────────────────────────────
    with open(poses_file) as f:
        poses_data = json.load(f)
    with open(cameras_file) as f:
        cameras_data = json.load(f)

    captures = poses_data.get('captures', [])
    print(f'\n[COLMAP Prep] Mission: {len(captures)} captures')
    low  = [c for c in captures if c.get('ring') == 'low_ring']
    high = [c for c in captures if c.get('ring') == 'high_ring']
    print(f'  LOW ring:  {len(low)} images')
    print(f'  HIGH ring: {len(high)} images')
    det  = [c for c in captures if c.get('apriltag', {}).get('detected')]
    print(f'  AprilTag detected in: {len(det)}/{len(captures)} captures')

    # ── Create COLMAP workspace ────────────────────────────────────────────
    colmap_dir = mission_dir / 'colmap'
    images_dir = colmap_dir / 'images'
    sparse_dir = colmap_dir / 'sparse'
    dense_dir  = colmap_dir / 'dense'

    for d in [colmap_dir, images_dir, sparse_dir, dense_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f'\n[COLMAP Prep] Creating workspace: {colmap_dir}')

    # ── Copy images ────────────────────────────────────────────────────────
    copied = 0
    for cap in captures:
        src = mission_dir / cap['filename']
        if src.exists():
            dst = images_dir / src.name
            shutil.copy2(src, dst)
            copied += 1

    print(f'  Copied {copied} images → {images_dir}')

    # ── Write COLMAP text files ────────────────────────────────────────────
    write_colmap_cameras_txt(cameras_data, colmap_dir / 'cameras.txt')
    write_colmap_images_txt(captures, colmap_dir / 'images.txt')
    write_colmap_points3d_txt(colmap_dir / 'points3D.txt')

    # ── Summary ───────────────────────────────────────────────────────────
    print('\n' + '─' * 60)
    print('COLMAP workspace ready!')
    print(f'  Workspace: {colmap_dir}')
    print(f'  Images:    {copied}')
    print()
    print('To run COLMAP reconstruction:')
    print()
    print('  # Option A: Automatic (easiest)')
    print(f'  colmap automatic_reconstructor \\')
    print(f'      --workspace_path {colmap_dir} \\')
    print(f'      --image_path {images_dir} \\')
    print(f'      --single_camera 1')
    print()
    print('  # Option B: Step by step')
    print(f'  colmap feature_extractor \\')
    print(f'      --database_path {colmap_dir}/database.db \\')
    print(f'      --image_path {images_dir}')
    print(f'  colmap exhaustive_matcher \\')
    print(f'      --database_path {colmap_dir}/database.db')
    print(f'  colmap mapper \\')
    print(f'      --database_path {colmap_dir}/database.db \\')
    print(f'      --image_path {images_dir} \\')
    print(f'      --output_path {sparse_dir}')
    print()

    # ── Optionally run COLMAP ──────────────────────────────────────────────
    if args.run_colmap:
        if shutil.which('colmap') is None:
            print('WARNING: colmap not found in PATH. Install with:')
            print('  sudo apt install colmap')
        else:
            print('[COLMAP] Running automatic reconstruction...')
            result = subprocess.run([
                'colmap', 'automatic_reconstructor',
                '--workspace_path', str(colmap_dir),
                '--image_path', str(images_dir),
                '--single_camera', '1',
            ], capture_output=False)
            if result.returncode == 0:
                print('[COLMAP] Reconstruction complete!')
                print(f'  Sparse model: {sparse_dir}')
            else:
                print('[COLMAP] Reconstruction may have failed. Check output above.')


if __name__ == '__main__':
    main()
