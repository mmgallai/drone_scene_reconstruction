#!/usr/bin/env python3
"""
Generate AprilTag board texture for Gazebo simulation.
Creates a 4x4 grid of AprilTag 36h11 markers saved as a PNG texture.
Run this once before launching the simulation.
"""

import cv2
import numpy as np
import os

OUTPUT_PATH = '/tmp/apriltag_board.png'

# AprilTag 36h11 dictionary
dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11)

# Board layout: 2x2 grid of markers (easier to detect from distance)
BOARD_SIZE_PX = 800   # pixels total
MARKER_COUNT = 4       # 2x2 arrangement
MARKERS_X = 2
MARKERS_Y = 2
MARGIN_PX = 40         # white border around the board

# Compute sizes
inner_size = BOARD_SIZE_PX - 2 * MARGIN_PX
cell_size = inner_size // max(MARKERS_X, MARKERS_Y)
marker_size = int(cell_size * 0.75)   # marker fills 75% of cell
marker_gap = cell_size - marker_size  # white space between markers

# Create white background board
board_img = np.ones((BOARD_SIZE_PX, BOARD_SIZE_PX, 3), dtype=np.uint8) * 255

marker_id = 0
for row in range(MARKERS_Y):
    for col in range(MARKERS_X):
        # Generate single marker image
        marker_img = np.zeros((marker_size, marker_size), dtype=np.uint8)
        cv2.aruco.drawMarker(dictionary, marker_id, marker_size, marker_img, 1)

        # Convert to 3-channel
        marker_rgb = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

        # Compute position in board (top-left corner of marker)
        x_offset = MARGIN_PX + col * cell_size + marker_gap // 2
        y_offset = MARGIN_PX + row * cell_size + marker_gap // 2

        # Place marker on board
        board_img[y_offset:y_offset + marker_size,
                  x_offset:x_offset + marker_size] = marker_rgb

        print(f"  Placed marker ID {marker_id} at ({x_offset}, {y_offset})")
        marker_id += 1

# Add thin black border
cv2.rectangle(board_img, (MARGIN_PX // 2, MARGIN_PX // 2),
              (BOARD_SIZE_PX - MARGIN_PX // 2, BOARD_SIZE_PX - MARGIN_PX // 2),
              (0, 0, 0), 2)

# Add informational text
cv2.putText(board_img, 'AprilTag 36h11  IDs: 0-3',
            (MARGIN_PX, BOARD_SIZE_PX - MARGIN_PX // 2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)

cv2.imwrite(OUTPUT_PATH, board_img)
print(f"\nAprilTag board texture saved to: {OUTPUT_PATH}")
print(f"Board: {BOARD_SIZE_PX}x{BOARD_SIZE_PX} px, {MARKERS_X}x{MARKERS_Y} markers (IDs 0-3), 36h11 family")

# Also generate individual tag textures for reference
os.makedirs('/tmp/apriltags/', exist_ok=True)
for i in range(4):
    tag = np.zeros((200, 200), dtype=np.uint8)
    cv2.aruco.drawMarker(dictionary, i, 200, tag, 1)
    cv2.imwrite(f'/tmp/apriltags/tag_{i}.png', tag)

print("Individual tag PNGs saved to /tmp/apriltags/")
