"""
Per-target configuration shared across the drone_recon package.

Each entry contains everything that used to be hard-coded around the
fire hydrant scene:

  height_m   — assumed real-world height of the object (used by
               sam3_detector to estimate distance from bbox height)
  init_shape — name of the function in gen_init_pointcloud that seeds
               splatfacto with a synthetic-but-target-shaped point cloud
               ('hydrant', 'cylinder', 'sphere')
  init_args  — kwargs for the init shape function
  prune_box  — world-space bounding box for prune_gaussians (XY-radius +
               Z range, target assumed at world origin)

A 'default' entry is used as fallback for any prompt that isn't listed.
"""

TARGETS = {
    'fire hydrant': {
        'height_m': 0.60,
        'init_shape': 'hydrant',
        'init_args': {},
        'prune_box': {'xy_radius': 1.0, 'z_min': -0.15, 'z_max': 0.80},
    },
    'car': {
        'height_m': 1.50,
        'init_shape': 'cylinder',
        'init_args': {'radius': 1.0, 'height': 1.50, 'color': (60, 60, 200)},
        'prune_box': {'xy_radius': 3.0, 'z_min': -0.15, 'z_max': 1.80},
    },
    'traffic cone': {
        'height_m': 0.55,
        'init_shape': 'cylinder',
        'init_args': {'radius': 0.20, 'height': 0.55, 'color': (240, 90, 30)},
        'prune_box': {'xy_radius': 0.5, 'z_min': -0.15, 'z_max': 0.80},
    },
    'default': {
        'height_m': 0.80,
        'init_shape': 'cylinder',
        'init_args': {'radius': 0.50, 'height': 1.00, 'color': (180, 180, 180)},
        'prune_box': {'xy_radius': 1.5, 'z_min': -0.20, 'z_max': 1.50},
    },
}


def get(prompt: str) -> dict:
    """Return the target config for a prompt; case-insensitive; falls back
    to the 'default' entry. The returned dict is a shallow copy — callers
    may mutate it without affecting the table."""
    key = (prompt or '').strip().lower()
    return dict(TARGETS.get(key, TARGETS['default']))
