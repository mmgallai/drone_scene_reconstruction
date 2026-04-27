"""
Reconstruction with Depth Anything 3 — joint depth + pose + colored
point cloud from an arbitrary set of views.

Used as the default reconstruction method for whole-scene mapping
(mission_mode=mapping) where splatfacto's tight-orbit assumption breaks
down. See docs/depth_anything_3.md for install instructions and rationale.

Usage (after capturing images via the launch with auto_recon:=false):

    ros2 run drone_recon run_recon_da3 ~/recon_output
    ros2 run drone_recon run_recon_da3 ~/recon_output --output-name myroom.ply

Output: a single colored PLY in <output_dir>/exports/.

This module shells out to the `da3` CLI rather than importing the
package directly. Three reasons:
  1. DA3 installs xformers + a GB-scale model into user-site, which
     shouldn't be loaded by ROS nodes that don't need it.
  2. The CLI is the API contract maintained by the upstream repo —
     less likely to break across DA3 versions.
  3. We can run it under our own clean PYTHONPATH (same trick as
     ns-train) without leaking the dependency into other nodes.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


# Same PYTHONPATH cleanup used for nerfstudio: strip the ROS-injected
# /usr/lib/python3/dist-packages, keep user-site first.
_USER_SITE = str(Path.home() / '.local/lib/python3.12/site-packages')
_BAD_PYPATHS = {
    '/usr/lib/python3/dist-packages',
    '/usr/lib/python3.12/dist-packages',
}


def _da3_env() -> dict:
    env = os.environ.copy()
    parts = [p for p in env.get('PYTHONPATH', '').split(':')
             if p and p not in _BAD_PYPATHS]
    env['PYTHONPATH'] = ':'.join([_USER_SITE] + parts)
    env.pop('PYTHONNOUSERSITE', None)
    return env


def _find_da3_cli() -> str | None:
    """Return the absolute path to the `da3` CLI, or None if not found.
    Searched in priority order:
      1. PATH
      2. The dedicated DA3 venv (~/.venvs/da3/bin/da3) — needed because
         DA3 requires numpy<2 which conflicts with the rest of our stack,
         so the recommended install is into an isolated venv.
      3. ~/.local/bin/da3 (a `pip install --user` install)
    """
    p = shutil.which('da3')
    if p:
        return p
    venv_bin = Path.home() / '.venvs/da3/bin/da3'
    if venv_bin.exists():
        return str(venv_bin)
    user_bin = Path.home() / '.local/bin/da3'
    if user_bin.exists():
        return str(user_bin)
    return None


def _images_dir(output_dir: Path) -> Path | None:
    """Pick the directory we should hand to DA3. Prefer the flat
    `images/` parent (so DA3 sees both rings as one set); fall back to
    individual ring dirs if that's empty."""
    images = output_dir / 'images'
    if not images.exists():
        return None
    # If images/ has subdirs (low_ring, high_ring), DA3 walks them
    # recursively. Hand it the parent.
    return images


def run(output_dir: Path, output_name: str = 'scene_da3.ply') -> int:
    """
    Run Depth Anything 3 against the captures in <output_dir>/images/.
    Returns 0 on success, non-zero otherwise.
    Logs to <output_dir>/reconstruction.log so the user can `tail -f`
    the same file used by the splatfacto pipeline.
    """
    output_dir = output_dir.expanduser().resolve()

    cli = _find_da3_cli()
    if cli is None:
        sys.stderr.write(
            '[recon] depth_anything_3 not on PATH.\n'
            '        Install per docs/depth_anything_3.md, or pass\n'
            '        recon_method:=splatfacto in the launch.\n')
        return 2

    images = _images_dir(output_dir)
    if images is None:
        sys.stderr.write(f'[recon] no images dir at {output_dir/"images"}\n')
        return 3

    export_dir = output_dir / 'exports'
    export_dir.mkdir(exist_ok=True)
    log_path = output_dir / 'reconstruction.log'

    cmd = [
        cli, 'auto', str(images),
        '--export-format', 'ply',
        '--export-dir',    str(export_dir),
    ]
    print(f'[recon] DA3 starting on {images}')
    print(f'[recon]   {" ".join(cmd)}')
    with open(log_path, 'a') as f:
        f.write(f'\n=== depth_anything_3 (auto) ===\n  {" ".join(cmd)}\n\n')
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                            text=True, env=_da3_env()).returncode
    if rc != 0:
        sys.stderr.write(f'[recon] DA3 failed (rc={rc}) — see {log_path}\n')
        return rc

    # DA3 writes its PLY under export_dir; rename to our canonical name
    # if needed so downstream tooling has a stable filename.
    plys = sorted(export_dir.glob('*.ply'),
                  key=lambda p: p.stat().st_mtime)
    da3_plys = [p for p in plys if p.name not in
                ('splat_pruned.ply', 'scene_splat.ply',
                 'hydrant_pruned.ply', 'hydrant_full.ply')]
    if da3_plys:
        latest = da3_plys[-1]
        target = export_dir / output_name
        if latest != target:
            if target.exists():
                target.unlink()
            latest.rename(target)
        print(f'[recon] DA3 wrote → {target}')
    else:
        sys.stderr.write(
            f'[recon] DA3 reported success but no new PLY found in {export_dir}\n')
        return 4

    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('output_dir', type=Path,
                    help='Capture directory (must contain images/)')
    ap.add_argument('--output-name', default='scene_da3.ply',
                    help='Filename for the colored PLY in <output_dir>/exports/')
    args = ap.parse_args(argv)
    return run(args.output_dir, args.output_name)


if __name__ == '__main__':
    sys.exit(main())
