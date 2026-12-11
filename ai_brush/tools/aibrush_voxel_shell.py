"""aibrush_voxel_shell.py - the voxels Hi3D starts from, for pictures: the mesh turned to the picture's view and
voxelized on Hi3D's first grid exactly as the run does (same normalisation, same overlap test).

    python aibrush_voxel_shell.py <inputs dir> <view name> <grid> <out.npz>

Writes the voxel centres back in world space, the view rotation and the voxel size, for a Blender script to draw.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from aibrush_compat import coarse_voxelize  # noqa: E402


def read_ply(path):
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:end].decode()
    nv = int(head.split("element vertex ")[1].split()[0])
    nf = int(head.split("element face ")[1].split()[0])
    v = np.frombuffer(raw, "<f4", nv * 3, end).reshape(-1, 3)
    f = np.frombuffer(raw, np.dtype([("n", "u1"), ("i", "<i4", (3,))]), nf, end + nv * 12)["i"]
    return v.astype(np.float64), f.astype(np.int64)


inputs, view, grid, out = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
info = json.loads((inputs / "views.json").read_text())
R = np.array(info["views"][view]["world_to_camera"])
v, f = read_ply(inputs / info["blockout"])
vr = v @ R.T
eps, pad = 1e-6, 3  # MeshVoxelizer's defaults
lo, hi = vr.min(0) - eps, vr.max(0) + eps
center = (lo + hi) / 2
scale = (grid - pad * 2 - 2 * eps) / (hi - lo).max()
vox_space = (vr - center) * scale + grid / 2
enc = coarse_voxelize(torch.tensor(vox_space, dtype=torch.float32), torch.tensor(f, dtype=torch.int32), grid)[0]
c = torch.stack((enc & 2047, (enc >> 11) & 2047, (enc >> 22) & 2047), 1).numpy().astype(np.float64)
centers_rot = (c + 0.5 - grid / 2) / scale + center
centers_world = centers_rot @ R  # back from the view frame
np.savez(out, centers=centers_world.astype(np.float32), R=R, size=1.0 / scale)
print(f"[voxels] {len(c)} voxels at {grid}^3, voxel {1000 / scale:.1f} mm")  # debug
