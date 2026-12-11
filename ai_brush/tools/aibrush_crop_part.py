"""aibrush_crop_part.py - one part of a subject as its own Hi3D input (the zoom mode): the mesh seen inside a box
of the view's picture, front to back, so the whole voxel grid is spent on that part.

    python3 aibrush_crop_part.py <batch dir> <view> <x0> <y0> <x1> <y1> <name>

The box is in the view's 1024 px picture. A sphere around one surface point cut a figure's head in half (22 Nov);
the box keeps every face whose centre falls inside it, whatever its depth. Writes inputs/part_<name>.ply and
inputs/part_<name>.json (box, faces). Render the part's own pictures with aibrush_bl_prepare_model.py.
"""

import json
import sys
from pathlib import Path

import numpy as np


def read_ply(path):
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    head = data[:end].decode()
    nv = int(head.split("element vertex ")[1].split()[0])
    nf = int(head.split("element face ")[1].split()[0])
    v = np.frombuffer(data, "<f4", nv * 3, end).reshape(-1, 3)
    rows = np.frombuffer(data, [("n", "u1"), ("i", "<i4", (3,))], nf, end + nv * 12)
    return v.astype(np.float64), rows["i"].astype(np.int64)


def write_ply(path, v, f):
    with open(path, "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\n"
                  f"property float y\nproperty float z\nelement face {len(f)}\n"
                  f"property list uchar int vertex_indices\nend_header\n").encode())
        fh.write(v.astype("<f4").tobytes())
        rows = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
        rows["n"], rows["i"] = 3, f
        fh.write(rows.tobytes())


def project(p, view, size=1024):
    """World points -> pixel x, y and depth in the view's picture (36 mm sensor, square)."""
    c = (p - np.asarray(view["location"])) @ np.asarray(view["world_to_camera"]).T  # camera looks down -Z
    k = view["lens"] / 36.0 * size
    return size / 2 + k * c[:, 0] / -c[:, 2], size / 2 - k * c[:, 1] / -c[:, 2], -c[:, 2]


def main():
    batch, view_name = Path(sys.argv[1]), sys.argv[2]
    x0, y0, x1, y1 = (float(a) for a in sys.argv[3:7])
    name = sys.argv[7]
    info = json.loads((batch / "inputs" / "views.json").read_text())
    view = info["views"][view_name]
    v, f = read_ply(batch / "inputs" / info.get("model", "model.ply"))
    x, y, d = project(v[f].mean(1), view)
    keep = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (d > 0)
    if not keep.any():
        raise SystemExit(f"[crop] nothing inside the box {x0, y0, x1, y1}")
    used = np.unique(f[keep])
    remap = np.full(len(v), -1)
    remap[used] = np.arange(len(used))
    write_ply(batch / "inputs" / f"part_{name}.ply", v[used], remap[f[keep]])
    meta = {"view": view_name, "box": [x0, y0, x1, y1], "faces": int(keep.sum()),
            "centre": v[used].mean(0).tolist()}
    (batch / "inputs" / f"part_{name}.json").write_text(json.dumps(meta, indent=1))
    print(f"[crop] {name}: {int(keep.sum()):,} faces inside {x0, y0, x1, y1}")  # debug


if __name__ == "__main__":
    main()
