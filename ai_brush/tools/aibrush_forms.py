"""aibrush_forms.py - how far each result moved from the blockout's forms, in millimetres (the rhino is 1 m long).

    python3 aibrush_forms.py <batch dir>

For every <job>/<job>_world.ply: distance from its vertices to the blockout surface (median, 90th, 99th
percentile), written into <job>/<job>_forms.json and printed. Region and zoom results are measured against the
blockout around their own area only.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def ply(path):
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    h = raw[:end].decode()
    nv = int(h.split("element vertex ")[1].split()[0])
    nprops = h.split("element vertex")[1].split("element face")[0].count("property")
    nf = int(h.split("element face ")[1].split()[0])
    v = np.frombuffer(raw, "<f4", nv * nprops, end).reshape(-1, nprops)[:, :3].astype(np.float64)
    f = np.frombuffer(raw, np.dtype([("n", "u1"), ("i", "<i4", (3,))]), nf, end + nv * nprops * 4)["i"]
    return v, f


def surface_points(v, f, n=600_000, seed=0):
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(f), n, p=area / area.sum())
    a, b = rng.random((2, n))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    t = tri[idx]
    return t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0])


B = Path(sys.argv[1])
bv, bf = ply(B / "inputs/blockout.ply")
tree = cKDTree(surface_points(bv, bf))
jobs = {j["name"]: j for p in B.glob("jobs*.json") for j in json.loads(p.read_text())["jobs"]}
for res in sorted(B.glob("*/*_world.ply")):
    name = res.parent.name
    v, _ = ply(res)
    job = jobs.get(name, {})
    if "region" in job:
        c, r = np.array(job["region"]["center"]), job["region"]["radius"]
        v = v[np.linalg.norm(v - c, axis=1) <= r * 0.9]  # leave the crop edge out
    d = tree.query(v[:: max(1, len(v) // 200_000)])[0] * 1000
    out = {"median_mm": round(float(np.median(d)), 2), "p90_mm": round(float(np.quantile(d, 0.9)), 2),
           "p99_mm": round(float(np.quantile(d, 0.99)), 2)}
    (res.parent / f"{name}_forms.json").write_text(json.dumps(out))
    print(f"{name:26s} median {out['median_mm']:6.2f} mm   p90 {out['p90_mm']:6.2f}   p99 {out['p99_mm']:6.2f}")
