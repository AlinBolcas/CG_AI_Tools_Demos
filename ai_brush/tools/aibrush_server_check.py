"""aibrush_server_check.py - the live path end to end, without Blender: the server (a remote GPU through the tunnel, or
started on this Mac), health, one refine, the result compared with the same job run as a batch.

    python3 aibrush_server_check.py <batch dir> [mac] [job]

The job (default t1_512_euler) is one already run as a batch in <batch dir>: its mesh, picture and settings go to
the server and the answer is compared with its result. On the Mac the server is stopped after. Uses the add-on's
own server and request code, so a pass here means Generate Target will reach the server.
"""

import base64
import json
import sys
import time
import types
import urllib.request
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.modules["bpy"] = types.ModuleType("bpy")  # the add-on's network helpers do not need Blender
mu = types.ModuleType("mathutils")
mu.Matrix = mu.Vector = object
sys.modules["mathutils"] = mu
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "addon"))
B = Path(sys.argv[1])
MACHINE = "MAC" if len(sys.argv) > 2 and sys.argv[2] == "mac" else "REMOTE"
JOB = sys.argv[3] if len(sys.argv) > 3 else "t1_512_euler"


def ply_v(data):
    end = data.index(b"end_header\n") + len(b"end_header\n")
    h = data[:end].decode()
    nv = int(h.split("element vertex ")[1].split()[0])
    nprops = h.split("element vertex")[1].split("element face")[0].count("property")
    return np.frombuffer(data, "<f4", nv * nprops, end).reshape(-1, nprops)[:, :3]


src = Path(__file__).resolve().parent.parent / "addon" / "aibrush_addon.py"
code = src.read_text().split("# ---------- settings ----------")[0]  # helpers only, no Blender classes
ns = {}
exec(compile(code.replace("import bpy\n", "").replace("from mathutils import Matrix, Vector\n", ""), str(src), "exec"), ns)
HP = f"127.0.0.1:{ns['MAC_PORT']}" if MACHINE == "MAC" else "127.0.0.1:18765"
t = time.time()
(ns["start_mac_server"] if MACHINE == "MAC" else ns["ensure_tunnel"])(HP)
up = round(time.time() - t, 1)
print(f"[check] server up in {up}s")
with urllib.request.urlopen(f"http://{HP}/health", timeout=10) as r:
    print("[check] health", json.loads(r.read()))
spec = json.loads((B / JOB / f"{JOB}.json").read_text())["job"]
job = {k: v for k, v in spec.items() if k not in ("name", "mesh", "image")}
payload = {"mesh_ply": base64.b64encode((B / spec["mesh"]).read_bytes()).decode(),
           "image_png": base64.b64encode((B / spec["image"]).read_bytes()).decode(), "job": job}
t = time.time()
res = ns["post_refine"](HP, payload, MACHINE)
took = time.time() - t
if "error" in res:
    raise SystemExit(f"[check] server error: {res['error']}")
got = ply_v(base64.b64decode(res["world_ply"]))
ref = ply_v((B / JOB / f"{JOB}_world.ply").read_bytes())
d = cKDTree(ref).query(got[::7])[0] * 1000
if MACHINE == "MAC":
    ns["stop_mac_server"]()
out = {"machine": MACHINE, "job": JOB, "server_up_s": up, "round_trip_s": round(took, 1), "server_s": res["info"]["seconds"], "median_mm_from_batch": round(float(np.median(d)), 3),
       "p99_mm_from_batch": round(float(np.quantile(d, 0.99)), 3), "faces": res["info"]["faces"]}
(B / f"server_check{'_mac' if MACHINE == 'MAC' else ''}.json").write_text(json.dumps(out, indent=1))
print("[check]", out)
