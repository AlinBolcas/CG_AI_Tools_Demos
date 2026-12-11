"""aibrush_bl_prepare.py - build a test subject for Hi3D: the blockout mesh, the views and their clay pictures.

    Blender -b --factory-startup --python aibrush_bl_prepare.py -- <cage.obj> <concept.png> <out dir>

The cage (Artopo quads) subdivided twice is the blockout: the forms without the detail. The concept's camera is
found by matching silhouettes (yaw and height around the object), then three views are written:
  front (looking at the face), concept (the concept's own camera), side (profile).
For each view: <view>_clay.png (Workbench clay, transparent), and views.json with the world-to-camera rotation
Hi3D needs (its front looks down -Z with Y up, which is a Blender camera's own frame).
"""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
CAGE, CONCEPT, OUT = Path(argv[0]), Path(argv[1]), Path(argv[2])
OUT.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)

# ---------- blockout ----------
bpy.ops.wm.obj_import(filepath=str(CAGE), forward_axis="Y", up_axis="Z")  # the file holds Blender coordinates
ob = bpy.context.selected_objects[0]
ob.name = "blockout"
mod = ob.modifiers.new("subd", "SUBSURF")
mod.levels = mod.render_levels = 2
bpy.context.view_layer.objects.active = ob
bpy.ops.object.modifier_apply(modifier="subd")
bpy.ops.object.shade_smooth()
me = ob.data
me.calc_loop_triangles()
V = np.array([v.co[:] for v in me.vertices], dtype=np.float32)
T = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int32)


def write_ply(path, v, f):
    with open(path, "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\n"
                  f"property float y\nproperty float z\nelement face {len(f)}\n"
                  f"property list uchar int vertex_indices\nend_header\n").encode())
        fh.write(v.astype("<f4").tobytes())
        rows = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
        rows["n"], rows["i"] = 3, f
        fh.write(rows.tobytes())


write_ply(OUT / "blockout.ply", V, T)
lo, hi = V.min(0), V.max(0)
center = Vector(((lo + hi) / 2).tolist())
radius = float(np.linalg.norm(hi - lo)) / 2
print(f"[prepare] blockout {len(V)} verts, {len(T)} tris, size {hi - lo}")  # debug

# ---------- clay render setup ----------
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "SINGLE"
scene.display.shading.single_color = (0.72, 0.72, 0.72)
scene.display.shading.show_specular_highlight = True
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 50
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam


def place(yaw, pitch, dist_mult=3.2):
    """Camera on a sphere around the blockout; yaw 0 looks at its front (it faces -Y), pitch up from the ground."""
    y, p = math.radians(yaw), math.radians(pitch)
    d = radius * dist_mult
    loc = center + Vector((d * math.sin(y) * math.cos(p), -d * math.cos(y) * math.cos(p), d * math.sin(p)))
    cam.location = loc
    cam.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def render(path, size):
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def mask_of(path, from_alpha=True):
    img = bpy.data.images.load(str(path))
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1]
    bpy.data.images.remove(img)
    if from_alpha:
        return px[..., 3] > 0.5
    rgb = px[..., :3]
    border = np.concatenate([rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3), rgb[:, :8].reshape(-1, 3),
                             rgb[:, -8:].reshape(-1, 3)])
    bg = np.median(border, 0)
    sat = rgb.max(-1) - rgb.min(-1)
    m = (np.abs(rgb - bg).max(-1) > 0.035) | (sat > 0.045)  # neutral charcoal ground vs patinated bronze
    for _ in range(3):  # close small gaps
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    for _ in range(3):
        m = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    return m


def norm_crop(m, n=96):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.zeros((n, n), bool)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    s = max(y1 - y0, x1 - x0)
    box = np.zeros((s, s), bool)
    oy, ox = (s - (y1 - y0)) // 2, (s - (x1 - x0)) // 2
    box[oy:oy + y1 - y0, ox:ox + x1 - x0] = m[y0:y1, x0:x1]
    idx = (np.arange(n) * s / n).astype(int)
    return box[idx][:, idx]


# ---------- find the concept's camera ----------
concept_mask = mask_of(CONCEPT, from_alpha=False)
target = norm_crop(concept_mask)
tmp = OUT / "_sweep.png"
best = (-1, 0, 0)
for pitch in (6, 12, 18, 24):
    for yaw in range(-180, 180, 6):
        place(yaw, pitch)
        render(tmp, 160)
        iou = (norm_crop(mask_of(tmp)) & target).sum() / max(1, (norm_crop(mask_of(tmp)) | target).sum())
        if iou > best[0]:
            best = (float(iou), yaw, pitch)
for yaw in range(best[1] - 5, best[1] + 6):  # refine around the best
    for pitch in range(best[2] - 4, best[2] + 5, 2):
        place(yaw, pitch)
        render(tmp, 200)
        iou = (norm_crop(mask_of(tmp)) & target).sum() / max(1, (norm_crop(mask_of(tmp)) | target).sum())
        if iou > best[0]:
            best = (float(iou), yaw, pitch)
tmp.unlink(missing_ok=True)
print(f"[prepare] concept camera: yaw {best[1]}, pitch {best[2]}, silhouette IoU {best[0]:.3f}")  # debug

# The concept with its ground made transparent, so Hi3D frames the subject the way it was trained to.
img = bpy.data.images.load(str(CONCEPT))
w, h = img.size
px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
px[..., 3] = concept_mask[::-1].astype(np.float32)
cut = bpy.data.images.new("concept_cut", w, h, alpha=True)
cut.pixels[:] = px.ravel()
cut.filepath_raw = str(OUT / "concept_cut.png")
cut.file_format = "PNG"
cut.save()

# ---------- the views ----------
views = {"front": (0, 10), "concept": (best[1], best[2]), "side": (90, 6)}
info = {"blockout": "blockout.ply", "center": list(center), "radius": radius, "concept_iou": best[0], "views": {}}
for name, (yaw, pitch) in views.items():
    place(yaw, pitch)
    render(OUT / f"{name}_clay.png", 1024)
    R = cam.matrix_world.to_3x3().transposed()  # world -> camera: looks down -Z, Y up
    info["views"][name] = {"yaw": yaw, "pitch": pitch, "world_to_camera": [list(r) for r in R],
                           "location": list(cam.location), "rotation_euler": list(cam.rotation_euler),
                           "lens": cam_data.lens}
(OUT / "views.json").write_text(json.dumps(info, indent=2))
print("[prepare] done", OUT)  # debug
