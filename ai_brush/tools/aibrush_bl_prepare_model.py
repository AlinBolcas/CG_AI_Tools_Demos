"""aibrush_bl_prepare_model.py - a finished model (a Tripo or other generated asset, textured) as a Hi3D subject.

    Blender -b --factory-startup --python aibrush_bl_prepare_model.py -- <model.usdz|glb|obj|ply> <out dir>

The model is its own coarse mesh: its meshes joined, triangulated and written as model.ply (world coordinates).
The picture Hi3D reads detail from is the model's own textures rendered (Eevee, every PBR map the file carries):
for each view <view>_tex.png (textured, transparent ground) and <view>_clay.png (Workbench clay, to see the shape
alone), plus views.json with the world-to-camera rotation Hi3D needs (its front looks down -Z with Y up, a Blender
camera's own frame). Views: front (yaw 0: the model faces -Y), three_quarter, side, back, other_side.
"""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
SRC, OUT = Path(argv[0]), Path(argv[1])
OUT.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)

# ---------- the model ----------
ext = SRC.suffix.lower()
if ext in (".usdz", ".usd", ".usdc", ".usda"):
    bpy.ops.wm.usd_import(filepath=str(SRC))
elif ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(SRC))
elif ext == ".ply":  # a part cut by aibrush_crop_part.py: world coordinates already
    bpy.ops.wm.ply_import(filepath=str(SRC), forward_axis="Y", up_axis="Z")
else:
    bpy.ops.wm.obj_import(filepath=str(SRC))
meshes = [o for o in scene.objects if o.type == "MESH"]
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
ob = bpy.context.view_layer.objects.active
ob.name = "model"
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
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


write_ply(OUT / "model.ply", V, T)
lo, hi = V.min(0), V.max(0)
center = Vector(((lo + hi) / 2).tolist())
radius = float(np.linalg.norm(hi - lo)) / 2
print(f"[prepare] {SRC.name}: {len(V)} verts, {len(T)} tris, size {hi - lo}, "
      f"materials {[m.name for m in me.materials]}")  # debug
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "model.blend"))  # the textured model, for the comparison scene

# ---------- lights and camera ----------
world = scene.world or bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (0.42, 0.42, 0.42, 1.0)  # soft even fill
sun = bpy.data.objects.new("key", bpy.data.lights.new("key", "SUN"))
sun.data.energy = 3.0
sun.data.angle = math.radians(8)
sun.rotation_euler = (math.radians(50), 0, math.radians(-35))  # from above, front left
scene.collection.objects.link(sun)
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 50
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.resolution_x = scene.render.resolution_y = 1024
engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
EEVEE = next(e for e in engines if "EEVEE" in e)


def place(yaw, pitch, dist_mult=2.9):
    """Camera on a sphere around the model; yaw 0 looks at its front (it faces -Y), pitch up from the ground."""
    y, p = math.radians(yaw), math.radians(pitch)
    d = radius * dist_mult
    loc = center + Vector((d * math.sin(y) * math.cos(p), -d * math.cos(y) * math.cos(p), d * math.sin(p)))
    cam.location = loc
    cam.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def render(path, engine):
    scene.render.engine = engine
    if engine == "BLENDER_WORKBENCH":
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "SINGLE"
        scene.display.shading.single_color = (0.72, 0.72, 0.72)
    sun.hide_render = engine == "BLENDER_WORKBENCH"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


views = {"front": (0, 8), "three_quarter": (35, 12), "side": (90, 6), "back": (180, 8), "other_side": (-90, 6)}
info = {"model": "model.ply", "source": SRC.name, "center": list(center), "radius": radius,
        "verts": len(V), "tris": len(T), "views": {}}
for name, (yaw, pitch) in views.items():
    place(yaw, pitch)
    render(OUT / f"{name}_tex.png", EEVEE)
    render(OUT / f"{name}_clay.png", "BLENDER_WORKBENCH")
    R = cam.matrix_world.to_3x3().transposed()  # world -> camera: looks down -Z, Y up
    info["views"][name] = {"yaw": yaw, "pitch": pitch, "world_to_camera": [list(r) for r in R],
                           "location": list(cam.location), "rotation_euler": list(cam.rotation_euler),
                           "lens": cam_data.lens}
(OUT / "views.json").write_text(json.dumps(info, indent=2))
print("[prepare] done", OUT)  # debug
