"""AI Brush (v0.2, exploratory): generate a detailed target for a sculpt with Hi3D, then paint it onto the sculpt
where you want it with Blender's own Scene Project brush.

View3D > Sidebar > AI Brush. Generation talks to aibrush_server.py: on this computer's GPU (started on first use
from AIBRUSH_PYTHON, port 18766), or on a remote NVIDIA machine through an SSH tunnel (AIBRUSH_SSH_HOST, its server
started there by hand). The brush part works on its own with any target mesh.
"""

bl_info = {
    "name": "AI Brush",
    "author": "Arvolve",
    "version": (0, 2, 0),
    "blender": (5, 2, 0),
    "location": "View3D > Sidebar > AI Brush",
    "description": "Hi3D detail as a target you paint onto your sculpt with the Scene Project brush",
    "category": "Sculpt",
}

import base64
import json
import math
import os
import socket
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

TARGETS = "AI Brush Targets"
BRUSH_ID = "brushes/essentials_brushes-mesh_sculpt.blend/Brush/Scene Project"
PROJECT = Path(os.environ.get("AIBRUSH_HOME", Path(__file__).resolve().parents[1]))  # the ai_brush folder
ENHANCE = PROJECT / "tools" / "aibrush_enhance_picture.py"
ARX_PY = Path(os.environ.get("AIBRUSH_TOOLS_PYTHON", "python3"))  # any Python with numpy, pillow and scipy
MAC_PY = Path(os.environ.get("AIBRUSH_PYTHON", PROJECT / "env" / "bin" / "python"))  # Python 3.12 + torch (aibrush_README.md)
SERVER = PROJECT / "server" / "aibrush_server.py"
SSH_HOST = os.environ.get("AIBRUSH_SSH_HOST", "gpu")  # SSH alias of the remote GPU machine
MAC_PORT = 18766  # the local server; 18765 is the local end of the SSH tunnel


# ---------- mesh io ----------

def mesh_to_ply(objs, depsgraph) -> bytes:
    """World-space triangles of the given objects as one binary PLY (the sculpt and its helpers as one mesh)."""
    verts, faces, base = [], [], 0
    for ob in objs:
        ev = ob.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3) @ np.array(ob.matrix_world.to_3x3()).T + np.array(ob.matrix_world.translation)
        t = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", t)
        verts.append(v.astype(np.float32))
        faces.append(t.reshape(-1, 3) + base)
        base += len(v)
        ev.to_mesh_clear()
    v, f = np.concatenate(verts), np.concatenate(faces)
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\n"
            f"property float z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
    rows = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    rows["n"], rows["i"] = 3, f
    return head + v.astype("<f4").tobytes() + rows.tobytes()


_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
              "float": "<f4", "double": "<f8", "int8": "i1", "uint8": "u1", "int32": "<i4", "uint32": "<u4",
              "float32": "<f4", "float64": "<f8"}


def ply_to_arrays(data: bytes):
    """Binary little-endian PLY with triangle faces -> (verts [N, 3], faces [M, 3])."""
    end = data.index(b"end_header") + len(b"end_header")
    end += 2 if data[end:end + 2] == b"\r\n" else 1
    lines = data[:end].decode("ascii", "replace").splitlines()
    elems, cur = [], None
    for ln in lines:
        p = ln.split()
        if p and p[0] == "element":
            cur = {"name": p[1], "count": int(p[2]), "props": []}
            elems.append(cur)
        elif p and p[0] == "property":
            cur["props"].append(p[1:])
    off, verts, faces = end, None, None
    for el in elems:
        if el["name"] == "vertex":
            dt = np.dtype([(pr[-1], _PLY_TYPES[pr[0]]) for pr in el["props"]])
            arr = np.frombuffer(data, dtype=dt, count=el["count"], offset=off)
            verts = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float32)
            off += dt.itemsize * el["count"]
        elif el["name"] == "face":
            _, ct, it, _ = el["props"][0]
            dt = np.dtype([("n", _PLY_TYPES[ct]), ("i", _PLY_TYPES[it], (3,))])  # triangles only
            arr = np.frombuffer(data, dtype=dt, count=el["count"], offset=off)
            faces = arr["i"].astype(np.int32)
            off += dt.itemsize * el["count"]
    return verts, faces


def arrays_to_object(name, verts, faces, collection):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(len(faces) * 3)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, len(faces) * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    return ob


# ---------- the picture ----------

def render_view(context, objs, size=1024) -> bytes:
    """Clay picture of the selection seen from the current viewport direction, framed whole, transparent ground."""
    scene, rv3d = context.scene, context.region_data
    rot = rv3d.view_matrix.to_3x3().inverted()  # view to world: the camera's orientation
    pts = [ob.matrix_world @ Vector(c) for ob in objs for c in ob.bound_box]
    center = sum(pts, Vector()) / len(pts)
    radius = max((p - center).length for p in pts)
    cam_data = bpy.data.cameras.new("aibrush_cam")
    cam = bpy.data.objects.new("aibrush_cam", cam_data)
    scene.collection.objects.link(cam)
    if rv3d.is_perspective:
        cam_data.lens = 50
        dist = radius / math.tan(cam_data.angle / 2) * 1.15
    else:
        cam_data.type, cam_data.ortho_scale, dist = "ORTHO", radius * 2.3, radius * 3
    cam.matrix_world = Matrix.Translation(center + rot @ Vector((0, 0, dist))) @ rot.to_4x4()
    r, sh = scene.render, scene.display.shading
    keep = (scene.camera, r.engine, r.film_transparent, r.resolution_x, r.resolution_y, r.resolution_percentage,
            r.filepath, r.image_settings.file_format, r.image_settings.color_mode, sh.light, sh.color_type,
            tuple(sh.single_color))
    hidden = [ob for ob in scene.objects if ob not in objs and not ob.hide_render]
    try:
        for ob in hidden:
            ob.hide_render = True
        scene.camera = cam
        r.engine, r.film_transparent = "BLENDER_WORKBENCH", True
        r.resolution_x = r.resolution_y = size
        r.resolution_percentage = 100
        sh.light, sh.color_type, sh.single_color = "STUDIO", "SINGLE", (0.72, 0.72, 0.72)
        r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"
        out = Path(tempfile.gettempdir()) / "aibrush_view.png"
        r.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        return out.read_bytes()
    finally:
        for ob in hidden:
            ob.hide_render = False
        (scene.camera, r.engine, r.film_transparent, r.resolution_x, r.resolution_y, r.resolution_percentage,
         r.filepath, r.image_settings.file_format, r.image_settings.color_mode, sh.light, sh.color_type,
         sh.single_color) = keep
        bpy.data.objects.remove(cam)
        bpy.data.cameras.remove(cam_data)


# ---------- the server ----------

REMOTE_PORT = 8765  # aibrush_server.py on the remote machine's loopback
_MAC_SERVER = None  # the server this Blender started locally


def _is_ours(hostport):
    try:
        with urllib.request.urlopen(f"http://{hostport}/health", timeout=3) as r:
            return "busy" in json.loads(r.read())
    except Exception:
        return False


def ensure_tunnel(hostport):
    """A local port forwarded to the remote machine's loopback over SSH; nothing opens on the remote side."""
    if _is_ours(hostport):
        return
    host, port = hostport.split(":")
    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex((host, int(port))) == 0:
            raise RuntimeError(f"port {port} on this computer is taken by another program: pick another in Server")
    subprocess.Popen(["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-L", f"{port}:127.0.0.1:{REMOTE_PORT}", SSH_HOST],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import time
    for _ in range(60):
        time.sleep(0.25)
        if _is_ours(hostport):
            return
    raise RuntimeError(f"no Hi3D server through the tunnel (is aibrush_server.py running on {SSH_HOST}?)")


def start_mac_server(hostport):
    """Hi3D on this computer's GPU: aibrush_server.py from AIBRUSH_PYTHON, kept running for the next targets."""
    global _MAC_SERVER
    if _is_ours(hostport):
        return
    if not MAC_PY.exists():
        raise RuntimeError(f"no Python environment at {MAC_PY}: set AIBRUSH_PYTHON (aibrush_README.md)")
    port = hostport.split(":")[1]
    log = Path(tempfile.gettempdir()) / "aibrush_server_local.log"
    _MAC_SERVER = subprocess.Popen([str(MAC_PY), str(SERVER), port], cwd=str(SERVER.parent),
                                   stdout=open(log, "ab"), stderr=subprocess.STDOUT)
    import time
    for _ in range(240):  # the models load in about 10 s
        time.sleep(0.5)
        if _is_ours(hostport):
            return
        if _MAC_SERVER.poll() is not None:
            raise RuntimeError(f"the local server stopped while starting: see {log}")
    raise RuntimeError(f"the local server did not answer in 2 minutes: see {log}")


def stop_mac_server():
    """Stop the local server (it holds about 15 GB while loaded), whoever started it."""
    global _MAC_SERVER
    try:
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{MAC_PORT}/shutdown", data=b"{}",
                                                      method="POST"), timeout=3)
    except Exception:
        pass
    if _MAC_SERVER is not None and _MAC_SERVER.poll() is None:
        _MAC_SERVER.terminate()
    _MAC_SERVER = None


def post_refine(hostport, payload, machine="REMOTE"):
    (start_mac_server if machine == "MAC" else ensure_tunnel)(hostport)
    req = urllib.request.Request(f"http://{hostport}/refine", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


# ---------- settings ----------

class AIBrushSettings(bpy.types.PropertyGroup):
    machine: bpy.props.EnumProperty(name="Where", items=[
        ("MAC", "This computer", "Hi3D on this computer's GPU (Apple or NVIDIA): started on first use"),
        ("REMOTE", "Remote GPU", "Hi3D on an NVIDIA machine through an SSH tunnel (AIBRUSH_SSH_HOST): its server must run")],
        default="MAC")
    picture: bpy.props.EnumProperty(name="Picture", items=[
        ("CLAY", "Clay view", "A clay render of what you are looking at"),
        ("ENHANCED", "AI-enhanced", "The clay view with sculpted detail added by the ArX image model (paid, about a cent)"),
        ("FILE", "Image file", "Your own picture of the same view (concept, paint-over)")], default="CLAY")
    picture_path: bpy.props.StringProperty(name="Image", subtype="FILE_PATH")
    subject: bpy.props.StringProperty(name="Subject", default="the sculpture")
    area: bpy.props.EnumProperty(name="Area", items=[
        ("WHOLE", "Whole", "Generate the whole selection"),
        ("REGION", "Around cursor", "Generate only around the 3D cursor: faster")], default="WHOLE")
    region_radius: bpy.props.FloatProperty(name="Radius", default=0.15, min=0.001, subtype="DISTANCE")
    resolution: bpy.props.EnumProperty(name="Detail", items=[
        ("512", "512", "One pass, fastest"), ("1024", "1024", "Two passes"), ("1536", "1536", "Three passes, slowest")],
        default="1024")
    sampler: bpy.props.EnumProperty(name="Sampler", items=[
        ("euler", "Fast", "Euler: one model run per step"), ("heun", "Release", "Heun: the release default, twice the runs")],
        default="euler")
    steps: bpy.props.IntProperty(name="Steps", default=25, min=4, max=50)
    server: bpy.props.StringProperty(name="Server", default="127.0.0.1:18765")  # local end of the SSH tunnel
    status: bpy.props.StringProperty(name="Status", default="")
    target: bpy.props.PointerProperty(name="Target", type=bpy.types.Object)
    hidden: bpy.props.StringProperty(default="[]")  # objects hidden while painting


# ---------- operators ----------

class AIBRUSH_OT_generate(bpy.types.Operator):
    bl_idname = "aibrush.generate"
    bl_label = "Generate Target"
    bl_description = "Send the selection and a picture of this view to Hi3D; the result comes back as the target"

    _timer = None

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == "MESH" and context.area.type == "VIEW_3D"

    def execute(self, context):
        st = context.scene.aibrush
        objs = [o for o in context.selected_objects if o.type == "MESH"] or [context.active_object]
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        ply = mesh_to_ply(objs, context.evaluated_depsgraph_get())
        if st.picture == "FILE":
            png = Path(bpy.path.abspath(st.picture_path)).read_bytes()
        else:
            png = render_view(context, objs)
            if st.picture == "ENHANCED":
                src = Path(tempfile.gettempdir()) / "aibrush_view.png"
                dst = Path(tempfile.gettempdir()) / "aibrush_view_enhanced.png"
                subprocess.run([str(ARX_PY), str(ENHANCE), str(src), str(dst), st.subject], check=True)
                png = dst.read_bytes()
        job = {"mode": "full", "resolution": int(st.resolution), "steps": st.steps, "sampler": st.sampler,
               "seed": 0, "view": [list(r) for r in context.region_data.view_matrix.to_3x3()]}
        if st.area == "REGION":
            job.update(mode="region", start=128 if st.resolution != "512" else 64,
                       region={"center": list(context.scene.cursor.location), "radius": st.region_radius})
        payload = {"mesh_ply": base64.b64encode(ply).decode(), "image_png": base64.b64encode(png).decode(), "job": job}
        self._name = objs[0].name
        self._result = {}

        machine = st.machine
        hostport = f"127.0.0.1:{MAC_PORT}" if machine == "MAC" else st.server

        def work():
            try:
                self._result = post_refine(hostport, payload, machine)
            except Exception as e:  # shown in the panel
                self._result = {"error": str(e)}
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        st.status = "Generating on this computer..." if machine == "MAC" else "Generating on the remote GPU..."
        self._timer = context.window_manager.event_timer_add(0.5, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER" or self._thread.is_alive():
            return {"PASS_THROUGH"}
        context.window_manager.event_timer_remove(self._timer)
        st = context.scene.aibrush
        if "error" in self._result:
            st.status = "Failed: " + self._result["error"][:200]
            self.report({"ERROR"}, st.status)
            return {"CANCELLED"}
        verts, faces = ply_to_arrays(base64.b64decode(self._result["world_ply"]))
        col = bpy.data.collections.get(TARGETS) or bpy.data.collections.new(TARGETS)
        if col.name not in context.scene.collection.children:
            context.scene.collection.children.link(col)
        ob = arrays_to_object(f"{self._name}_AI_Target", verts, faces, col)
        ob.hide_render, ob.display_type = True, "WIRE"
        st.target = ob
        info = self._result.get("info", {})
        st.status = f"Target ready: {len(faces):,} faces in {info.get('seconds', 0):.0f}s"
        return {"FINISHED"}


class AIBRUSH_OT_paint(bpy.types.Operator):
    bl_idname = "aibrush.paint"
    bl_label = "Paint with Target"
    bl_description = "Sculpt mode with the Scene Project brush: strokes pull your sculpt onto the target"

    @classmethod
    def poll(cls, context):
        st = context.scene.aibrush
        return context.active_object and context.active_object.type == "MESH" and st.target

    def execute(self, context):
        st, ob = context.scene.aibrush, context.active_object
        keep = {ob.name, st.target.name}
        hidden = []
        for o in context.view_layer.objects:  # the brush projects onto every visible mesh: show only the target
            if o.type == "MESH" and o.name not in keep and o.visible_get():
                o.hide_set(True)
                hidden.append(o.name)
        st.hidden = json.dumps(hidden)
        st.target.hide_set(False)
        st.target.hide_select = True
        st.target.display_type = "BOUNDS"  # out of the way; the brush still projects onto it (tested 20 Nov)
        if context.mode != "SCULPT":
            bpy.ops.object.mode_set(mode="SCULPT")
        bpy.ops.brush.asset_activate(asset_library_type="ESSENTIALS", relative_asset_identifier=BRUSH_ID)
        brush = context.tool_settings.sculpt.brush
        brush.project_ray_direction_type = "VIEW_NORMAL"
        brush.use_bidirectional = True
        brush.minimum_distance = 0.0  # the default keeps a 1 cm gap to the target (made for cloth on a body)
        brush.strength = 0.6
        st.status = "Painting: strokes pull the sculpt onto the target"
        return {"FINISHED"}


class AIBRUSH_OT_done(bpy.types.Operator):
    bl_idname = "aibrush.done"
    bl_label = "Done"
    bl_description = "Bring back the objects hidden while painting"

    def execute(self, context):
        st = context.scene.aibrush
        for name in json.loads(st.hidden or "[]"):
            o = context.view_layer.objects.get(name)
            if o:
                o.hide_set(False)
        st.hidden = "[]"
        st.status = "Done"
        return {"FINISHED"}


class AIBRUSH_OT_toggle(bpy.types.Operator):
    bl_idname = "aibrush.toggle_target"
    bl_label = "Show Target"
    bl_description = "Switch the target between solid and hidden-in-a-box to compare it with the sculpt"

    @classmethod
    def poll(cls, context):
        return context.scene.aibrush.target

    def execute(self, context):
        t = context.scene.aibrush.target
        t.display_type = "BOUNDS" if t.display_type == "SOLID" else "SOLID"
        return {"FINISHED"}


class AIBRUSH_OT_densify(bpy.types.Operator):
    bl_idname = "aibrush.densify"
    bl_label = "Remesh Finer"
    bl_description = "Voxel remesh the sculpt so it has the density to hold the target's detail (replaces its topology)"

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == "MESH"

    def execute(self, context):
        ob = context.active_object
        size = max(ob.dimensions)
        ob.data.remesh_voxel_size = size / 450
        mode = context.mode
        if mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.voxel_remesh()
        context.scene.aibrush.status = f"Remeshed: {len(ob.data.vertices):,} vertices"
        return {"FINISHED"}


class AIBRUSH_OT_stop(bpy.types.Operator):
    bl_idname = "aibrush.stop_server"
    bl_label = "Stop Hi3D"
    bl_description = "Stop Hi3D on this Mac and free the memory it holds (about 15 GB); the next target starts it again"

    def execute(self, context):
        stop_mac_server()
        context.scene.aibrush.status = "Hi3D stopped on this Mac"
        return {"FINISHED"}


class AIBRUSH_PT_panel(bpy.types.Panel):
    bl_label = "AI Brush"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "AI Brush"

    def draw(self, context):
        st, ob, lay = context.scene.aibrush, context.active_object, self.layout
        if ob and ob.type == "MESH":
            lay.label(text=f"{ob.name}: {len(ob.data.vertices):,} vertices", icon="MESH_DATA")
        box = lay.box()
        box.label(text="1  Generate", icon="SHADERFX")
        row = box.row(align=True)
        row.prop(st, "machine", expand=True)
        if st.machine == "REMOTE":
            box.prop(st, "server")
        box.prop(st, "picture", text="")
        if st.picture == "FILE":
            box.prop(st, "picture_path")
        if st.picture == "ENHANCED":
            box.prop(st, "subject")
        row = box.row(align=True)
        row.prop(st, "area", expand=True)
        if st.area == "REGION":
            box.prop(st, "region_radius")
        row = box.row(align=True)
        row.prop(st, "resolution", text="")
        row.prop(st, "sampler", text="")
        row.prop(st, "steps")
        row = box.row(align=True)
        row.operator("aibrush.generate", icon="PLAY")
        if st.machine == "MAC":
            row.operator("aibrush.stop_server", text="", icon="CANCEL")
        box = lay.box()
        box.label(text="2  Paint", icon="BRUSH_DATA")
        box.prop(st, "target", text="")
        row = box.row(align=True)
        row.operator("aibrush.paint", icon="SCULPTMODE_HLT")
        row.operator("aibrush.done", icon="CHECKMARK")
        row = box.row(align=True)
        row.operator("aibrush.toggle_target", icon="HIDE_OFF")
        row.operator("aibrush.densify", icon="MOD_REMESH")
        if st.status:
            lay.label(text=st.status)


CLASSES = (AIBrushSettings, AIBRUSH_OT_generate, AIBRUSH_OT_paint, AIBRUSH_OT_done, AIBRUSH_OT_toggle,
           AIBRUSH_OT_densify, AIBRUSH_OT_stop, AIBRUSH_PT_panel)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.aibrush = bpy.props.PointerProperty(type=AIBrushSettings)


def unregister():
    del bpy.types.Scene.aibrush
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
