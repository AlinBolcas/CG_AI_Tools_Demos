"""The groom, set up as an artist would by hand: guide curves rooted on the scalp, and Blender's own
hair node groups (the Essentials asset library) as a modifier stack that fills between the guides
and styles the strands. Every step stays live in the saved file: comb the guides in Sculpt Mode or
change a modifier value, and the hair follows.

The node groups are appended from the Blender installation into the file, so the saved .blend
opens anywhere without the add-on.
"""
import os
import bpy
import numpy as np

ASSET_FILE = "procedural_hair_node_assets.blend"
STACK = (("Fill between guides", "Interpolate Hair Curves"),      # modifier name, Blender's node group
         ("Clumps", "Clump Hair Curves"),
         ("Curls", "Curl Hair Curves"),
         ("Waves", "Hair Curves Noise"),
         ("Flyaways", "Frizz Hair Curves"),
         ("Uneven ends", "Trim Hair Curves"),
         ("Strand thickness", "Set Hair Curve Profile"))
CLEAR = "Keep above scalp"

PRESETS = {
    'STRAIGHT': dict(clump=0.25, clump_shape=1.0, wave=0.0, wave_len=1.2, curl=0.0, curl_len=0.35, flyaway=0.02, length_var=0.15),
    'WAVY':     dict(clump=0.45, clump_shape=0.7, wave=0.09, wave_len=0.9, curl=0.0, curl_len=0.35, flyaway=0.03, length_var=0.2),
    'CURLY':    dict(clump=0.7, clump_shape=0.5, wave=0.0, wave_len=0.9, curl=0.06, curl_len=0.22, flyaway=0.04, length_var=0.22),
    'COILY':    dict(clump=0.75, clump_shape=0.4, wave=0.0, wave_len=0.9, curl=0.045, curl_len=0.09, flyaway=0.06, length_var=0.25),
}


def _groups():
    """Blender's hair node groups, appended once per file."""
    names = [g for _, g in STACK]
    missing = [g for g in names if bpy.data.node_groups.get(g) is None]
    if missing:
        path = os.path.join(bpy.utils.system_resource('DATAFILES'), "assets", "nodes", ASSET_FILE)
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.node_groups = [g for g in missing if g in src.node_groups]
    lost = [g for g in names if bpy.data.node_groups.get(g) is None]
    if lost:
        raise ValueError(f"Blender's hair node groups were not found: {', '.join(lost)}. They ship with Blender.")
    return {g: bpy.data.node_groups[g] for g in names}


def set_input(mod, name, value=None, attribute=None):
    """Set a geometry nodes modifier input by its label, to a value or to read from an attribute."""
    ident = next((it.identifier for it in mod.node_group.interface.items_tree
                  if it.item_type == 'SOCKET' and it.in_out == 'INPUT' and it.name == name), None)
    if ident is None:
        raise KeyError(f"{mod.node_group.name} has no input '{name}'")
    item = getattr(mod.properties.inputs, ident)
    if attribute is not None:
        item.type = 'ATTRIBUTE'
        item.attribute_name = attribute
    else:
        item.value = value


def style_values(s, size):
    """Modifier values from the panel's plain sliders. size: the skull size in scene units."""
    return {
        "Clumps": {"Factor": float(np.clip(s.clump, 0, 1)) * 0.75, "Shape": float(np.clip(0.5 * s.clump_shape, 0.05, 1.0)),
                   "Tip Spread": 0.04 * size, "Distance Falloff": 0.0},
        "Curls": {"Factor": 1.0 if s.curl > 0 else 0.0, "Radius": s.curl * size * 0.9,
                  "Frequency": 4.5 / max(s.curl_len, 0.02), "Curl Start": 0.04, "Random Offset": 0.7},
        # waves are a smooth noise read at the root and along the strand, so neighbours wave together
        "Waves": {"Factor": 1.0 if s.wave > 0 else 0.0, "Shape": 0.35, "Cumulative Offset": False,
                  "Scale": 0.12 / size, "Scale along Curve": 5.0 / max(s.wave_len, 0.05),
                  "Offset per Curve": 0.02, "Preserve Length": False},
        "Flyaways": {"Factor": 1.0 if s.flyaway > 0 else 0.0, "Distance": s.flyaway * size * 0.6, "Shape": 0.9},
        # cut strands shorter instead of scaling them: a scaled strand also shrinks its waves
        "Uneven ends": {"Scale Uniform": False, "Length Factor": 1.0, "Replace Length": False,
                        "Random Offset": s.length_var * 0.35, "Pin at Parameter": 0.0},
        # full width for most of the length, a third of it at the tip
        "Strand thickness": {"Radius": 0.0007 * size * s.strand_width, "Shape": 0.2, "Factor Min": 0.3, "Factor Max": 1.0},
    }


def apply_style(ob, s):
    """Write the panel's sliders into the stack. Cheap: nothing is traced again."""
    size, area = ob["rh_size"], ob["rh_root_area"]
    start = np.empty(len(ob.data.curves) + 1, np.int64)
    ob.data.curve_offset_data.foreach_get("value", start)
    pos = np.empty(len(ob.data.points) * 3, np.float32)
    ob.data.position_data.foreach_get("vector", pos)
    step = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos.reshape(-1, 3), axis=0), axis=1))])
    lengths = step[start[1:] - 1] - step[start[:-1]]
    wave = ob.data.attributes.get("rh_wave") or ob.data.attributes.new("rh_wave", 'FLOAT', 'CURVE')
    wave.data.foreach_set("value", (np.clip(lengths / (2.0 * size), 0.05, 1.0) * s.wave * size * 1.4).astype(np.float32))
    set_input(ob.modifiers["Fill between guides"], "Density", s.strand_count / area)
    for name, values in style_values(s, size).items():
        mod = ob.modifiers[name]
        for key, value in values.items():
            set_input(mod, key, value)
        if "Factor" in values:
            mod.show_viewport = mod.show_render = values["Factor"] > 0
    set_input(ob.modifiers["Waves"], "Distance", attribute="rh_wave")   # short hair gets small waves
    ob.update_tag(refresh={'DATA'})


def build(ob, scalp_ob, s, size, seed=0):
    """Put the groom stack on a curves object whose curves are the guides."""
    groups = _groups()
    for mod in list(ob.modifiers):
        ob.modifiers.remove(mod)
    for name, group in STACK:
        ob.modifiers.new(name, 'NODES').node_group = groups[group]
    me = scalp_ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(scalp_ob.matrix_world)
    co = co.reshape(-1, 3) @ M[:3, :3].T
    quads = np.empty(len(me.polygons) * 4, np.int64)
    me.polygons.foreach_get("vertices", quads)
    quads = quads.reshape(-1, 4)
    weight = np.empty(len(me.vertices), np.float32)
    me.attributes["rh_root"].data.foreach_get("value", weight)
    area = 0.5 * np.linalg.norm(np.cross(co[quads[:, 2]] - co[quads[:, 0]], co[quads[:, 3]] - co[quads[:, 1]]), axis=1)
    ob["rh_size"] = float(size)
    ob["rh_root_area"] = max(float((area * weight[quads].mean(1)).sum()), 1e-9)

    fill = ob.modifiers["Fill between guides"]
    set_input(fill, "Density Mask", attribute="rh_root")
    for key, value in (("Interpolation Guides", 1), ("Part by Mesh Islands", False), ("Follow Surface Normal", False),
                       ("Viewport Amount", 0.35), ("Seed", int(seed))):
        set_input(fill, key, value)
    for name in ("Clumps", "Curls", "Waves", "Flyaways", "Uneven ends"):
        set_input(ob.modifiers[name], "Seed", int(seed) + 7)
    # clumps and curls pick their own centres among the filled strands
    for name, distance in (("Clumps", 0.07), ("Curls", 0.04)):
        set_input(ob.modifiers[name], "Existing Guide Map", False)
        set_input(ob.modifiers[name], "Guide Distance", distance * size)
    clear = ob.modifiers.new(CLEAR, 'NODES')
    clear.node_group = _clearance_group()
    set_input(clear, "Scalp", scalp_ob)
    set_input(clear, "Centre", tuple(ob.matrix_world.inverted() @ scalp_ob.matrix_world.translation))
    set_input(clear, "Clearance", 0.01 * size)
    apply_style(ob, s)


def _clearance_group():
    """Geometry nodes that move strand points found under the scalp back onto it, so styling and
    hand combing never push hair into the head. A ray from the skull centre finds the scalp."""
    name = "RH keep above scalp"
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    for direction in ('INPUT', 'OUTPUT'):
        ng.interface.new_socket("Geometry", in_out=direction, socket_type='NodeSocketGeometry')
    ng.interface.new_socket("Scalp", in_out='INPUT', socket_type='NodeSocketObject')
    ng.interface.new_socket("Centre", in_out='INPUT', socket_type='NodeSocketVector')
    ng.interface.new_socket("Clearance", in_out='INPUT', socket_type='NodeSocketFloat')
    n, l = ng.nodes, ng.links
    src, dst = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    info = n.new("GeometryNodeObjectInfo")
    info.transform_space = 'RELATIVE'
    pos = n.new("GeometryNodeInputPosition")
    delta = n.new("ShaderNodeVectorMath")
    delta.operation = 'SUBTRACT'
    ray = n.new("GeometryNodeRaycast")
    ray.inputs["Ray Length"].default_value = 1e4
    dist = n.new("ShaderNodeVectorMath")
    dist.operation = 'LENGTH'
    limit = n.new("ShaderNodeMath")
    limit.operation = 'ADD'
    under = n.new("ShaderNodeMath")
    under.operation = 'LESS_THAN'
    both = n.new("FunctionNodeBooleanMath")
    both.operation = 'AND'
    out = n.new("ShaderNodeVectorMath")
    out.operation = 'NORMALIZE'
    lift = n.new("ShaderNodeVectorMath")
    lift.operation = 'SCALE'
    move = n.new("GeometryNodeSetPosition")
    l.new(src.outputs["Scalp"], info.inputs["Object"])
    l.new(pos.outputs[0], delta.inputs[0])
    l.new(src.outputs["Centre"], delta.inputs[1])
    l.new(info.outputs["Geometry"], ray.inputs["Target Geometry"])
    l.new(src.outputs["Centre"], ray.inputs["Source Position"])
    l.new(delta.outputs[0], ray.inputs["Ray Direction"])
    l.new(delta.outputs[0], dist.inputs[0])
    l.new(ray.outputs["Hit Distance"], limit.inputs[0])
    l.new(src.outputs["Clearance"], limit.inputs[1])
    l.new(dist.outputs["Value"], under.inputs[0])
    l.new(limit.outputs[0], under.inputs[1])
    l.new(under.outputs[0], both.inputs[0])
    l.new(ray.outputs["Is Hit"], both.inputs[1])
    l.new(delta.outputs[0], out.inputs[0])
    l.new(out.outputs[0], lift.inputs[0])
    l.new(src.outputs["Clearance"], lift.inputs["Scale"])
    l.new(src.outputs["Geometry"], move.inputs["Geometry"])
    l.new(both.outputs[0], move.inputs["Selection"])
    l.new(ray.outputs["Hit Position"], move.inputs["Position"])
    l.new(lift.outputs[0], move.inputs["Offset"])
    l.new(move.outputs["Geometry"], dst.inputs["Geometry"])
    for i, node in enumerate(n):
        node.location = (i % 5 * 220, -(i // 5) * 220)
    return ng
