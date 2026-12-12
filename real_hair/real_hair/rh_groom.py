"""The groom, set up as an artist would by hand: guide curves rooted on the scalp, and Blender's own
hair node groups (the Essentials asset library) as a modifier stack that fills between the guides
and styles the strands. Every step stays live in the saved file: comb the guides in Sculpt Mode or
change a modifier value, and the hair follows.

Two small node groups of our own close the stack: they keep the styled strands above the scalp and
off the body. The node groups are appended from the Blender installation into the file, so the
saved .blend opens anywhere without the add-on.
"""
import os
import bpy
import numpy as np
from .rh_mesh import live

ASSET_FILE = "procedural_hair_node_assets.blend"
REACH = 0.3                        # of the skull: how deep in the body a point is still moved out, and how far from an open edge that fades in
STACK = (("Fill between guides", "Interpolate Hair Curves"),      # modifier name, Blender's node group
         ("Clumps", "Clump Hair Curves"),
         ("Curls", "Curl Hair Curves"),
         ("Waves", "Hair Curves Noise"),
         ("Flyaways", "Frizz Hair Curves"),
         ("Uneven ends", "Trim Hair Curves"),
         ("Strand thickness", "Set Hair Curve Profile"))
CLEAR, OFF = "Keep above scalp", "Keep off body"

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


def build(ob, scalp_ob, body_ob, s, size, seed=0, opening=False):
    """Put the groom stack on a curves object whose curves are the guides. body_ob: the thin copy
    of the body that strands are kept off. opening: the hair was part of the body, which is open
    under it."""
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
    centre = tuple(ob.matrix_world.inverted() @ scalp_ob.matrix_world.translation)
    for name, group, values in (
            (CLEAR, _scalp_group(), (("Scalp", scalp_ob), ("Centre", centre), ("Clearance", 0.01 * size))),
            # where the hair was cut out of the body, the head is an opening and is left to the scalp
            (OFF, _body_group(), (("Body", body_ob), ("Clearance", 0.012 * size), ("Reach", REACH * size),
                                  ("Centre", centre), ("Head", 1.5 * size if opening else 0.0)))):
        mod = ob.modifiers.new(name, 'NODES')
        mod.node_group = group
        for key, value in values:
            set_input(mod, key, value)
    apply_style(ob, s)


def _group(name, inputs):
    """A new geometry node group: Geometry in and out, plus the named inputs. Returns it with its
    nodes, its links and its input and output nodes."""
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    for direction in ('INPUT', 'OUTPUT'):
        ng.interface.new_socket("Geometry", in_out=direction, socket_type='NodeSocketGeometry')
    for label, kind in inputs:
        ng.interface.new_socket(label, in_out='INPUT', socket_type='NodeSocket' + kind)
    return ng, ng.nodes, ng.links, ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")


def _op(nodes, kind, operation):
    node = nodes.new({'V': "ShaderNodeVectorMath", 'M': "ShaderNodeMath", 'B': "FunctionNodeBooleanMath"}[kind])
    node.operation = operation
    return node


def _lay_out(nodes):
    for i, node in enumerate(nodes):
        node.location = (i % 5 * 220, -(i // 5) * 220)


def _scalp_group():
    """Geometry nodes that move strand points found under the scalp back onto it, so styling and
    hand combing never push hair into the head. A ray from the skull centre finds the scalp."""
    name = "RH keep above scalp"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng, n, l, src, dst = _group(name, (("Scalp", "Object"), ("Centre", "Vector"), ("Clearance", "Float")))
    info = n.new("GeometryNodeObjectInfo")
    info.transform_space = 'RELATIVE'
    pos = n.new("GeometryNodeInputPosition")
    delta = _op(n, 'V', 'SUBTRACT')                         # from the centre to the point
    ray = n.new("GeometryNodeRaycast")
    ray.inputs["Ray Length"].default_value = 1e4
    dist, limit, under = _op(n, 'V', 'LENGTH'), _op(n, 'M', 'ADD'), _op(n, 'M', 'LESS_THAN')
    both, out, lift = _op(n, 'B', 'AND'), _op(n, 'V', 'NORMALIZE'), _op(n, 'V', 'SCALE')
    move = n.new("GeometryNodeSetPosition")
    for a, b in ((src.outputs["Scalp"], info.inputs["Object"]),
                 (pos.outputs[0], delta.inputs[0]), (src.outputs["Centre"], delta.inputs[1]),
                 (info.outputs["Geometry"], ray.inputs["Target Geometry"]), (src.outputs["Centre"], ray.inputs["Source Position"]),
                 (delta.outputs[0], ray.inputs["Ray Direction"]), (delta.outputs[0], dist.inputs[0]),
                 (ray.outputs["Hit Distance"], limit.inputs[0]), (src.outputs["Clearance"], limit.inputs[1]),
                 (dist.outputs["Value"], under.inputs[0]), (limit.outputs[0], under.inputs[1]),   # nearer the centre than the scalp
                 (under.outputs[0], both.inputs[0]), (ray.outputs["Is Hit"], both.inputs[1]),
                 (delta.outputs[0], out.inputs[0]), (out.outputs[0], lift.inputs[0]), (src.outputs["Clearance"], lift.inputs["Scale"]),
                 (src.outputs["Geometry"], move.inputs["Geometry"]), (both.outputs[0], move.inputs["Selection"]),
                 (ray.outputs["Hit Position"], move.inputs["Position"]), (lift.outputs[0], move.inputs["Offset"]),
                 (move.outputs["Geometry"], dst.inputs["Geometry"])):
        l.new(a, b)
    _lay_out(n)
    return ng


def _body_group():
    """Geometry nodes that move strand points found inside the body, or nearer to it than the
    clearance, out along the normal of the nearest surface: hair lying on the neck, the shoulders
    and the chest stays on them through styling and combing. The search is the costly part, so it
    only runs for points whose guide passes near the body (the rh_body attribute) and that are
    further than Head from the centre of the head. Points deeper than Reach are not a shallow dip
    and stay where they are. So do points whose nearest surface is an open edge of the body
    (rh_edge: the rim left where fused hair was cut out of it): they are past the body, not in it.
    Towards such an edge the move fades out, so no strand is moved at one point and left at the next."""
    name = "RH keep off body"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng, n, l, src, dst = _group(name, (("Body", "Object"), ("Clearance", "Float"), ("Reach", "Float"),
                                       ("Centre", "Vector"), ("Head", "Float")))
    info = n.new("GeometryNodeObjectInfo")
    info.transform_space = 'RELATIVE'
    pos, normal = n.new("GeometryNodeInputPosition"), n.new("GeometryNodeInputNormal")
    near, edge = n.new("GeometryNodeInputNamedAttribute"), n.new("GeometryNodeInputNamedAttribute")
    near.inputs["Name"].default_value, edge.inputs["Name"].default_value = "rh_body", "rh_edge"
    far, away, both = _op(n, 'V', 'DISTANCE'), _op(n, 'M', 'GREATER_THAN'), _op(n, 'M', 'MULTIPLY')
    at, way, rim = (n.new("GeometryNodeSampleNearestSurface") for _ in range(3))
    at.data_type = way.data_type = 'FLOAT_VECTOR'           # the nearest point of the body, its normal, and whether it is an open edge
    out, rel = _op(n, 'V', 'NORMALIZE'), _op(n, 'V', 'SUBTRACT')
    height = _op(n, 'V', 'DOT_PRODUCT')                     # of the point above the surface: negative inside
    low, deep, shallow, inland = _op(n, 'M', 'LESS_THAN'), _op(n, 'M', 'ADD'), _op(n, 'M', 'GREATER_THAN'), _op(n, 'M', 'SUBTRACT')
    shallow.inputs[1].default_value, inland.inputs[0].default_value = 0.0, 1.0    # inland: 0 on an open edge, 1 well away from it
    lift, if_low, if_shallow, if_inland = _op(n, 'M', 'SUBTRACT'), *(_op(n, 'M', 'MULTIPLY') for _ in range(3))
    push = _op(n, 'V', 'SCALE')
    move = n.new("GeometryNodeSetPosition")
    for a, b in ((src.outputs["Body"], info.inputs["Object"]),
                 # which points to look at: cheap
                 (pos.outputs[0], far.inputs[0]), (src.outputs["Centre"], far.inputs[1]),
                 (far.outputs["Value"], away.inputs[0]), (src.outputs["Head"], away.inputs[1]),
                 (live(near.outputs, "Attribute"), both.inputs[0]), (away.outputs[0], both.inputs[1]),
                 # how far to move them: the search
                 (info.outputs["Geometry"], at.inputs["Mesh"]), (pos.outputs[0], live(at.inputs, "Value")),
                 (info.outputs["Geometry"], way.inputs["Mesh"]), (normal.outputs[0], live(way.inputs, "Value")),
                 (info.outputs["Geometry"], rim.inputs["Mesh"]), (live(edge.outputs, "Attribute"), live(rim.inputs, "Value")),
                 (live(rim.outputs, "Value"), inland.inputs[1]),
                 (live(way.outputs, "Value"), out.inputs[0]),
                 (pos.outputs[0], rel.inputs[0]), (live(at.outputs, "Value"), rel.inputs[1]),
                 (rel.outputs[0], height.inputs[0]), (out.outputs[0], height.inputs[1]),
                 (height.outputs["Value"], low.inputs[0]), (src.outputs["Clearance"], low.inputs[1]),
                 (height.outputs["Value"], deep.inputs[0]), (src.outputs["Reach"], deep.inputs[1]), (deep.outputs[0], shallow.inputs[0]),
                 (src.outputs["Clearance"], lift.inputs[0]), (height.outputs["Value"], lift.inputs[1]),
                 (lift.outputs[0], if_low.inputs[0]), (low.outputs[0], if_low.inputs[1]),
                 (if_low.outputs[0], if_shallow.inputs[0]), (shallow.outputs[0], if_shallow.inputs[1]),
                 (if_shallow.outputs[0], if_inland.inputs[0]), (inland.outputs[0], if_inland.inputs[1]),
                 (out.outputs[0], push.inputs[0]), (if_inland.outputs[0], push.inputs["Scale"]),
                 (src.outputs["Geometry"], move.inputs["Geometry"]), (both.outputs[0], move.inputs["Selection"]),
                 (push.outputs[0], move.inputs["Offset"]), (move.outputs["Geometry"], dst.inputs["Geometry"])):
        l.new(a, b)
    _lay_out(n)
    return ng
