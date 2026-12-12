"""The steps, in order: find the hair, fit the scalp, trace the guides, build the groom.

Two kinds of character come in. Hair as its own mesh on a whole head (head given): every face of
the hair object is hair, and the scalp is the head's own skin. Hair fused into the character's
mesh (no head given): the hair faces are found by colour and marked, and the scalp is rebuilt.
"""
import re
import time
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.kdtree import KDTree
from . import rh_mesh, rh_scalp, rh_flow, rh_guides, rh_groom, rh_look

HIDE = "Hide solid hair"
DEFAULTS = dict(                   # every setting the steps read; the panel shows the same values
    tolerance=3.0, hairline_front=0.35, hairline_nape=-0.75, flow='AUTO', grooves=1.0, streaks=1.0, smoothness=6,
    guide_count=2000, seed=0, even_light=0.5, root_shadow=0.7, strand_count=100000, strand_width=1.0, **rh_groom.PRESETS['STRAIGHT'])


def log(msg):
    print("[Real Hair]", msg)


def names(hair_ob):
    base = re.sub(r"_(GEO|PLY)$", "", hair_ob.name)[:40]
    return dict(groom=base + "_groom_CRV", scalp=base + "_scalp_GEO", collider=base + "_collider_GEO", coll=base + "_groom_COL",
                hair_mat=base + "_groom_MAT", scalp_mat=base + "_scalp_MAT")


def find_hair(ob, tolerance=3.0):
    """Mark the hair faces of a character whose hair is fused to it.

    1. The faces at the very top of the head give the hair colour, and the hair grows out from
       them over faces of a similar colour.
    2. Hair has more colours than its top (a shadowed back, lighter tips), so the colour is read
       again from the hair found so far and the hair grows again, twice. A large hair coloured
       region just past a gap joins in: the hair on the far side of a tie.
    3. Small islands of other colours inside the hair (painted shine, dark creases) are filled in.
    """
    whole = rh_mesh.read(ob)
    tris, pairs, area = whole.tris, rh_mesh.face_pairs(whole.tris), whole.area
    c = np.clip(rh_mesh.linear_to_srgb(whole.col)[tris].mean(1), 0, 1)
    # a colour space where painted light matters less than hue, and hue matters less in the dark
    total = c.sum(1, keepdims=True)
    f = np.concatenate([0.35 * np.log(c @ [0.3, 0.59, 0.11] + 0.03)[:, None], 15.0 * (c[:, :2] - total / 3) / (total + 1.0)], 1)

    def unlike(sample):
        """How far each face's colour is from the colours of a sample of faces, in spreads of the sample."""
        mu = np.median(f[sample], 0)
        d0 = np.linalg.norm(f[sample] - mu, axis=1)
        cov = np.cov(f[sample][d0 <= np.quantile(d0, 0.8)].T) + np.diag([0.082, 0.045, 0.045]) ** 2
        return np.sqrt(np.einsum('ij,jk,ik->i', f - mu, np.linalg.inv(cov), f - mu))

    def grown(ok, hair, jump=0):
        """The faces in ok that connect to the hair so far, and large regions of ok within jump faces of it."""
        label = rh_mesh.components(len(tris), pairs[ok[pairs[:, 0]] & ok[pairs[:, 1]]])
        hits = np.bincount(label[hair & ok], minlength=len(tris))
        out = ok & (hits[label] >= max(0.1 * hits.max(), 1))
        near = out.copy()
        for _ in range(jump):
            near[pairs[near[pairs[:, 0]] != near[pairs[:, 1]]].ravel()] = True
        size = np.bincount(label[ok], weights=area[ok], minlength=len(tris))
        touched = np.bincount(label[ok & near], minlength=len(tris)) > 0
        return out | (ok & touched[label] & (size[label] >= 0.1 * area[out].sum()))

    z = whole.centre[:, 2]
    top = (z > z.max() - 0.025 * np.ptp(z)) & (whole.normal[:, 2] > 0.3)
    if top.sum() < 10:
        top = z >= np.sort(z)[-min(40, len(z))]
    hair = grown(unlike(top) < tolerance, top)
    if not hair.any():
        raise ValueError("Could not find hair at the top of the character. Select the hair faces and use Use Selected Faces.")
    for _ in range(2):
        hair = grown(hair | (unlike(hair) < tolerance), hair, jump=12)
    rest = rh_mesh.components(len(tris), pairs[~hair[pairs[:, 0]] & ~hair[pairs[:, 1]]])
    island = np.bincount(rest[~hair], weights=area[~hair], minlength=len(tris))
    hair |= ~hair & (island[rest] < 0.02 * area[hair].sum())

    mask = rh_mesh.to_faces(ob, whole, hair)
    rh_mesh.set_mask(ob, mask)
    log(f"hair: {int(mask.sum())} of {len(mask)} faces")
    return mask


def _collection(scene, name):
    coll = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def _object(scene, name, data, coll):
    """A fresh object of that name, replacing the one from an earlier run."""
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old)
    ob = bpy.data.objects.new(name, data)
    _collection(scene, coll).objects.link(ob)
    return ob


def _scalp_object(scene, nm, skull, skin, root, tint):
    """The scalp as a mesh: the hair is attached to it, and it shades the skin between the roots."""
    V, F, weight, uv = rh_scalp.mesh_data(skull)
    me = bpy.data.meshes.new(nm["scalp"])
    me.from_pydata(V.tolist(), [], F.tolist())
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv[F.ravel()].astype(np.float32).ravel())
    me.attributes.new("rh_root", 'FLOAT', 'POINT').data.foreach_set("value", weight.astype(np.float32))
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ob = _object(scene, nm["scalp"], me, nm["coll"])
    ob.matrix_world = Matrix(skull.matrix.tolist())
    me.materials.append(rh_look.scalp_material(nm["scalp_mat"], skin, root, tint))
    return ob


def _collider_object(scene, nm, body, band):
    """A thin, hidden copy of the body, faces pointing outwards: what the styled strands are kept
    off. Searching the character's own million faces at every change of a slider would take a minute.
    Each vertex carries how near it is to an open edge (rh_edge: 1 on the edge, 0 from band away):
    past an open edge there is no body to be kept off, and towards it less and less."""
    me = bpy.data.meshes.new(nm["collider"])
    me.from_pydata(body.co.tolist(), [], body.tris.tolist())
    ob = _object(scene, nm["collider"], me, nm["coll"])
    thin = ob.modifiers.new("thin", 'DECIMATE')
    thin.ratio = min(1.0, 30000 / len(body.tris))
    ob.data = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    ob.data.name = nm["collider"]
    ob.modifiers.remove(thin)
    bpy.data.meshes.remove(me)
    me = ob.data
    used, ends, co = np.empty(len(me.loops), np.int64), np.empty(len(me.edges) * 2, np.int64), np.empty(len(me.vertices) * 3)
    me.loops.foreach_get("edge_index", used)
    me.edges.foreach_get("vertices", ends)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    rim = np.unique(ends.reshape(-1, 2)[np.bincount(used, minlength=len(me.edges)) == 1])    # an open edge has one face
    tree = KDTree(len(rim))
    for i in rim:
        tree.insert(co[i], i)
    tree.balance()
    edge = [max(0.0, 1 - tree.find(p)[2] / band) for p in co] if len(rim) else np.zeros(len(co))
    me.attributes.new("rh_edge", 'FLOAT', 'POINT').data.foreach_set("value", np.asarray(edge, np.float32))
    ob.hide_viewport = ob.hide_render = True
    return ob


def _curves_object(scene, nm, guides, scalp_ob, skull, s):
    """The guides as a hair curves object attached to the scalp."""
    sizes = [len(g["P"]) for g in guides]
    P = np.concatenate([g["P"] for g in guides])
    C = rh_look.even_light(np.concatenate([g["C"] for g in guides]), s.even_light)
    cu = bpy.data.hair_curves.new(nm["groom"])
    cu.add_curves(sizes)
    cu.position_data.foreach_set("vector", P.astype(np.float32).ravel())
    cu.attributes.new("hair_color", 'FLOAT_COLOR', 'POINT').data.foreach_set(
        "color", np.concatenate([C, np.ones((len(C), 1))], 1).astype(np.float32).ravel())
    cu.attributes.new("rh_body", 'FLOAT', 'POINT').data.foreach_set("value", np.concatenate([g["B"] for g in guides]).astype(np.float32))
    q = rh_mesh.unit(skull.to_unit(np.array([g["P"][0] for g in guides])))
    uv = 0.5 + 0.12 * q[:, :2] / np.maximum(1.0 + q[:, 2:3], 0.05)        # the scalp's own UV at each root
    cu.surface = scalp_ob
    cu.surface_uv_map = "UVMap"
    cu.attributes.new("surface_uv_coordinate", 'FLOAT2', 'CURVE').data.foreach_set("vector", uv.astype(np.float32).ravel())
    ob = _object(scene, nm["groom"], cu, nm["coll"])
    cu.materials.append(rh_look.hair_material(nm["hair_mat"]))
    return ob


def show_solid(hair_ob, show):
    """Show or hide the solid hair the groom was made from. It is never deleted, and what is not
    hair stays: the body the hair is fused to, a tie marked to be kept."""
    hidden = rh_mesh.get_mask(hair_ob, rh_mesh.HIDDEN)
    mod = hair_ob.modifiers.get(HIDE)
    if hidden is None or hidden.all():                      # all of it is hair: the object itself hides
        if mod is not None:
            hair_ob.modifiers.remove(mod)
        hair_ob.hide_render = not show
        if hair_ob.name in bpy.context.view_layer.objects:
            hair_ob.hide_set(not show)
        return
    mod = mod or hair_ob.modifiers.new(HIDE, 'NODES')
    mod.node_group = rh_mesh.part_group(rh_mesh.HIDDEN, keep=False)
    mod.show_viewport = mod.show_render = not show


def grow(scene, hair_ob, head_ob, s):
    """Everything from the solid hair to the finished groom. head_ob None: the hair is fused into hair_ob."""
    t = time.time()
    fused = head_ob is None
    if fused and rh_mesh.get_mask(hair_ob) is None:
        find_hair(hair_ob, s.tolerance)
    hair = rh_mesh.read(hair_ob, 'HAIR' if fused else None)
    body = rh_mesh.read(hair_ob, 'BODY') if fused else rh_mesh.read(head_ob)
    log(f"working copies: hair {len(hair.tris)} faces, body {len(body.tris)} faces ({time.time() - t:.1f}s)")
    skull = rh_scalp.fit(body, hair)
    hair, body = hair.outward(skull.c), body.outward(body.co.mean(0))      # generators do not agree on which way faces point
    rh_scalp.shape(skull, body, hair, s.hairline_front, s.hairline_nape)
    if skull.Z.sum() == 0:
        raise ValueError("No scalp was found under the hair. Check that the hair sits on the head, and the hairline sliders.")
    log(f"scalp: centre {np.round(skull.c, 3)}, radii {np.round(skull.r, 3)}, "
        f"{'the skin of the head' if skull.real else 'rebuilt under the hair'} ({time.time() - t:.1f}s)")
    keep = rh_mesh.get_mask(hair_ob, rh_mesh.KEEP)         # a tie or a clip in the hair mesh stays as it is
    other = rh_mesh.near_faces(hair_ob, keep, hair, 0.02 * skull.size) if keep is not None else np.zeros(len(hair.tris), bool)
    outer = rh_guides.outside(hair, body, skull)
    line, like = rh_flow.lines(hair, outer, s.grooves, s.streaks, s.smoothness)
    typical = np.median(hair.col[like > 0.6], 0)            # where the texture is not hair coloured (skin bled in at
    hair.col = typical + (hair.col - typical) * like[:, None]   # the hairline, a tie) strands take the typical colour
    guides = rh_guides.trace(hair, body, skull, outer, line, other, s.guide_count, s.seed, s.flow == 'SWEPT')
    if len(guides) < 10:
        raise ValueError("Too few guides could be traced. Check that the hair sits on the head, and the hairline sliders.")
    log(f"guides: {len(guides)} ({time.time() - t:.1f}s)")
    nm = names(hair_ob)
    skin = np.median(body.col[body.co[:, 2] > skull.c[2]], 0)
    root = 0.75 * np.median(np.array([g["C"][0] for g in guides]), 0)           # roots lie in each other's shadow
    scalp_ob = _scalp_object(scene, nm, skull, skin, root, s.root_shadow)
    ob = _curves_object(scene, nm, guides, scalp_ob, skull, s)
    body_ob = _collider_object(scene, nm, body, rh_groom.REACH * skull.size)
    for child in (scalp_ob, ob, body_ob):                   # the groom moves with the head
        world = child.matrix_world.copy()
        child.parent = head_ob or hair_ob
        child.matrix_world = world
    rh_groom.build(ob, scalp_ob, body_ob, s, skull.size, s.seed, fused)
    hidden = rh_mesh.get_mask(hair_ob) if fused else np.ones(len(hair_ob.data.polygons), bool)
    rh_mesh.set_mask(hair_ob, hidden & ~keep if keep is not None else hidden, rh_mesh.HIDDEN)
    show_solid(hair_ob, False)
    log(f"groom built ({time.time() - t:.1f}s)")
    return ob
