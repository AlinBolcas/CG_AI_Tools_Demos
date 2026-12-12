"""Check the add-on end to end on a small head made here. No files needed.

  blender -b --factory-startup --python tests/rh_check.py

Builds a head and a solid cap of hair with painted streaks, once as two objects (the solid's
inner wall weaving over and under the skin) and once fused into one mesh, grows both through the
add-on's own buttons and checks what comes out. Then loads the example that ships with the add-on
and grows it. Prints
RH_CHECK PASSED or the first thing that failed.
"""
import os, sys, math
import bpy
import bmesh
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import real_hair
from real_hair.rh_build import names

rh_names = lambda hair: names(hair)["groom"]

HEAD, R, SHAPE = Vector((0.0, 0.0, 0.30)), 0.09, (0.9, 1.1, 1.0)
SKIN, HAIR = (0.55, 0.33, 0.25), (0.09, 0.045, 0.02)


def cap(u):
    """How thick the hair is in a direction from the centre of the head, in head radii: a cap over the top and the back."""
    t = min(max((u.z + 0.5 * u.y + 0.1) / 0.5, 0.0), 1.0)
    return 0.3 * t * t * (3 - 2 * t)


def streaks(u):
    """Hair colour with lighter lines running down from the crown."""
    return tuple(c * (1.0 + 0.5 * (math.sin(math.atan2(u.x, u.y) * 24) > 0.6)) for c in HAIR)


def make(name, radius, colour, faces=None, inner=None):
    """A head shaped mesh: each direction u of a sphere sits at radius(u) head radii and takes
    colour(u). faces: keep the faces whose corners all pass this test. inner: add a second layer
    at this radius, joined to the first along the open edge, so the kept faces close into a solid."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0)
    col = bm.verts.layers.float_color.new("Col")
    dirs = {v: v.co.normalized() for v in bm.verts}
    place = lambda u, r: HEAD + Vector((u.x * SHAPE[0], u.y * SHAPE[1], u.z * SHAPE[2])) * (R * r)
    if faces:
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if not all(faces(dirs[v]) for v in f.verts)], context='FACES')
        dirs = {v: u for v, u in dirs.items() if v.is_valid}
    if inner:
        twin = {v: (v if v.is_boundary else bm.verts.new(v.co)) for v in list(dirs)}
        for f in list(bm.faces):
            bm.faces.new([twin[v] for v in reversed(f.verts)])
        for v, w in twin.items():
            if w is not v:
                w.co, w[col] = place(dirs[v], inner(dirs[v])), (*colour(dirs[v]), 1.0)
    for v, u in dirs.items():
        v.co, v[col] = place(u, radius(u)), (*colour(u), 1.0)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def check(groom, body, label):
    assert groom is not None and groom.type == 'CURVES', f"{label}: no groom object"
    assert len(groom.data.curves) > 100, f"{label}: only {len(groom.data.curves)} guides"
    names = [m.name for m in groom.modifiers]
    for want in ("Fill between guides", "Clumps", "Strand thickness", "Keep above scalp", "Keep off body"):
        assert want in names, f"{label}: modifier {want} is missing"
    ev = groom.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert len(ev.curves) > 5000, f"{label}: only {len(ev.curves)} strands"
    P = np.empty(len(ev.points) * 3, np.float32)
    ev.position_data.foreach_get("vector", P)
    P = P.reshape(-1, 3)
    assert np.isfinite(P).all(), f"{label}: strand points are not finite"
    inside = np.linalg.norm((P - np.array(HEAD)) / (np.array(SHAPE) * R), axis=1) < 0.9
    assert inside.mean() < 0.01, f"{label}: {inside.mean():.1%} of the strand points are inside the head"
    tips = np.empty(len(groom.data.points) * 3, np.float32)
    groom.data.position_data.foreach_get("vector", tips)
    assert np.ptp(tips.reshape(-1, 3)[:, 2]) > 0.5 * R, f"{label}: the guides do not run down the head"
    assert groom.data.materials and groom.data.materials[0].node_tree.nodes.get("Principled Hair BSDF"), f"{label}: no hair shader"
    print(f"[rh_check] {label}: {len(groom.data.curves)} guides, {len(ev.curves)} strands in the viewport")


def main():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    real_hair.register()
    rh = bpy.context.scene.real_hair
    head = make("head_GEO", lambda u: 1.0, lambda u: SKIN)
    # the hair as a closed solid over the top and the back; its inner wall weaves just over and under the skin
    hair = make("hair_GEO", lambda u: 1.0 + cap(u), streaks, faces=lambda u: cap(u) > 0,
                inner=lambda u: 1.0 + 0.02 * math.sin(9 * u.x) * math.sin(9 * u.z))
    rh.hair, rh.head = hair, head
    assert bpy.ops.real_hair.grow() == {'FINISHED'}, "separate hair: Grow Hair did not finish"
    check(bpy.data.objects.get("hair_groom_CRV"), head, "separate hair")
    rh.clump = 0.6                                          # a style slider reaches the modifier
    assert bpy.data.objects["hair_groom_CRV"].modifiers["Clumps"].show_viewport, "the Clump slider did not reach its modifier"
    rh.show_solid = True
    assert not hair.hide_render, "Show solid hair did not bring the solid back"

    bust = make("fusedBust_GEO", lambda u: 1.0 + cap(u), lambda u: streaks(u) if cap(u) > 0 else SKIN)
    rh.hair, rh.head = bust, None
    assert bpy.ops.real_hair.find_hair() == {'FINISHED'}, "fused hair: Find Hair did not finish"
    assert bpy.ops.real_hair.grow() == {'FINISHED'}, "fused hair: Grow Hair did not finish"
    check(bpy.data.objects.get("fusedBust_groom_CRV"), bust, "fused hair")

    for ob in list(bpy.data.objects):                       # the example that ships with the add-on
        bpy.data.objects.remove(ob)
    assert bpy.ops.real_hair.example() == {'FINISHED'}, "Load Example did not finish"
    assert rh.hair is not None and rh.head is not None, "Load Example did not pick the hair and the head"
    assert bpy.ops.real_hair.grow() == {'FINISHED'}, "example: Grow Hair did not finish"
    groom = bpy.data.objects.get(rh_names(rh.hair))
    assert groom is not None and len(groom.data.curves) > 1000, "example: too few guides"
    print(f"[rh_check] example: {len(groom.data.curves)} guides")
    real_hair.unregister()
    print("RH_CHECK PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"RH_CHECK FAILED: {e}")
        sys.exit(1)
