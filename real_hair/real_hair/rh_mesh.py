"""Meshes as plain arrays.

A generated character has a million or more faces, split along every UV seam. Every step of the
add-on works on a thinned, welded copy made by a temporary modifier stack, so the original object
is never changed and the work stays fast.
"""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

LIMIT = 150000                     # faces in a working copy
MASK = "rh_hair"                   # face attribute: this face is hair (hair fused to the body)
KEEP = "rh_keep"                   # face attribute: part of the hair mesh that is not hair (a tie, a clip) and stays
HIDDEN = "rh_hidden"               # face attribute: this face is hidden while the groom shows
_images = {}


class Mesh:
    """World-space arrays: co (n, 3), tris (m, 3), col (n, 3) linear colour, and what follows from them."""

    def __init__(self, co, tris, col):
        self.co, self.tris, self.col = co, tris, col
        p0, p1, p2 = (co[tris[:, k]] for k in range(3))
        cr = np.cross(p1 - p0, p2 - p0)
        a2 = np.linalg.norm(cr, axis=1)
        self.area = a2 * 0.5
        self.normal = cr / (a2[:, None] + 1e-20)
        self.centre = (p0 + p1 + p2) / 3.0
        e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        self.edges = np.unique(e, axis=0)
        vn = np.zeros_like(co)
        for k in range(3):
            np.add.at(vn, tris[:, k], cr)
        self.vn = unit(vn)

    def outward(self, origin):
        """This mesh with its faces wound so their normals point away from the inside. For a closed
        mesh any origin works; for an open shell the origin must be a point the shell wraps around."""
        p0, p1, p2 = (self.co[self.tris[:, k]] - origin for k in range(3))
        if np.einsum('ij,ij->i', p0, np.cross(p1, p2)).sum() >= 0:
            return self
        return Mesh(self.co, self.tris[:, ::-1].copy(), self.col)

    def bvh(self, faces=None):
        """A BVH of all triangles, or of the ones listed (hit indices then count within that list)."""
        tris = self.tris if faces is None else self.tris[faces]
        return BVHTree.FromPolygons([Vector(v) for v in self.co], tris.tolist(), all_triangles=True)

    def smooth(self, values, iters):
        """Average a value per vertex with its neighbours, iters times."""
        a, b = self.edges[:, 0], self.edges[:, 1]
        deg = 1.0 + np.bincount(self.edges.ravel(), minlength=len(self.co))
        deg = deg.reshape((-1,) + (1,) * (values.ndim - 1))
        for _ in range(iters):
            acc = values.copy()
            np.add.at(acc, a, values[b])
            np.add.at(acc, b, values[a])
            values = acc / deg
        return values


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-20)


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, np.float64), 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def live(sockets, name):
    """The enabled socket of that name (nodes with a data type carry one socket per type)."""
    return next(s for s in sockets if s.name == name and s.enabled)


def part_group(attribute, keep):
    """Geometry nodes that keep only the faces carrying the attribute (keep), or delete them."""
    name = f"RH {'keep' if keep else 'delete'} {attribute}"
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    n, l = ng.nodes, ng.links
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    at = n.new("GeometryNodeInputNamedAttribute")
    at.data_type = 'BOOLEAN'
    at.inputs["Name"].default_value = attribute
    dl = n.new("GeometryNodeDeleteGeometry")
    dl.domain = 'FACE'
    sel = live(at.outputs, "Attribute")
    if keep:
        inv = n.new("FunctionNodeBooleanMath")
        inv.operation = 'NOT'
        l.new(sel, inv.inputs[0])
        sel = inv.outputs[0]
    l.new(gi.outputs[0], dl.inputs["Geometry"])
    l.new(sel, dl.inputs["Selection"])
    l.new(dl.outputs["Geometry"], go.inputs[0])
    for i, node in enumerate(n):
        node.location = (i * 200, 0)
    return ng


def get_mask(ob, name=MASK):
    """A set of faces marked on the object (by default the hair of a character it is fused to), or None."""
    a = ob.data.attributes.get(name)
    if a is None or a.domain != 'FACE':
        return None
    m = np.zeros(len(ob.data.polygons), bool)
    a.data.foreach_get("value", m)
    return m if m.any() else None


def set_mask(ob, mask, name=MASK):
    a = ob.data.attributes.get(name)
    if a is not None and (a.domain != 'FACE' or a.data_type != 'BOOLEAN'):
        ob.data.attributes.remove(a)
        a = None
    a = a or ob.data.attributes.new(name, 'BOOLEAN', 'FACE')
    a.data.foreach_set("value", np.asarray(mask, bool))


def near_faces(ob, mask, mesh, reach):
    """Per triangle of a working copy: does it lie within reach of the object's faces in mask."""
    M = np.array(ob.matrix_world)
    polys = [tuple(ob.data.polygons[i].vertices) for i in np.flatnonzero(mask)]
    used = sorted({v for p in polys for v in p})
    index = {v: k for k, v in enumerate(used)}
    co = np.array([ob.data.vertices[v].co for v in used]) @ M[:3, :3].T + M[:3, 3]
    bvh = BVHTree.FromPolygons([Vector(p) for p in co], [tuple(index[v] for v in p) for p in polys])
    return np.fromiter((bvh.find_nearest(Vector(c), reach)[0] is not None for c in mesh.centre), bool, len(mesh.centre))


def to_faces(ob, mesh, values):
    """Carry an answer per triangle of a working copy to the object's own faces: each face takes
    the answer of the working triangle nearest to its centre."""
    bvh = mesh.bvh()
    centre = np.empty(len(ob.data.polygons) * 3)
    ob.data.polygons.foreach_get("center", centre)
    M = np.array(ob.matrix_world)
    centre = centre.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    return np.fromiter((values[bvh.find_nearest(Vector(p))[2]] for p in centre), values.dtype, len(centre))


def albedo(ob):
    """The image that feeds Base Color in the first material that has one, or None."""
    def upstream(socket, depth=0):
        if socket is None or not socket.is_linked or depth > 6:
            return None
        node = socket.links[0].from_node
        if node.type == 'TEX_IMAGE':
            return node.image
        return next((i for i in (upstream(s, depth + 1) for s in node.inputs) if i is not None), None)
    for slot in ob.material_slots:
        tree = slot.material.node_tree if slot.material else None
        for node in (tree.nodes if tree else ()):
            if node.type == 'BSDF_PRINCIPLED':
                img = upstream(node.inputs.get("Base Color"))
                if img is not None:
                    return img
    return None


def image_array(img, max_size=2048):
    """Image pixels as (h, w, 3) linear colour, halved until no side is over max_size."""
    key = (img.name, tuple(img.size))
    if key not in _images:
        w, h = img.size
        px = np.empty(w * h * img.channels, np.float32)
        img.pixels.foreach_get(px)
        a = px.reshape(h, w, img.channels)[:, :, :3]
        if not (img.is_float or img.colorspace_settings.name.lower() in ("linear", "linear rec.709", "non-color")):
            a = srgb_to_linear(a).astype(np.float32)
        while max(a.shape[:2]) > max_size:
            hh, ww = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
            a = a[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2, 3).mean((1, 3))
        _images.clear()
        _images[key] = a
    return _images[key]


def sample(img, uv):
    """Bilinear sample of img (h, w, c) at uv (n, 2), wrapping."""
    h, w = img.shape[:2]
    x = (uv[:, 0] % 1.0) * w - 0.5
    y = (uv[:, 1] % 1.0) * h - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, x1, y0, y1 = x0 % w, (x0 + 1) % w, y0 % h, (y0 + 1) % h
    return (img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy


def _vertex_colours(me, ob, loop_vertex):
    """Linear colour per vertex: from the texture when the material has one, else from the colour attribute."""
    nv = len(me.vertices)
    img = albedo(ob)
    attr = me.color_attributes.active_color or (me.color_attributes[0] if len(me.color_attributes) else None)
    if img is not None and me.uv_layers.active is not None and img.size[0] > 0:
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        per_loop = sample(image_array(img), uv.reshape(-1, 2).astype(np.float64))
    elif attr is not None:
        c = np.empty(len(attr.data) * 4, np.float32)
        attr.data.foreach_get("color", c)
        c = c.reshape(-1, 4)[:, :3].astype(np.float64)
        if attr.domain == 'POINT':
            return c
        per_loop = c
    else:
        return np.full((nv, 3), 0.1)
    col = np.zeros((nv, 3))
    np.add.at(col, loop_vertex, per_loop)
    return col / np.maximum(np.bincount(loop_vertex, minlength=nv), 1)[:, None]


def read(ob, part=None, limit=LIMIT):
    """A thinned, welded working copy of a mesh object. part: None (all of it), 'HAIR' or 'BODY'
    (the faces with and without the hair mask)."""
    me = ob.data
    total = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", total)
    mask = get_mask(ob) if part else None
    if part and mask is None:
        raise ValueError("No hair is marked on this mesh yet. Use Find Hair first.")
    count = int((total - 2)[mask if part == 'HAIR' else ~mask].sum()) if part else int((total - 2).sum())
    tmp = bpy.data.objects.new("rh_working_copy", me)
    bpy.context.scene.collection.objects.link(tmp)
    tmp.matrix_world = ob.matrix_world
    try:
        if part:
            tmp.modifiers.new("part", 'NODES').node_group = part_group(MASK, keep=part == 'HAIR')
        weld = tmp.modifiers.new("weld", 'WELD')
        weld.merge_threshold = 1e-5 * max(max(ob.bound_box[6][k] - ob.bound_box[0][k] for k in range(3)), 1e-9)
        if count > limit:
            thin = tmp.modifiers.new("thin", 'DECIMATE')
            thin.ratio = limit / count
        ev = tmp.evaluated_get(bpy.context.evaluated_depsgraph_get())
        em = ev.to_mesh()
        em.calc_loop_triangles()
        co = np.empty(len(em.vertices) * 3, np.float64)
        em.vertices.foreach_get("co", co)
        M = np.array(ob.matrix_world)
        co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        tris = np.empty(len(em.loop_triangles) * 3, np.int64)
        em.loop_triangles.foreach_get("vertices", tris)
        loop_vertex = np.empty(len(em.loops), np.int64)
        em.loops.foreach_get("vertex_index", loop_vertex)
        col = _vertex_colours(em, ob, loop_vertex)
        ev.to_mesh_clear()
    finally:
        bpy.data.objects.remove(tmp)
    tris = tris.reshape(-1, 3)
    tris = tris[np.linalg.norm(np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]]), axis=1) > 0]
    return Mesh(co, tris, col)


def components(n, pairs):
    """Label the connected components of n nodes joined by (m, 2) pairs: each node gets the lowest
    node number of its component."""
    label = np.arange(n)
    pairs = np.asarray(pairs)
    while len(pairs):
        a, b = label[pairs[:, 0]], label[pairs[:, 1]]
        np.minimum.at(label, np.maximum(a, b), np.minimum(a, b))   # hang the higher root under the lower
        while (label[label] != label).any():                       # every node points straight at its root
            label = label[label]
        pairs = pairs[label[pairs[:, 0]] != label[pairs[:, 1]]]
    return label


def face_pairs(tris):
    """Pairs of triangles that share an edge, as an (m, 2) array."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(tris)), 3)
    key = e[:, 0] * (int(tris.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind='stable')
    key, owner = key[order], owner[order]
    same = key[1:] == key[:-1]
    return np.stack([owner[:-1][same], owner[1:][same]], 1)
