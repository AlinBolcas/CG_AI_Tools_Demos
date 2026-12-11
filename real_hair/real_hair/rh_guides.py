"""Guide strands: from roots on the scalp, through the solid hair, to its tips.

Roots come first, spread evenly over the scalp. For each root:

  1. Find the surface of the solid hair straight above it.
  2. Follow the strand line over that surface both ways until the hair ends. That is the path of
     the lock this root belongs to.
  3. Find where the path starts growing. A path with one end on the scalp and the other hanging
     free grows from the scalp end (a ponytail, hair swept back). A path that hangs free at both
     ends, or lies on the scalp at both, grows from its highest point (a parting, a crown).
  4. The strand is the part of the path from the root away from that start.
     Parts of the solid that no strand came near then get strands too: the path through each bare
     place, rooted somewhere on the scalp it runs over. This fills locks the flow spreads away from.
  5. Give it its depth. Where a strand comes out of the scalp it is at the bottom of the hair. As it
     runs on, younger strands come out under it and it rises. So over the scalp a strand's height
     in the hair is its rank among the strands around it by distance travelled: the oldest lie on
     top. Once the hair leaves the head the order stays as it was. Roots near a parting end up on
     top, roots at the nape end up underneath, and the whole thickness of the solid is filled in
     layers, with no bare places where the flow fans out.

Under a hair tie or a clip (faces the artist marked as not hair) strands stay low, so they pass
through it instead of over it.
"""
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from . import rh_scalp
from .rh_mesh import unit

STEP = 0.03                        # walking step, in skull sizes (about 3 mm)
SPACING = 0.07                     # distance between the points of a guide, in skull sizes


def _per_face(mesh, values):
    return values[mesh.tris].mean(1)


def _thickness(hair, outer, hair_bvh, body_bvh, skull, normal):
    """Depth of the hair under each walkable face: to the scalp, to the body, to the inside wall of
    the solid, or half way through a free lock, whichever comes first."""
    S = skull.size
    thick = np.full(len(hair.tris), 0.1 * S)
    over = skull.over_roots(hair.centre)
    to_scalp = skull.height(hair.centre)
    for f in np.flatnonzero(outer):
        d = Vector(-normal[f])
        o = Vector(hair.centre[f]) + d * (1e-3 * S)
        best = to_scalp[f] if over[f] else np.inf
        hit = hair_bvh.ray_cast(o, d, 1.2 * S)
        if hit[0] is not None:
            best = min(best, hit[3] if not outer[hit[2]] else 0.5 * hit[3])
        hit = body_bvh.ray_cast(o, d, 1.2 * S)
        if hit[0] is not None and hit[1].dot(d) < 0:        # the body seen from outside, not from within
            best = min(best, hit[3])
        if np.isfinite(best):
            thick[f] = best
    return np.clip(thick, 0.01 * S, 0.8 * S)


def _walk(bvh, lines, start, heading, h, max_steps):
    """Follow the strand lines over the surface from start, keeping the heading. Returns points and faces."""
    loc, nr, face, _ = bvh.find_nearest(start)
    pts, faces, turns = [], [], []
    for _ in range(max_steps):
        d = lines[face]
        if d.dot(heading) < 0:
            d = -d
        d = d - nr * d.dot(nr)
        if d.length < 1e-9:
            break
        d.normalize()
        if d.dot(heading) < 0.5:                            # no sharp turns
            d = (d + heading).normalized()
        aim = loc + d * h
        loc2, nr2, face2, _ = bvh.find_nearest(aim)
        if loc2 is None:
            break
        off = aim - loc2
        off -= nr2 * off.dot(nr2)                           # a crease lifts the aim off the surface; an edge leaves it beside
        if (loc2 - loc).length < 0.3 * h or off.length > 0.4 * h:
            break                                           # the hair ends here
        heading = (loc2 - loc).normalized()
        loc, nr, face = loc2, nr2, face2
        pts.append(loc.copy())
        faces.append(face)
        turns.append(heading)
        if len(turns) > 8 and heading.dot(turns[-8]) < -0.3:
            del pts[-4:], faces[-4:]                        # went round the tip of a lock: stop at the tip
            break
    return pts, faces


def _smooth(P, iters):
    P = P.copy()
    for _ in range(iters):
        P[1:-1] = P[1:-1] * 0.5 + (P[:-2] + P[2:]) * 0.25
    return P


def _resample(P, C, spacing):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], int(np.clip(round(s[-1] / spacing), 6, 96)))
    return (np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1),
            np.stack([np.interp(t, s, C[:, k]) for k in range(3)], 1))


def trace(hair, body, skull, line_v, other, count, seed=0, swept=False):
    """A list of guides, each a dict with P (points, root first) and C (linear colour per point).
    line_v: the strand line per vertex (rh_flow.lines). other: per face, a part that is not hair."""
    rng = np.random.default_rng(seed)
    S = skull.size
    h = STEP * S
    hair_bvh, body_bvh = hair.bvh(), body.bvh()

    # walkable faces: the ones that look out into open space, not the ones lying against the body
    # or under the scalp (the inner wall of the solid)
    outer = ~skull.over_roots(hair.centre, reach=-0.02)
    for f in np.flatnonzero(outer):
        d = Vector(hair.normal[f])
        hit = body_bvh.ray_cast(Vector(hair.centre[f]) + d * (1e-3 * S), d, 0.03 * S)
        outer[f] = hit[0] is None or hit[1].dot(d) > 0
    walk_faces = np.flatnonzero(outer)
    walk_bvh = hair.bvh(walk_faces)

    normal_v = unit(hair.smooth(hair.vn, 5))                # offsets follow the broad shape, not every groove
    normal = unit(_per_face(hair, normal_v))
    thick = _per_face(hair, hair.smooth(_per_vertex(hair, _thickness(hair, outer, hair_bvh, body_bvh, skull, normal)), 4))
    rooted = skull.over_roots(hair.centre - normal * thick[:, None], reach=0.15)[walk_faces]   # the hair under this face lies on growing scalp
    ref = line_v[hair.tris[:, 0]]                           # average the three lines of a face without their signs
    line = unit(sum(line_v[hair.tris[:, k]] * np.sign(np.einsum('ij,ij->i', line_v[hair.tris[:, k]], ref) + 1e-12)[:, None]
                    for k in range(3)))
    lines = [Vector(v) for v in line[walk_faces]]
    colour = _per_face(hair, hair.col)[walk_faces]
    ceiling = np.where(other, 0.35, 1.0)[walk_faces]        # strands stay low under a tie, to pass through it
    normal, thick = normal[walk_faces], thick[walk_faces]

    def path_through(start):
        """The path of the lock that passes a point of the surface: points, faces, index of the point."""
        loc, nr, face, _ = walk_bvh.find_nearest(start)
        d0 = lines[face] - nr * lines[face].dot(nr)
        if d0.length < 1e-9:
            return None
        d0.normalize()
        fwd, fwd_f = _walk(walk_bvh, lines, loc, d0, h, 500)
        back, back_f = _walk(walk_bvh, lines, loc, -d0, h, 500)
        path = np.array([tuple(q) for q in reversed(back)] + [tuple(loc)] + [tuple(q) for q in fwd])
        return (path, np.array(list(reversed(back_f)) + [face] + fwd_f), len(back)) if len(path) >= 4 else None

    def downstream(path, faces, k, on):
        """Turn the path so that it runs away from where it starts growing. k: a point that stays on it."""
        cand = np.flatnonzero(on)
        if swept:
            src = cand[np.argmin(skull.to_unit(path[cand])[:, 1])]           # the most frontal point on the scalp
        elif on[0] != on[-1]:
            src = 0 if on[0] else len(path) - 1
        else:
            src = cand[np.argmax(path[cand, 2])]
        if src == k:
            src = k + (1 if rng.random() < 0.5 else -1)                      # a root right on the parting falls either way
        if src > k:
            path, faces, on, k = path[::-1], faces[::-1], on[::-1], len(path) - 1 - k
        return path, faces, k, on

    strands = []                                            # root, surface path, its faces, distance run, where it leaves the head
    kd = KDTree(len(walk_faces))
    for k, q in enumerate(hair.centre[walk_faces]):
        kd.insert(Vector(q), k)
    kd.balance()
    covered = np.zeros(len(walk_faces), bool)               # a strand passes near this face

    def add(root, X, F, on):
        if len(X) < 3:
            return
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
        free = int(np.argmin(on)) if not on.all() else len(on) - 1           # where the hair leaves the head
        strands.append((root, X, F, run, free))
        for q in X[::2]:
            for _, f, _ in kd.find_range(Vector(q), reach):
                covered[f] = True

    roots, out_dirs, spacing = rh_scalp.sample_roots(skull, count, rng)
    reach = 1.6 * spacing
    for root, out in zip(roots, out_dirs):
        # the outside of the hair above this root: the first surface the ray leaves through
        o, d, start = Vector(root), Vector(out), None
        for _ in range(4):
            loc, nr, _f, dist = hair_bvh.ray_cast(o, d, 0.9 * S)
            if loc is None:
                break
            if nr.dot(d) > 0:
                start = loc
                break
            o = loc + d * (1e-3 * S)
        found = path_through(start) if start is not None else None
        if found is None:
            continue
        path, faces, k = found
        on = rooted[faces]
        on[k] = True
        path, faces, k, on = downstream(path, faces, k, on)
        add(root, path[k:], faces[k:], on[k:])

    # Locks no root reached. Where the solid is wide and the flow spreads, the paths from the roots
    # leave parts of it bare. The path through each bare place gets a strand of its own, rooted
    # somewhere along the scalp that the path runs over before it gets there.
    extra = 0
    for f in rng.permutation(len(walk_faces)):
        if covered[f] or extra >= count // 2:
            continue
        covered[f] = True
        found = path_through(Vector(hair.centre[walk_faces[f]]))
        if found is None:
            continue
        path, faces, k = found
        on = rooted[faces]
        if not on.any():
            continue                                        # a part that never meets the scalp
        path, faces, k, on = downstream(path, faces, k, on)
        before = np.flatnonzero(on[:k + 1])
        if len(before) == 0:
            continue
        k = rng.choice(before)
        add(skull.under(path[k]), path[k:], faces[k:], on[k:])
        extra += 1

    # depth: over the scalp a strand's height in the hair is its rank among the strands around it by
    # distance travelled, so the oldest lie on top everywhere; once the hair leaves the head it holds
    rank = _rank(np.concatenate([X[:free + 1] for _, X, _, _, free in strands]),
                 np.concatenate([run[:free + 1] for _, _, _, run, free in strands]), 0.2 * S)
    guides, at = [], 0
    for root, X, F, run, free in strands:
        level = np.concatenate([rank[at:at + free + 1], np.full(len(X) - free - 1, rank[at + free])])
        at += free + 1
        level = np.convolve(np.pad(level, 3, mode='edge'), np.ones(7) / 7, 'valid')
        level[0] = 0.0
        level = np.minimum(level * rng.uniform(0.9, 1.0), ceiling[F])
        Q = X - normal[F] * (thick[F] * (1 - level))[:, None]
        P = _smooth(np.concatenate([root[None], Q]), 3)
        C = np.concatenate([colour[F[:1]], colour[F]])
        if np.linalg.norm(np.diff(P, axis=0), axis=1).sum() < 0.15 * S:
            continue                                                          # a stub reads as fuzz
        P, C = _resample(P, C, SPACING * S)
        guides.append(dict(P=P, C=C))
    return guides


def _rank(points, age, cell):
    """For each point: the share of the points around it that are younger (0 the youngest, 1 the
    oldest). "Around" is a cube of side cell; two grids half a cell apart are averaged so the
    answer does not jump at cube walls."""
    out = np.zeros(len(points))
    for shift in (0.0, 0.5):
        key = np.floor(points / cell + shift).astype(np.int64)
        key = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
        order = np.lexsort((age, key))
        _, first, count = np.unique(key[order], return_index=True, return_counts=True)
        place = np.arange(len(points)) - np.repeat(first, count)
        out[order] += 0.5 * np.where(np.repeat(count, count) > 1, place / np.maximum(np.repeat(count, count) - 1, 1), 0.5)
    return out


def _per_vertex(mesh, face_values):
    """Per vertex: the mean of the values of its faces."""
    acc = np.zeros(len(mesh.co))
    cnt = np.zeros(len(mesh.co))
    for k in range(3):
        np.add.at(acc, mesh.tris[:, k], face_values)
        np.add.at(cnt, mesh.tris[:, k], 1)
    return acc / np.maximum(cnt, 1)
