"""Guide strands: from roots on the scalp, through the solid hair, to its tips.

Roots come first, spread evenly over the scalp. For each root:

  1. Find the surface of the solid hair straight above it.
  2. Follow the strand line over the outside of the solid both ways until the lock ends: at the
     edge of the hair, where the lines turn across the path, or where the path would come back on
     itself (over a tip; on the scalp, round a hairpin). That is the path of the lock this root
     belongs to.
  3. Find where the path starts growing. A path with one end on the scalp and the other hanging
     free grows from the scalp end (a ponytail, hair swept back). A path that hangs free at both
     ends, or lies on the scalp at both, grows from its highest point (a parting, a crown).
  4. The strand is the part of the path from the root away from that start. Once it has left the
     head it moves away from it or falls; where it does neither it ends.
     Parts of the solid that few strands came near then get strands of their own, as many as
     their thickness calls for where the hair hangs free: the path through each such place,
     carried on to the head by the shortest way if its lines stop short of it (a lock that comes
     out from under other hair), and rooted on a patch of scalp around where it arrives. On its
     way to its lock such a strand runs under the hair it crosses. This fills the locks the flow
     spreads away from.
  5. Give it its depth. Where a strand comes out of the scalp it is at the bottom of the hair. As it
     runs on, younger strands come out under it and it rises. So over the scalp a strand's height
     in the hair is its rank among the strands around it by distance travelled: the oldest lie on
     top. Once the hair leaves the head the order stays as it was. Roots near a parting end up on
     top, roots at the nape end up underneath, and the whole thickness of the solid is filled in
     layers, with no bare places where the flow fans out. Depth changes slowly along a strand,
     however rough the inside of the solid is.

Under a hair tie or a clip (faces the artist marked as not hair) strands stay low, so they pass
through it instead of over it.
"""
import heapq
import math
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from . import rh_scalp
from .rh_mesh import unit

STEP = 0.03                        # walking step, in skull sizes (about 3 mm)
SPACING = 0.07                     # distance between the points of a guide, in skull sizes
FULL = 3                           # strands that pass near every part of the solid, at least
FILL = 0.5                         # a thick lock the roots miss is filled to this share of how densely strands run elsewhere
DIVE = 0.12                        # how fast a strand's depth in the hair may change along it
AWAY = 10                          # steps over which a strand that left the head must have moved away from it, or fallen
CROSSED = 5                        # steps a path may go on while the strand lines run across it
TIP = 8                            # steps within which a path that reverses has gone over the tip of a lock
HAIRPIN = (24, 2.0)                # steps, and the turn within the surface (radians) that makes a hairpin
BEND = (0.940, 0.342)              # the most a path turns in one step: cosine and sine of 20 degrees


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


def _walk(bvh, lines, flat, start, heading, h, max_steps):
    """Follow the strand lines over the surface from start, keeping the heading, to the end of the
    lock. flat: per face, the hair lies on the scalp there. Returns points and faces."""
    loc, nr, face, _ = bvh.find_nearest(start)
    pts, faces, turns, bends, crossed = [], [], [], [], 0
    for _ in range(max_steps):
        ahead = heading - nr * heading.dot(nr)
        if ahead.length < 1e-9:
            break
        ahead.normalize()
        d = lines[face]
        if d is None:                                       # a tie or a clip: the hair passes straight through
            d = ahead
        else:
            if d.dot(heading) < 0:
                d = -d
            d = d - nr * d.dot(nr)
            if d.length < 1e-9:
                break
            d.normalize()
        if d.dot(ahead) < 0.5:
            # The lines run across the path: a stray reading, or the end of this lock (its tip, the
            # hem, another lock lying over it). Go straight on; if it stays that way, stop where it began.
            crossed += 1
            if crossed > CROSSED:
                del pts[-CROSSED:], faces[-CROSSED:]
                break
            d = ahead
        else:
            crossed = 0
            if d.dot(ahead) < BEND[0]:                      # a strand bends, it does not fold
                d = (ahead * BEND[0] + (d - ahead * d.dot(ahead)).normalized() * BEND[1]).normalized()
        aim = loc + d * h
        loc2, nr2, face2, _ = bvh.find_nearest(aim)
        if loc2 is None:
            break
        off = aim - loc2
        off -= nr2 * off.dot(nr2)                           # a crease lifts the aim off the surface; an edge leaves it beside
        if (loc2 - loc).length < 0.3 * h or off.length > 0.4 * h:
            break                                           # the hair ends here
        step = (loc2 - loc).normalized()
        # the turn within the surface, where the hair lies on the scalp
        bends.append(math.atan2(nr2.dot(heading.cross(step)), heading.dot(step)) if flat[face2] else 0.0)
        heading, loc, nr, face = step, loc2, nr2, face2
        pts.append(loc.copy())
        faces.append(face)
        turns.append(heading)
        # A strand bends but does not come back on itself. Where the path does, this lock ends:
        # over its tip anywhere; and on the scalp, where hair lies flat, round a hairpin or after
        # half a turn in all (a lock that has left the head may bend any way: a ponytail does).
        if len(turns) > TIP and heading.dot(turns[-TIP]) < -0.3:
            del pts[-TIP // 2:], faces[-TIP // 2:]
            break
        if abs(sum(bends[-HAIRPIN[0]:])) > HAIRPIN[1]:
            del pts[-HAIRPIN[0] // 2:], faces[-HAIRPIN[0] // 2:]
            break
        if abs(sum(bends)) > math.pi:
            break
    return pts, faces


def _away(hair, faces, rooted):
    """Per walkable face: how far it is, along the outside of the hair, from the hair that lies on
    the scalp. The shortest way over the surface, found outward from the head. Also per vertex:
    that distance, and the next vertex on the way back to the head (-1 where the way ends)."""
    tris = hair.tris[faces]
    pairs = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    length = np.linalg.norm(hair.co[pairs[:, 0]] - hair.co[pairs[:, 1]], axis=1)
    beside = [[] for _ in hair.co]
    for (a, b), l in zip(pairs.tolist(), length.tolist()):
        beside[a].append((b, l))
        beside[b].append((a, l))
    far, back = np.full(len(hair.co), np.inf), np.full(len(hair.co), -1)
    far[np.unique(tris[rooted])] = 0.0
    heap = [(0.0, int(v)) for v in np.flatnonzero(far == 0)]
    while heap:
        d, v = heapq.heappop(heap)
        if d > far[v]:
            continue
        for w, l in beside[v]:
            if d + l < far[w]:
                far[w], back[w] = d + l, v
                heapq.heappush(heap, (d + l, w))
    return far[tris].mean(1), far, back


def _smooth(P, iters):
    P = P.copy()
    for _ in range(iters):
        P[1:-1] = P[1:-1] * 0.5 + (P[:-2] + P[2:]) * 0.25
    return P


def _box(values, width):
    """Moving average along a strand over width points (an odd number), the ends held."""
    pad = np.pad(values, [(width // 2, width // 2)] + [(0, 0)] * (values.ndim - 1), mode='edge')
    total = np.cumsum(np.concatenate([np.zeros_like(pad[:1]), pad]), axis=0)
    return (total[width:] - total[:-width]) / width


def _calm(depth, slope):
    """The deepest a strand can lie without diving or rising faster than slope per point, and
    without going deeper than depth anywhere. The solid's thickness jumps from place to place
    (its inner wall is rough); a strand that followed every jump would bulge in and out."""
    ramp = slope * np.arange(len(depth))
    depth = np.minimum.accumulate(depth - ramp) + ramp
    return (np.minimum.accumulate((depth + ramp)[::-1]) - ramp[::-1])[::-1]


def _resample(P, C, spacing):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], int(np.clip(round(s[-1] / spacing), 6, 96)))
    return (np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1),
            np.stack([np.interp(t, s, C[:, k]) for k in range(3)], 1))


def outside(hair, body, skull):
    """Per face of the hair: it is on the outside, where strands show and paths walk. Not the faces
    under the scalp, not the ones under the skin that look further in (the solid dips into the
    body), and not the ones that look at the body while the body looks back at them (the inner
    wall of the solid, the side of a lock that lies against the neck): a path there would follow
    the body's shape, not the hair's. Depth fills those sides in."""
    S, body_bvh = skull.size, body.bvh()
    outer = ~skull.over_roots(hair.centre, reach=-0.02)
    for f in np.flatnonzero(outer):
        c, d = Vector(hair.centre[f]), Vector(hair.normal[f])
        skin, out, _, _ = body_bvh.find_nearest(c)
        # (a body the hair was cut out of has no skin under it to be under: the scalp test above covers it)
        if skull.real and (c - skin).dot(out) < 0 and d.dot(out) < 0:
            outer[f] = False
            continue
        hit = body_bvh.ray_cast(c + d * (1e-3 * S), d, 0.6 * S)
        outer[f] = hit[0] is None or hit[1].dot(d) > -0.5
    return outer


def trace(hair, body, skull, outer, line_v, other, count, seed=0, swept=False):
    """A list of guides, each a dict with P (points, root first), C (linear colour per point) and
    B (1 where the point is near the body, for the step that keeps styled strands off it).
    outer: per face, the outside of the hair (outside). line_v: the strand line per vertex
    (rh_flow.lines). other: per face, a part that is not hair."""
    rng = np.random.default_rng(seed)
    S = skull.size
    h = STEP * S
    hair_bvh, body_bvh = hair.bvh(), body.bvh()

    walk_faces = np.flatnonzero(outer)
    walk_bvh = hair.bvh(walk_faces)

    normal_v = unit(hair.smooth(hair.vn, 5))                # offsets follow the broad shape, not every groove
    normal = unit(_per_face(hair, normal_v))
    thick = _per_face(hair, hair.smooth(_per_vertex(hair, _thickness(hair, outer, hair_bvh, body_bvh, skull, normal)), 4))
    rooted = skull.over_roots(hair.centre - normal * thick[:, None], reach=0.15)[walk_faces]   # the hair under this face lies on growing scalp
    away, far, back = _away(hair, walk_faces, rooted)
    ref = line_v[hair.tris[:, 0]]                           # average the three lines of a face without their signs
    line = unit(sum(line_v[hair.tris[:, k]] * np.sign(np.einsum('ij,ij->i', line_v[hair.tris[:, k]], ref) + 1e-12)[:, None]
                    for k in range(3)))
    lines = [None if o else Vector(v) for v, o in zip(line[walk_faces], other[walk_faces])]
    colour = _per_face(hair, hair.col)[walk_faces]
    ceiling = np.where(other, 0.35, 1.0)[walk_faces]        # strands stay low under a tie, to pass through it
    normal, thick = normal[walk_faces], thick[walk_faces]

    def path_through(start):
        """The path of the lock that passes a point of the surface: points, faces, index of the point."""
        loc, nr, face, _ = walk_bvh.find_nearest(start)
        if lines[face] is None:
            return None
        d0 = lines[face] - nr * lines[face].dot(nr)
        if d0.length < 1e-9:
            return None
        d0.normalize()
        fwd, fwd_f = _walk(walk_bvh, lines, rooted, loc, d0, h, 500)
        back, back_f = _walk(walk_bvh, lines, rooted, loc, -d0, h, 500)
        path = np.array([tuple(q) for q in reversed(back)] + [tuple(loc)] + [tuple(q) for q in fwd])
        return (path, np.array(list(reversed(back_f)) + [face] + fwd_f), len(back)) if len(path) >= 4 else None

    def home(path, faces, k):
        """A lock whose lines stop short of the head (they ran into a side of the hair that faces
        the body) is carried on to the hair on the scalp by the shortest way over the outside.
        Returns the longer path, its faces, k and where each point lies on the scalp; None for a
        part that is not joined to the head at all."""
        end = 0 if away[faces[0]] < away[faces[-1]] else -1
        if not np.isfinite(away[faces[end]]):
            return None
        v = min(hair.tris[walk_faces[faces[end]]], key=lambda v: far[v])
        way = [path[end]]
        while v >= 0:
            way.append(hair.co[v])
            v = back[v]
        way = np.array(way)
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))])
        at = np.append(np.arange(0, run[-1], h), run[-1])
        way = _smooth(np.stack([np.interp(at, run, way[:, i]) for i in range(3)], 1), 8)
        hits = [walk_bvh.find_nearest(Vector(q)) for q in way[1:]]
        X, F = np.array([tuple(hit[0]) for hit in hits]), np.array([hit[2] for hit in hits], int)
        if end == 0:
            path, faces, k = np.concatenate([X[::-1], path]), np.concatenate([F[::-1], faces]), k + len(X)
        else:
            path, faces = np.concatenate([path, X]), np.concatenate([faces, F])
        on = rooted[faces]
        on[end] = True
        return path, faces, k, on

    def downstream(path, faces, k, on):
        """The path from where it starts growing, running away from there. k: a point that stays on it."""
        cand = np.flatnonzero(on)
        if swept:
            src = cand[np.argmin(skull.to_unit(path[cand])[:, 1])]           # the most frontal point on the scalp
        elif on[0] != on[-1]:
            src = 0 if on[0] else len(path) - 1
        else:
            src = cand[np.argmax(path[cand, 2])]
        if src == k:                                                         # a root right on the parting falls either way
            src = k + (1 if k == 0 or (k < len(path) - 1 and rng.random() < 0.5) else -1)
        if src > k:
            path, faces, on, k, src = path[::-1], faces[::-1], on[::-1], len(path) - 1 - k, len(path) - 1 - src
        return path[src:], faces[src:], k - src, on[src:]

    strands = []                                            # root, surface path, its faces, distance run, where it leaves the head, how far off its course
    kd = KDTree(len(walk_faces))
    for k, q in enumerate(hair.centre[walk_faces]):
        kd.insert(Vector(q), k)
    kd.balance()
    passes = np.zeros(len(walk_faces), int)                 # how many strands pass near each face

    def add(root, X, F, on, lock=None, off=None):
        if len(X) < 3:
            return
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
        free = int(np.argmin(on)) if not on.all() else len(on) - 1           # where the hair leaves the head
        if len(X) > AWAY:
            # A strand that has left the head moves away from it, or falls (a ponytail swings back
            # against the head). Where it does neither, the path has turned along a hem or back up
            # another lock: that is its end.
            with np.errstate(invalid='ignore'):
                gain = (away[F[AWAY:]] - away[F[:-AWAY]]) / (run[AWAY:] - run[:-AWAY])
            falls = (X[AWAY:, 2] - X[:-AWAY, 2]) / (run[AWAY:] - run[:-AWAY]) < -0.3
            lost = np.flatnonzero((gain < 0.3) & ~falls & (away[F[:-AWAY]] > 0.3 * S))
            if len(lost):
                end = lost[0] + int(AWAY * np.clip(gain[lost[0]], 0, 1)) + 1
                if end < max(3, free + 1):
                    return                                  # it never got going
                X, F, run = X[:end], F[:end], run[:end]
        strands.append((root, X, F, run, free, None if off is None else off[:len(X)]))
        served = X if lock is None else lock[:len(X)]       # a strand moved over to its root counts where its lock runs
        passes[list({f for q in served[::2] for _, f, _ in kd.find_range(Vector(q), reach)})] += 1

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

    # Thin locks. Where the solid is wide and the flow spreads, few of the paths from the roots
    # arrive, or none. The solid shows hair there all the same, so each such place gets strands of
    # its own until enough pass near it: FULL at least, and where the hair hangs free and is thick,
    # FILL of what passes through free hair as thick that the roots do reach. Each is the path
    # through the place (carried home if it stops short of the head), rooted on the scalp the path
    # runs over.
    free = np.isfinite(away) & ~rooted
    reached = free & (passes >= FULL) & (thick > 0)
    full = np.where(free, np.maximum(FULL, FILL * thick * (np.median(passes[reached] / thick[reached]) if reached.any() else 0.0)), FULL)

    # Their roots are a second even spread over the scalp. A strand takes the free one nearest to
    # where its path starts, going outward over scalp that is combed the same way (never across a
    # parting): a thick lock draws from a patch of scalp, not from one line.
    spare = rh_scalp.sample_roots(skull, count, rng)[0]
    spare_kd, grown, used, patches = KDTree(len(spare)), KDTree(len(strands)), np.zeros(len(spare), bool), {}
    for tree, points in ((spare_kd, spare), (grown, [strand[0] for strand in strands])):
        for k, q in enumerate(points):
            tree.insert(Vector(q), k)
        tree.balance()
    comb = []                                               # which way the hair grown from the roots lies at each spare root
    for q in spare if strands else ():
        X = strands[grown.find(Vector(q))[1]][1]
        comb.append(Vector(X[min(len(X) - 1, 8)] - X[0]).normalized())

    def patch(start):
        """The spare roots around one of them, nearest first."""
        seen, heap = {start}, [(0.0, start)]
        while heap:
            d, i = heapq.heappop(heap)
            yield i
            for _, j, l in spare_kd.find_range(Vector(spare[i]), 2.2 * spacing):
                if j not in seen and comb[i].dot(comb[j]) > 0:
                    seen.add(j)
                    heapq.heappush(heap, (d + l, j))

    def fan(X, F, on):
        """The root of a thin lock's strand, and its path moved over to start above that root and
        run into its own course three times that move further down: root, points, faces, where
        they lie on the scalp, and how far each point is off the course (1 at the root, 0 on it)."""
        under = skull.under(X[0])
        start = spare_kd.find(Vector(under))[1]
        i = next((i for i in patches.setdefault(start, patch(start)) if not used[i]), None) if comb else None
        if i is None:
            return under, X, F, on, np.zeros(len(X))
        used[i] = True
        shift = spare[i] - under
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
        t = np.clip(run / max(min(3 * np.linalg.norm(shift), run[-1]), 1e-9), 0, 1)
        fade = 1 - t * t * (3 - 2 * t)
        X, F = X.copy(), F.copy()
        for j in np.flatnonzero(fade > 0):
            X[j], _, F[j], _ = walk_bvh.find_nearest(Vector(X[j] + shift * fade[j]))
        on = rooted[F]
        on[0] = True
        return spare[i], X, F, on, fade

    def thin(f):
        found = path_through(Vector(hair.centre[walk_faces[f]]))
        if found is None:
            return
        path, faces, k = found
        on, way = rooted[faces], 0                          # way: the points at the start that are its way home
        if not on.any():
            found = home(path, faces, k)
            if found is None:
                return                                      # a part that never meets the scalp
            way = len(found[0]) - len(path)
            path, faces, k, on = found
        way -= len(path)
        path, faces, k, on = downstream(path, faces, k, on)
        way += len(path)                                    # the points downstream dropped were at the home end
        before = np.flatnonzero(on[:k + 1])
        if len(before):
            k = rng.choice(before)
            root, X, F, on, off = fan(path[k:], faces[k:], on[k:])
            off[:max(way - k, 0)] = np.maximum(off[:max(way - k, 0)], 1e-3)   # on the way home it is off its course too
            add(root, X, F, on, path[k:], off)

    first, tried = len(strands), np.zeros(len(walk_faces), bool)
    for f in rng.permutation(len(walk_faces)):
        if passes[f] >= full[f] or tried[f] or len(strands) - first >= count:
            continue
        was = passes[f]
        thin(f)
        if passes[f] == was:                                # no strand reaches this place: leave it and what lies around it
            tried[[g for _, g, _ in kd.find_range(Vector(hair.centre[walk_faces[f]]), reach)]] = True

    # depth: over the scalp a strand's height in the hair is its rank among the strands around it by
    # distance travelled, so the oldest lie on top everywhere; once the hair leaves the head it holds
    rank = _rank(np.concatenate([X[:free + 1] for _, X, _, _, free, _ in strands]),
                 np.concatenate([run[:free + 1] for _, _, _, run, free, _ in strands]), 0.2 * S)
    guides, at = [], 0
    for root, X, F, run, free, off in strands:
        level = np.concatenate([rank[at:at + free + 1], np.full(len(X) - free - 1, rank[at + free])])
        at += free + 1
        level = _box(level, 7)
        level[0] = 0.0
        level = np.minimum(level * rng.uniform(0.9, 1.0), ceiling[F])
        if off is not None:
            level = level * (1 - off)                       # on its way to its lock a strand runs under the hair it crosses
        # a deep strand follows the broad shape: its way down from the surface is averaged along
        # it, or every groove it passes under would kink it
        Q = X - _box(normal[F] * _calm(thick[F] * (1 - level), DIVE * h)[:, None], 15)
        P = _smooth(np.concatenate([root[None], Q]), 3)
        if off is not None and off.any():
            # under the hair its way is hidden and need not follow the surface: it runs smoothly
            # from the root to where it comes out in its lock
            end = min(int(np.flatnonzero(off)[-1]) + 10, len(P))
            P[:end] = _smooth(P[:end], 24)
        C = np.concatenate([colour[F[:1]], colour[F]])
        if np.linalg.norm(np.diff(P, axis=0), axis=1).sum() < 0.15 * S:
            continue                                                          # a stub reads as fuzz
        P, C = _resample(P, C, SPACING * S)
        B = np.array([body_bvh.find_nearest(Vector(p), 0.4 * S)[0] is not None for p in P], float)
        guides.append(dict(P=P, C=C, B=B))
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
