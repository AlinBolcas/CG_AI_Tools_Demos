"""The scalp: where the hair roots.

The skull is an ellipsoid fitted to what the character shows: the skin of the head, the hair that
must stay outside it, and human proportions where nothing is visible. Around its centre the scalp
is a grid of directions (azimuth by elevation). Rays from the centre fill two values per direction:

  R  how far out the scalp is, in skull radii;
  Z  whether hair roots there.

Two kinds of character are read the same way. When the head is whole under the hair (a separate
hair mesh on a bald head), the scalp is the skin itself, wherever hair starts at it: the solid's
inner wall may lie just over the skin or dip under it. When the hair is fused to the head the ray
leaves through the hair with nothing under it, so the scalp is the ellipsoid deep under the hair,
rising to meet the skin at the hairline.

Skull frame: X to the character's left, Y backwards, Z up. Azimuth 0 is the face.
"""
import math
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

NA, NE = 256, 128                  # grid cells: azimuth by elevation
UP = np.array([0.0, 0.0, 1.0])


def grid_angles():
    az = -math.pi + (np.arange(NA) + 0.5) * 2 * math.pi / NA
    el = -math.pi / 2 + (np.arange(NE) + 0.5) * math.pi / NE
    return np.meshgrid(az, el)                              # (NE, NA) each


def directions(az, el):
    """Unit directions in the skull frame."""
    ce = np.cos(el)
    return np.stack([ce * np.sin(az), -ce * np.cos(az), np.sin(el)], -1)


def _bilinear(G, az, el):
    fa = (np.asarray(az) + math.pi) / (2 * math.pi) * NA - 0.5
    fe = np.clip((np.asarray(el) + math.pi / 2) / math.pi * NE - 0.5, 0, NE - 1.0001)
    a0 = np.floor(fa).astype(int)
    e0 = np.floor(fe).astype(int)
    ta, te = fa - a0, fe - e0
    a0 %= NA
    a1, e1 = (a0 + 1) % NA, np.minimum(e0 + 1, NE - 1)
    return (G[e0, a0] * (1 - ta) + G[e0, a1] * ta) * (1 - te) + (G[e1, a0] * (1 - ta) + G[e1, a1] * ta) * te


def _blur(G, iters):
    """3 by 3 box blur on the grid, wrapping in azimuth."""
    for _ in range(iters):
        P = np.concatenate([G[:1], G, G[-1:]])
        G = sum(np.roll(P[1 + de:NE + 1 + de], da, axis=1) for de in (-1, 0, 1) for da in (-1, 0, 1)) / 9.0
    return G


class Skull:
    def __init__(self, centre, radii, axes):
        self.c = np.asarray(centre, float)
        self.r = np.asarray(radii, float)
        self.A = np.asarray(axes, float)                    # columns: X, Y, Z of the skull in world space
        self.R = np.ones((NE, NA))
        self.Z = np.zeros((NE, NA))
        self.real = False                                   # the scalp is the character's own skin

    @property
    def size(self):
        return float(self.r.mean())

    @property
    def matrix(self):
        M = np.eye(4)
        M[:3, :3] = self.A * self.r[None, :]
        M[:3, 3] = self.c
        return M

    def to_unit(self, p):
        return ((np.asarray(p) - self.c) @ self.A) / self.r

    def from_unit(self, u):
        return (np.asarray(u) * self.r) @ self.A.T + self.c

    def _read(self, p):
        u = self.to_unit(p)
        n = np.linalg.norm(u, axis=-1) + 1e-12
        az = np.arctan2(u[..., 0], -u[..., 1])
        el = np.arcsin(np.clip(u[..., 2] / n, -1, 1))
        return u, n, az, el

    def height(self, p):
        """How far each point is above the scalp, in world units along the ray from the centre."""
        u, n, az, el = self._read(p)
        return np.linalg.norm(np.asarray(p) - self.c, axis=-1) * (1 - _bilinear(self.R, az, el) / n)

    def under(self, p):
        """The point of the scalp straight under p, towards the centre."""
        u, n, az, el = self._read(p)
        return self.from_unit(u * np.asarray(_bilinear(self.R, az, el) / n)[..., None])

    def over_roots(self, p, reach=0.6):
        """True where a point is over the part of the scalp that grows hair, within reach skull radii of it."""
        u, n, az, el = self._read(p)
        return (_bilinear(self.Z, az, el) > 0.5) & (n < _bilinear(self.R, az, el) + reach)


def hairline(az, front, nape):
    """Lowest elevation hair roots at: the front value at the face, the nape value at the back, a
    little lower at the sides where the hair runs down in front of and behind the ear."""
    w = (1 + np.cos(az)) * 0.5
    return w * front + (1 - w) * nape - 0.3 * np.sin(az) ** 2


def _slices(pts, lo, hi, n):
    """Horizontal radius of a point cloud per height slice."""
    edges = np.linspace(hi, lo, n + 1)
    r = np.full(n, np.nan)
    for i in range(n):
        q = pts[(pts[:, 2] <= edges[i]) & (pts[:, 2] > edges[i + 1])][:, :2]
        if len(q) >= 8:
            r[i] = np.quantile(np.linalg.norm(q - np.median(q, 0), axis=1), 0.8)
    return (edges[:-1] + edges[1:]) * 0.5, r


def _neck(skin, hair, top, height):
    """Height of the neck: the narrowest slice of skin below the face. A bust cut at the neck or a
    helmet of hair shows none, and the width of the hair stands in."""
    z, r = _slices(skin, top - 0.55 * height, top, 110)
    ok = ~np.isnan(r)
    if ok.sum() > 5:
        idx = np.arange(len(r))
        rs = np.convolve(np.pad(np.interp(idx, idx[ok], r[ok]), 2, mode='edge'), np.ones(5) / 5, 'valid')
        first = int(np.argmax(ok))
        for i in range(first + 3, len(rs) - 3):
            if rs[i] <= rs[i - 1] and rs[i] <= rs[i + 1] and rs[first:i].max() > 1.12 * rs[i] \
                    and rs[i:i + 30].max() > 1.4 * rs[i]:
                return float(z[i])
    return float(top - 1.1 * np.ptp(hair[:, :2], axis=0).max())


def fit(body, hair):
    """The skull as an ellipsoid, from the skin points of the body and the points of the hair."""
    skin, hp = body.co, hair.co
    every = np.concatenate([skin, hp])
    top = every[:, 2].max()
    neck = _neck(skin, hp, top, top - every[:, 2].min())
    H = top - neck
    front = skin[skin[:, 2] > neck].mean(0) - hp[hp[:, 2] > neck].mean(0)     # from the hair mass to the face
    front[2] = 0
    front = front / (np.linalg.norm(front) + 1e-12) if np.linalg.norm(front) > 1e-9 else np.array([0, -1.0, 0])
    for axis in ([0, -1.0, 0], [0, 1.0, 0], [1.0, 0, 0], [-1.0, 0, 0]):      # snap to a world axis within 30 degrees
        if front @ np.array(axis) > math.cos(math.radians(30)):
            front = np.array(axis)
    left = np.cross(-front, UP)
    A = np.stack([left / np.linalg.norm(left), -front, UP], 1)

    rng = np.random.default_rng(0)
    pick = lambda P: P[rng.choice(len(P), min(len(P), 6000), replace=False)] @ A
    S = pick(skin[skin[:, 2] > neck + 0.12 * H])
    Hh = pick(hp[hp[:, 2] > neck + 0.35 * H])
    upper = S[S[:, 2] > neck + 0.55 * H]                    # skin above the brow lies on the skull
    cx = np.median(S[:, 0])
    y = np.concatenate([S[:, 1], Hh[:, 1]])
    x = np.array([cx, (np.quantile(y, 0.02) + np.quantile(y, 0.98)) * 0.5, neck + 0.62 * H, 0.30 * H, 0.38 * H, 0.36 * H])
    cap = Hh[:, 2] > x[2] + 0.3 * x[5]
    m = 0.33 * H                                            # a fixed scale, so residuals do not shrink with the skull

    def residual(x):
        c, r = x[:3], np.abs(x[3:]) + 1e-9
        n_up = np.linalg.norm((upper - c) / r, axis=1)
        n_s = np.linalg.norm((S - c) / r, axis=1)
        n_h = np.linalg.norm((Hh - c) / r, axis=1)
        w = 0.25 * math.sqrt(max(len(upper), 50))
        return np.concatenate([
            np.where(n_up < 1.03, n_up - 1, 0.03 + 0.25 * (n_up - 1.03)) * m,     # ears and brows stick out
            np.minimum(n_s - 0.98, 0) * m * 3.0,                                  # skin is never inside the skull
            np.minimum(n_h - 1.0, 0) * m * 2.0,                                   # nor is hair
            np.minimum(n_h[cap] - 1.06, 0) * m * 2.0,                             # which has some thickness on top
            np.clip(n_h[cap] - 1.25, 0, 0.12) * m * 0.35,                         # but the skull fills the cap of hair
            [(r[1] / r[0] - 1.25) * m * w, (r[2] / r[0] - 1.22) * m * w, (c[0] - cx) * w * 2.0]])   # human proportions

    f = residual(x)
    cost, lam = f @ f, 1e-2
    for _ in range(60):                                     # Levenberg-Marquardt
        J = np.stack([(residual(x + np.eye(6)[k] * 1e-4 * H) - f) / (1e-4 * H) for k in range(6)], 1)
        Hm = J.T @ J
        step = np.linalg.solve(Hm + lam * np.diag(np.diag(Hm) + 1e-12), -J.T @ f)
        fn = residual(x + step)
        if fn @ fn < cost:
            x, f, cost, lam = x + step, fn, fn @ fn, lam * 0.4
            if np.linalg.norm(step) < 1e-6 * H:
                break
        else:
            lam *= 4
    return Skull(x[:3] @ A.T, np.abs(x[3:]), A)


def _nearest(U, source, query):
    """For each query cell: the angle to the nearest source cell, and that cell's flat index."""
    ang = np.full(U.shape[:2], math.pi)
    idx = np.zeros(U.shape[:2], int)
    src = np.flatnonzero(source)
    if len(src) == 0 or not query.any():
        return ang, idx
    kd = KDTree(len(src))
    for k, p in enumerate(U.reshape(-1, 3)[src]):
        kd.insert(Vector(p), k)
    kd.balance()
    found = [kd.find(Vector(q)) for q in U[query]]
    ang[query] = 2 * np.arcsin(np.clip(np.array([f[2] for f in found]) / 2, 0, 1))
    idx[query] = src[np.array([f[1] for f in found], int)]
    return ang, idx


def shape(skull, body, hair, front, nape, gap=0.08, band=0.30):
    """Fill the scalp grids of the skull from rays cast out of its centre.

    gap   hair starting within this many skull radii of the skin lies on the scalp
    band  width in radians over which a rebuilt scalp rises from the ellipsoid to the skin
    """
    AZ, EL = grid_angles()
    U = directions(AZ, EL)
    W = skull.from_unit(U) - skull.c
    L = np.linalg.norm(W, axis=-1)
    D = W / L[..., None]
    body_bvh, hair_bvh = body.bvh(), hair.bvh()
    c, far = Vector(skull.c), 4.0 * float(skull.r.max())
    rb = np.full(AZ.shape, np.nan)                          # the skin, in skull radii
    rh = np.full(AZ.shape, np.nan)                          # the first hair surface
    within = np.zeros(AZ.shape, bool)                       # that surface is met from inside the hair: nothing lies under it
    on = np.zeros(AZ.shape, bool)                           # hair starts at the skin
    for j in range(NE):
        for i in range(NA):
            d, reach = Vector(D[j, i]), gap * L[j, i]
            hit = hair_bvh.ray_cast(c, d, far)
            if hit[0] is not None:
                rh[j, i], within[j, i] = hit[3] / L[j, i], hit[1].dot(d) > 0
            hit = body_bvh.ray_cast(c, d, far)
            if hit[0] is not None:
                rb[j, i] = hit[3] / L[j, i]
                first = hair_bvh.ray_cast(c + d * (hit[3] - reach), d, far)      # looking out from just under the skin:
                on[j, i] = first[0] is not None and (first[1].dot(d) > 0 or first[3] < 2 * reach)   # in the hair already, or about to be
    skin = ~np.isnan(rb) & (rb < 1.45) & ~(within & (rh < rb))   # the head's own skin: the face, or a whole head under the hair
    covered = skin & on & (rb < 1.15)                       # hair lying on that skin (not on an ear)
    shell = ~np.isnan(rh) & ~skin & (rh < 1.75)             # hair with nothing under it: fused to the head
    skull.real = bool(covered.sum() > shell.sum())

    # a rebuilt scalp: the ellipsoid deep under the hair, joining the skin towards the edge of the hair
    d_skin, near = _nearest(U, skin, shell)
    t = np.clip(d_skin / band, 0, 1)
    w = t * t * (3 - 2 * t)
    edge = np.minimum(np.clip(rb.ravel()[near], 0.85, 1.3) * 0.997, np.nan_to_num(rh, nan=1.0))
    inner = np.minimum(1.0, np.nan_to_num(rh, nan=1.0) * 0.97)
    R = np.ones(AZ.shape)
    R[shell] = (edge * (1 - w) + inner * w)[shell]
    R[skin] = rb[skin] * 1.004                              # just over the skin, so the scalp can shade the roots
    skull.R = R
    skull.Z = ((covered | shell) & (EL > hairline(AZ, front, nape))).astype(float)
    return skull


def sample_roots(skull, count, rng):
    """About count points spread evenly over the part of the scalp that grows hair (no two closer
    than the spacing an even spread would give). Returns world points, their outward directions and
    that spacing."""
    AZ, EL = grid_angles()
    P = skull.from_unit(directions(AZ, EL) * skull.R[..., None])
    area = np.linalg.norm(np.cross(np.roll(P, -1, axis=1) - P, np.concatenate([P[1:], P[-1:]]) - P), axis=-1)
    weight = (area * (skull.Z > 0.5)).ravel()
    if weight.sum() <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), 0.0
    spacing = 0.75 * math.sqrt(weight.sum() / count)
    cells = rng.choice(len(weight), size=count * 8, p=weight / weight.sum())
    az = AZ.ravel()[cells] + rng.uniform(-0.5, 0.5, len(cells)) * 2 * math.pi / NA
    el = EL.ravel()[cells] + rng.uniform(-0.5, 0.5, len(cells)) * math.pi / NE
    U = directions(az, el)
    pts = skull.from_unit(U * _bilinear(skull.R, az, el)[:, None])
    taken, keep = {}, []
    for k, p in enumerate(pts):                             # dart throwing on a hash grid
        cell = tuple(np.floor(p / spacing).astype(int))
        near = (taken.get((cell[0] + a, cell[1] + b, cell[2] + d)) for a in (-1, 0, 1) for b in (-1, 0, 1) for d in (-1, 0, 1))
        if all(q is None or np.linalg.norm(pts[q] - p) >= spacing for q in near):
            taken[cell] = k
            keep.append(k)
            if len(keep) >= count:
                break
    out = skull.from_unit(U[keep] * 2.0) - skull.c
    return pts[keep], out / np.linalg.norm(out, axis=1, keepdims=True), spacing


def mesh_data(skull):
    """The scalp grid as a mesh in the skull frame: vertices, quads, the root weight per vertex and a
    seamless UV per vertex (a stereographic projection centred on the crown, which keeps neighbours
    together everywhere hair roots; Blender's hair nodes look up guides through it)."""
    AZ, EL = grid_angles()
    V = (directions(AZ, EL) * skull.R[..., None]).reshape(-1, 3)
    j, i = np.meshgrid(np.arange(NE - 1), np.arange(NA), indexing='ij')
    i2 = (i + 1) % NA
    F = np.stack([j * NA + i, j * NA + i2, (j + 1) * NA + i2, (j + 1) * NA + i], -1).reshape(-1, 4)
    weight = _blur(skull.Z, 2).ravel()
    q = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    uv = 0.5 + 0.12 * q[:, :2] / np.maximum(1.0 + q[:, 2:3], 0.05)
    return V, F[weight[F].max(1) > 0], weight, uv           # only the part where hair roots
