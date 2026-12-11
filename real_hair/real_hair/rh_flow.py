"""Which way the hair runs at every point of the solid hair: a line per vertex, with no arrow yet.

Three readings of "across the strands", each a small matrix per vertex, are added up and smoothed
over the surface, so strong evidence carries into places that have none:

  grooves   the direction in which the surface normal turns fastest (sculpted locks and strand lines);
  streaks   the direction in which the painted brightness changes fastest (strand lines in the texture);
  gravity   a weak fallback: hair hangs, so across is level.

Parts that are not hair coloured (a hair tie, a clip) say nothing about strands and are left out.
The strand line is the surface direction at right angles to the strongest "across". Which end of
the line is the root is decided later, per strand, from where its path begins and ends.
"""
import numpy as np
from .rh_mesh import unit

LUMA = np.array([0.2126, 0.7152, 0.0722])


def hair_likeness(col):
    """1 where a vertex has the colour of the bulk of the hair, falling to 0 for another material."""
    c = np.clip(col, 1e-4, 1)
    f = np.concatenate([np.log(c @ LUMA)[:, None] * 0.35, (c / c.sum(1, keepdims=True))[:, :2] * 9.0], 1)
    d = np.linalg.norm(f - np.median(f, 0), axis=1)
    return np.exp(-(d / (3.0 * np.median(d) + 0.15)) ** 2)


def _outer(v):
    return np.einsum('ni,nj->nij', v, v)


def lines(hair, grooves=1.0, streaks=1.0, smooth=6):
    """Unit strand direction per vertex of the hair mesh (sign meaningless), and the likeness weight."""
    n, tris = hair.vn, hair.tris
    a, b = hair.edges[:, 0], hair.edges[:, 1]
    like = hair_likeness(hair.col)

    G = np.zeros((len(n), 3, 3))                            # grooves: how the normal changes along each edge
    turn = _outer(n[b] - n[a])
    np.add.at(G, a, turn)
    np.add.at(G, b, turn)

    lum = np.log(np.clip(hair.col, 0, None) @ LUMA + 0.01)  # streaks: gradient of brightness over each triangle
    p0, p1, p2 = (hair.co[tris[:, k]] for k in range(3))
    grad = (lum[tris[:, 0], None] * np.cross(hair.normal, p2 - p1) + lum[tris[:, 1], None] * np.cross(hair.normal, p0 - p2)
            + lum[tris[:, 2], None] * np.cross(hair.normal, p1 - p0)) / (2 * hair.area[:, None] + 1e-20)
    S = np.zeros_like(G)
    stripe = _outer(grad) * hair.area[:, None, None]
    for k in range(3):
        np.add.at(S, tris[:, k], stripe)

    def scaled(T, weight):                                  # each cue on the same footing: typical strength 1
        tr = np.trace(T, axis1=1, axis2=2)
        return T * (weight / (np.median(tr) + 1e-20))
    level = np.cross(n, np.array([0, 0, -1.0]))             # level on the surface: across hanging hair
    T = (scaled(G, grooves) + scaled(S, streaks)) * like[:, None, None] + 0.05 * _outer(level)
    T = hair.smooth(T, smooth)

    P = np.eye(3)[None] - _outer(n)                         # keep only what lies in the surface
    T = P @ T @ P
    across = np.linalg.eigh(T)[1][:, :, 2]
    return unit(np.cross(n, across)), like
