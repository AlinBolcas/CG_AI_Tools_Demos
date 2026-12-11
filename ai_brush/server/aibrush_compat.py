"""aibrush_compat.py - run Hi3D v1.0 where its pinned kernels do not reach: an RTX 5070 on Windows (Blackwell), and
Apple GPUs (MPS).

The release calls flash-attn, a Triton voxelizer and spconv directly, with no fallback. install() puts plain
PyTorch stand-ins in their place before the pipeline is built:

- flash_attn: the two variable-length functions the release uses, on torch's scaled_dot_product_attention
  (off CUDA in pieces, since the Apple GPU path holds the whole score matrix).
- the mesh voxelizer: the same triangle/voxel overlap test as the Triton kernel (bounding box, plane and nine
  edge axes, voxel x covering [x, x + 1]), vectorised in torch.
- without CUDA only: spconv's submanifold convolution (same weight layout, neighbours found by sorted keys, one
  gathered GEMM per block of rows) and the shrink-to-fit voxelization without its CUDA-only guard.

With CUDA, spconv stays the official build; check_spconv() says whether it runs on the card. check_subm_conv()
checks the stand-in against a dense convolution.
"""

import sys
import types

import torch
import torch.nn.functional as F

SCORES = 1 << 28  # attention scores per SDPA call off CUDA (1 GB in fp32)


# ---------- flash-attn stand-in ----------

def _sdpa(q, k, v, scale):
    """q [B, Lq, H, D], k/v [B, Lk, H, D] -> [B, Lq, H, D]; off CUDA split so the score matrix stays bounded."""
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    B, H, Lq, Lk = q.shape[0], q.shape[1], q.shape[2], k.shape[2]
    if q.device.type == "mps" and Lk > 32768 and q.dtype == torch.float16:  # the Apple half GEMM limit, as in the conv
        return _sdpa(q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(),
                     scale).to(torch.float16)
    if q.device.type == "cuda" or B * H * Lq * Lk <= SCORES:
        return F.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2)
    if B > 1:  # many short windows: split the windows
        n = max(1, SCORES // (H * Lq * Lk))
        out = torch.cat([F.scaled_dot_product_attention(q[i:i + n], k[i:i + n], v[i:i + n], scale=scale)
                         for i in range(0, B, n)])
    else:  # one long sequence: split the queries
        n = max(1, SCORES // (H * Lk))
        out = torch.cat([F.scaled_dot_product_attention(q[:, :, i:i + n], k, v, scale=scale)
                         for i in range(0, Lq, n)], 2)
    return out.transpose(1, 2)


def _varlen(q, k, v, cu_q, cu_k, scale):
    """Variable-length attention over packed rows; q [Nq, H, D], k/v [Nk, H, D]."""
    lq = (cu_q[1:] - cu_q[:-1]).tolist()
    lk = (cu_k[1:] - cu_k[:-1]).tolist()
    H, D = q.shape[1], q.shape[2]
    if len(lq) == 1:
        return _sdpa(q[None], k[None], v[None], scale)[0]
    if len(set(lq)) == 1 and len(set(lk)) == 1:  # fixed windows (the decoder's 48-point patches)
        B = len(lq)
        return _sdpa(q.reshape(B, lq[0], H, D), k.reshape(B, lk[0], H, D), v.reshape(B, lk[0], H, D),
                     scale).reshape(-1, H, D)
    out = torch.empty_like(q)  # uneven lengths: rare here, one call per sequence
    for i in range(len(lq)):
        a, b = int(cu_q[i]), int(cu_q[i + 1])
        c, d = int(cu_k[i]), int(cu_k[i + 1])
        out[a:b] = _sdpa(q[None, a:b], k[None, c:d], v[None, c:d], scale)[0]
    return out


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None, dropout_p=0.0, softmax_scale=None,
                                     causal=False, **_):
    assert not causal, "causal attention is not used by Hi3D"
    return _varlen(qkv[:, 0], qkv[:, 1], qkv[:, 2], cu_seqlens, cu_seqlens, softmax_scale)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
                                    dropout_p=0.0, softmax_scale=None, causal=False, **_):
    assert not causal, "causal attention is not used by Hi3D"
    return _varlen(q, kv[:, 0], kv[:, 1], cu_seqlens_q, cu_seqlens_k, softmax_scale)


# ---------- Triton voxelizer stand-in ----------

def _axis_ok(p0, p1, p2, ax, ay, az):
    lo = torch.minimum(torch.minimum(p0, p1), p2)
    hi = torch.maximum(torch.maximum(p0, p1), p2)
    r = 0.5 * (ax.abs() + ay.abs() + az.abs())
    return (lo <= r) & (hi >= -r)


def _overlaps(v0, v1, v2):
    """Triangle (relative to the voxel centre) against the unit voxel; inputs [N, 3]."""
    ok = torch.ones(v0.shape[0], dtype=torch.bool, device=v0.device)
    for i in range(3):  # bounding boxes
        ok &= (torch.minimum(torch.minimum(v0[:, i], v1[:, i]), v2[:, i]) <= 0.5)
        ok &= (torch.maximum(torch.maximum(v0[:, i], v1[:, i]), v2[:, i]) >= -0.5)
    e = (v1 - v0, v2 - v1, v0 - v2)
    for ed in e:  # the nine edge x axis tests
        ex, ey, ez = ed[:, 0], ed[:, 1], ed[:, 2]
        z = torch.zeros_like(ex)
        for ax, ay, az in ((z, -ez, ey), (ez, z, -ex), (-ey, ex, z)):
            p0 = v0[:, 0] * ax + v0[:, 1] * ay + v0[:, 2] * az
            p1 = v1[:, 0] * ax + v1[:, 1] * ay + v1[:, 2] * az
            p2 = v2[:, 0] * ax + v2[:, 1] * ay + v2[:, 2] * az
            ok &= _axis_ok(p0, p1, p2, ax, ay, az)
    n = torch.cross(e[0], v2 - v0, dim=1)  # the triangle's plane
    d = (n * v0).sum(1)
    ok &= d.abs() <= 0.5 * n.abs().sum(1)
    return ok


def coarse_voxelize(vertices, faces, resolution, chunk=1_500_000):
    """Occupied voxels of a mesh already in voxel space; returns the release's five outputs (coords packed 11 bits per axis)."""
    tri = vertices[faces.long()]  # [F, 3, 3]
    lo = tri.min(1).values.floor().clamp(0, resolution - 1).long()
    hi = tri.max(1).values.floor().clamp(0, resolution - 1).long()
    size = hi - lo + 1
    count = size.prod(1)
    keys = []
    face_ids = torch.arange(tri.shape[0], device=tri.device)
    start = 0
    while start < tri.shape[0]:  # chunk faces so the candidate list stays bounded
        csum = count[start:].cumsum(0)
        stop = start + max(1, int(torch.searchsorted(csum, torch.tensor(chunk, device=csum.device))))
        stop = min(stop, tri.shape[0])
        f = face_ids[start:stop].repeat_interleave(count[start:stop])
        first = torch.cumsum(count[start:stop], 0) - count[start:stop]
        local = torch.arange(f.shape[0], device=f.device) - first.repeat_interleave(count[start:stop])
        sx, sy = size[f, 0], size[f, 1]
        vox = lo[f] + torch.stack((local % sx, (local // sx) % sy, local // (sx * sy)), 1)
        c = vox.float() + 0.5
        t = tri[f]
        hit = _overlaps(t[:, 0] - c, t[:, 1] - c, t[:, 2] - c)
        v = vox[hit]
        keys.append(v[:, 0] | (v[:, 1] << 11) | (v[:, 2] << 22))
        start = stop
    enc = torch.unique(torch.cat(keys)) if keys else torch.zeros(0, dtype=torch.long, device=vertices.device)
    empty = torch.zeros(0, dtype=torch.int32, device=vertices.device)
    return enc, empty, empty, empty, empty


def _voxelizer_init(self, vertices, faces, resolution, eps=1e-6, *, pad=None, shift=None):
    """MeshVoxelizer.__init__ as released, without its CUDA-only check (the voxelizer stand-in runs anywhere)."""
    from sparc3d.ops import voxelize as vz
    self.resolution, self.pad, self.eps = int(resolution), int(vz.DEFAULT_PAD if pad is None else pad), float(eps)
    if not 1 <= self.resolution <= vz.MAX_RESOLUTION:
        raise ValueError(f"resolution must be in [1, {vz.MAX_RESOLUTION}], got {self.resolution}")
    self.faces, self.original_vertices = faces, vertices
    self.vertices_min, self.vertices_max = vertices.min(dim=0)[0], vertices.max(dim=0)[0]
    self.expanded_min, self.expanded_max = self.vertices_min - self.eps, self.vertices_max + self.eps
    self.center = (self.expanded_min + self.expanded_max) / 2.0
    max_range = (self.expanded_max - self.expanded_min).max()
    self.scale = (self.resolution - self.pad * 2 - 2 * self.eps) / max_range
    self.shift = self._normalize_shift(shift)
    self.norm_vertices = self.vertex_to_voxel()


def adaptive_vox(mesh, resolution=64, target_num=80000, device="cuda"):
    """The release's shrink-to-fit voxelization (scale down 5% until the voxels fit the budget) without its
    CUDA-only guard: voxels found on the CPU, returned on `device`."""
    import warnings
    from sparc3d.ops.voxelize import MIN_RESOLUTION, MeshVoxelizer
    if not hasattr(mesh, "faces"):  # a trimesh.Scene
        mesh = mesh.dump(concatenate=True)
    v = torch.tensor(mesh.vertices, dtype=torch.float32)
    f = torch.tensor(mesh.faces, dtype=torch.int32)
    scale = 1.0
    while True:
        cur = int(resolution * scale)
        if cur < MIN_RESOLUTION:
            raise ValueError(f"target_num={target_num} is unreachable for this mesh (grid shrank to {cur})")
        coords = MeshVoxelizer(v, f, resolution=cur).voxelize()["voxel_coords"].to(torch.int32)
        if coords.shape[0] <= target_num:
            break
        scale *= 0.95
    if cur != resolution:
        warnings.warn(f"adaptive_vox settled at resolution {cur} instead of {resolution}", stacklevel=2)
    return coords.to(device)


# ---------- spconv stand-in (no CUDA) ----------

class SparseConvTensor:
    """The part of spconv's sparse tensor the release uses: features, [batch, x, y, z] indices and a cache shared by
    every tensor on the same coordinates."""

    def __init__(self, features, indices, spatial_shape, batch_size, indice_dict=None, **_):
        self.features, self.indices = features, indices
        self.spatial_shape, self.batch_size = list(spatial_shape), batch_size
        self.indice_dict = {} if indice_dict is None else indice_dict

    def replace_feature(self, features):
        return SparseConvTensor(features, self.indices, self.spatial_shape, self.batch_size, self.indice_dict)

    def find_indice_pair(self, key):
        return self.indice_dict.get(key)


def neighbour_table(indices, k=3):
    """[N, k^3] row of each voxel's neighbour at every kernel offset (x, y, z row-major), N where there is none."""
    c, r = indices.long(), k // 2
    n = c.shape[0]
    span = int(c[:, 1:].max()) + 2 * r + 1  # room for the offsets on both sides: keys never wrap
    q = c[:, 1:] + r
    keys = ((c[:, 0] * span + q[:, 0]) * span + q[:, 1]) * span + q[:, 2]
    sorted_keys, order = torch.sort(keys)
    table = torch.empty((n, k ** 3), dtype=torch.long, device=c.device)
    j = 0
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            for dz in range(-r, r + 1):
                want = keys + (dx * span + dy) * span + dz  # a key is linear in the coordinates
                pos = torch.searchsorted(sorted_keys, want).clamp_(max=n - 1)
                table[:, j] = torch.where(sorted_keys[pos] == want, order[pos], n)
                j += 1
    return table


class SubMConv3d(torch.nn.Module):
    """spconv's submanifold convolution in plain PyTorch, same weight layout [out, kx, ky, kz, in]:
    out[p] = bias + sum_k W[:, k, :] @ in[p + offset_k], as one gathered GEMM per block of rows."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, dilation=1, groups=1,
                 bias=True, indice_key=None, **_):
        super().__init__()
        k = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.in_channels, self.out_channels, self.kernel_size = in_channels, out_channels, (k, k, k)
        self.stride, self.padding, self.dilation, self.output_padding = (1,) * 3, (k // 2,) * 3, (1,) * 3, (0,) * 3
        self.indice_key = indice_key
        self.weight = torch.nn.Parameter(torch.zeros(out_channels, k, k, k, in_channels))
        self.bias = torch.nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        k = self.kernel_size[0]
        table = x.indice_dict.get(("aibrush", k))
        if table is None:
            table = x.indice_dict[("aibrush", k)] = neighbour_table(x.indices, k)
        f = x.features
        # Sums in fp32, as spconv does on NVIDIA: the Apple GPU's half GEMM breaks once the inner size passes 65536
        # (the transformer's output conv sums 27 x 4224 values: max 98 in fp32, 61890 in half, 22 Nov).
        w = self.weight.reshape(self.out_channels, -1).t().float()  # [k^3 * in, out]
        pad = torch.cat((f.float(), f.new_zeros(1, f.shape[1], dtype=torch.float32)))  # row N: the absent neighbour
        rows = max(1, (1 << 27) // (k ** 3 * f.shape[1]))
        out = torch.empty((f.shape[0], self.out_channels), dtype=torch.float32, device=f.device)
        for s in range(0, f.shape[0], rows):
            e = min(s + rows, f.shape[0])
            out[s:e] = pad[table[s:e]].reshape(e - s, -1) @ w
        if self.bias is not None:
            out += self.bias.float()
        return x.replace_feature(out.to(f.dtype))


def _spconv_module():
    import importlib.machinery
    pkg, sub = types.ModuleType("spconv"), types.ModuleType("spconv.pytorch")
    pkg.__spec__ = importlib.machinery.ModuleSpec("spconv", None, is_package=True)
    sub.__spec__ = importlib.machinery.ModuleSpec("spconv.pytorch", None)
    sub.SparseConvTensor, sub.SubMConv3d = SparseConvTensor, SubMConv3d
    sub.ConvAlgo = types.SimpleNamespace(Native=0)
    pkg.pytorch, pkg.__version__ = sub, "aibrush-torch"
    return pkg, sub


# ---------- install ----------

def install():
    """Put the stand-ins in place; call before importing or building the pipeline."""
    import importlib.machinery
    shim = types.ModuleType("flash_attn")
    # A spec without package metadata: transformers finds the module but reads flash-attn 2 as not installed.
    shim.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
    shim.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
    shim.flash_attn_varlen_kvpacked_func = flash_attn_varlen_kvpacked_func
    shim.__version__ = "aibrush-sdpa"
    sys.modules["flash_attn"] = shim
    vox_ops = types.ModuleType("aibrush_voxel_ops")
    vox_ops.coarse_voxelize = coarse_voxelize
    import sparc3d.ops.voxelize as voxelize
    voxelize.load_triton_ops = lambda: vox_ops
    print("[compat] flash-attn -> torch SDPA, Triton voxelizer -> torch")  # debug
    if torch.cuda.is_available():
        return
    sys.modules["spconv"], sys.modules["spconv.pytorch"] = _spconv_module()
    import sparc3d.ops as ops
    import sparc3d.ops.sparse_backend as sparse_backend
    sparse_backend._SPCONV_INT32_BYTE_LIMIT = float("inf")  # its large-input path calls spconv's CUDA ops
    ops.adaptive_vox = voxelize.adaptive_vox = adaptive_vox
    voxelize.MeshVoxelizer.__init__ = _voxelizer_init
    print("[compat] no CUDA: spconv -> torch gather GEMM, voxelizer CUDA guards lifted")  # debug


def check_spconv():
    """One submanifold convolution on the GPU, compared with the same sum done by hand."""
    import spconv.pytorch as spconv
    torch.manual_seed(0)
    coords = torch.unique(torch.randint(0, 16, (400, 3)), dim=0).int()
    coords = torch.cat((torch.zeros(len(coords), 1, dtype=torch.int32), coords), 1).cuda()
    feats = torch.randn(len(coords), 8, device="cuda")
    conv = spconv.SubMConv3d(8, 4, 3, bias=False, indice_key="t").cuda()
    out = conv(spconv.SparseConvTensor(feats, coords, [16, 16, 16], 1)).features
    # Reference: weight [out, kz, ky, kx or k0.., in]; find which axis order matches.
    w = conv.weight.detach()
    lut = {tuple(c[1:].tolist()): i for i, c in enumerate(coords.cpu())}
    best = None
    variants = [(f"{n}{'+' if s > 0 else '-'}", perm, s) for n, perm in (("xyz", (0, 1, 2)), ("zyx", (2, 1, 0)))
                for s in (1, -1)]
    for name, perm, sign in variants:
        ref = torch.zeros_like(out)
        for i, c in enumerate(coords.cpu()):
            p = c[1:].tolist()
            for a in range(3):
                for b in range(3):
                    for g in range(3):
                        d = [sign * (a - 1), sign * (b - 1), sign * (g - 1)]
                        q = (p[0] + d[0], p[1] + d[1], p[2] + d[2])
                        j = lut.get(q)
                        if j is not None:
                            idx = [a, b, g]
                            k = (idx[perm[0]], idx[perm[1]], idx[perm[2]])
                            ref[i] += w[:, k[0], k[1], k[2], :] @ feats[j]
        err = (ref - out).abs().max().item()
        best = (name, err) if best is None or err < best[1] else best
    print(f"[compat] spconv on {torch.cuda.get_device_name(0)}: ok, kernel order {best[0]}, max error {best[1]:.2e}")
    return best


def check_subm_conv(device):
    """The spconv stand-in against a dense 3D convolution, which equals a submanifold one at occupied voxels."""
    torch.manual_seed(0)
    coords = torch.unique(torch.randint(0, 16, (900, 3)), dim=0)
    idx = torch.cat((torch.zeros(len(coords), 1, dtype=torch.long), coords), 1).int()
    feats = torch.randn(len(coords), 8)
    conv = SubMConv3d(8, 5, 3)
    with torch.no_grad():
        conv.weight.normal_()
        conv.bias.normal_()
    out = conv.to(device)(SparseConvTensor(feats.to(device), idx.to(device), [16] * 3, 1)).features.cpu()
    dense = torch.zeros(1, 8, 16, 16, 16)
    dense[0, :, coords[:, 0], coords[:, 1], coords[:, 2]] = feats.t()
    w = conv.weight.detach().cpu().permute(0, 4, 1, 2, 3)  # [out, in, kx, ky, kz]
    ref = F.conv3d(dense, w, conv.bias.detach().cpu(), padding=1)[0][:, coords[:, 0], coords[:, 1], coords[:, 2]].t()
    err = (out - ref).abs().max().item()
    print(f"[compat] submanifold stand-in on {device}: max error {err:.2e} over {len(coords)} voxels")  # debug
    return err
