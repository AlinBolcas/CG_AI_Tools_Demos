"""aibrush_selftest.py - check the GPU stack before a run: spconv on this card (the stand-in on a Mac), the
attention and voxelizer stand-ins.

    python aibrush_selftest.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

HERE = Path(__file__).resolve().parent
for rel in ("Hi3Dv1.0", "../third_party/Hi3Dv1.0"):  # the Hi3D release beside server/ or in ../third_party
    sys.path.insert(0, str((HERE.parent / rel).resolve()))
sys.path.insert(0, str(HERE))
import aibrush_compat  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "mps"
print("torch", torch.__version__, DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "Apple GPU")

if DEV == "cuda":  # spconv: one submanifold convolution against the same sum by hand
    name, err = aibrush_compat.check_spconv()
    assert err < 1e-3, f"spconv disagrees with the hand sum ({err})"
else:  # the stand-in against a dense convolution
    err = aibrush_compat.check_subm_conv(DEV)
    assert err < 1e-3, f"the submanifold stand-in disagrees with a dense convolution ({err})"

# attention stand-in against plain softmax attention, both packings
torch.manual_seed(0)
H, D = 4, 32
lens = [48] * 5
cu = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int32, device=DEV)
qkv = torch.randn(sum(lens), 3, H, D, device=DEV, dtype=torch.float16)
out = aibrush_compat.flash_attn_varlen_qkvpacked_func(qkv, cu)
ref = []
for i in range(len(lens)):
    q, k, v = (qkv[cu[i]:cu[i + 1], j].float().transpose(0, 1) for j in range(3))
    ref.append((torch.softmax(q @ k.transpose(1, 2) / D ** 0.5, -1) @ v).transpose(0, 1))
e1 = (out.float() - torch.cat(ref)).abs().max().item()
q = torch.randn(300, H, D, device=DEV, dtype=torch.float16)
kv = torch.randn(77, 2, H, D, device=DEV, dtype=torch.float16)
out2 = aibrush_compat.flash_attn_varlen_kvpacked_func(q, kv, torch.tensor([0, 300], dtype=torch.int32, device=DEV),
                                                      torch.tensor([0, 77], dtype=torch.int32, device=DEV))
ref2 = F.softmax(q.float().transpose(0, 1) @ kv[:, 0].float().permute(1, 2, 0) / D ** 0.5, -1) @ kv[:, 1].float().transpose(0, 1)
e2 = (out2.float() - ref2.transpose(0, 1)).abs().max().item()
print(f"[selftest] attention stand-in: windows {e1:.1e}, cross {e2:.1e}")
assert e1 < 2e-2 and e2 < 2e-2

# voxelizer stand-in: every surface sample's voxel must be found, and nothing far from the surface
sphere = trimesh.creation.icosphere(subdivisions=4, radius=20.0)
v = torch.tensor(sphere.vertices + 32.0, dtype=torch.float32, device=DEV)
f = torch.tensor(sphere.faces, dtype=torch.int32, device=DEV)
enc = aibrush_compat.coarse_voxelize(v, f, 64)[0]
vox = torch.stack((enc & 2047, (enc >> 11) & 2047, (enc >> 22) & 2047), 1).cpu().numpy()
pts = trimesh.sample.sample_surface(sphere, 200_000, seed=0)[0] + 32.0
need = np.unique(np.floor(pts).astype(int), axis=0)
have = {tuple(x) for x in vox}
missing = sum(tuple(x) not in have for x in need)
dist = np.abs(np.linalg.norm(vox + 0.5 - 32.0, axis=1) - 20.0)
print(f"[selftest] voxelizer: {len(vox)} voxels, {missing} sampled voxels missing, farthest {dist.max():.2f} voxels")
assert missing == 0 and dist.max() < 0.9
print("[selftest] all good")
