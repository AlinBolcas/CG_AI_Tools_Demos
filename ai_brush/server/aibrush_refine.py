"""aibrush_refine.py - Hi3D refinement runs for the AI Brush, on an NVIDIA GPU or a Mac's Apple GPU.

    python aibrush_refine.py <jobs.json>

Loads the pipeline once (with CUDA the models stay in RAM and only the model a stage needs sits on the 12 GB card;
on a Mac every model sits on the GPU, which shares the machine's memory), runs every job and writes into
<jobs.json folder>/<job name>/:
  <name>_raw.ply     the mesh as Hi3D returns it (its own centred, unit-radius frame)
  <name>_world.ply   the same mesh put back on the input mesh: view rotation undone, scale and offset fitted
  <name>.json        timings per stage, GPU memory (CUDA: the stage's peak; Mac: Metal's allocation after the
                     stage), voxels, faces, the fit and its residual

A job: name, mesh, image (paths relative to jobs.json), mode (full | start | region), resolution (512 | 1024 |
1536), steps, sampler (heun | euler), seed, start (structure grid 64 | 128 | 192, for start and region),
region {center: [x, y, z], radius: r} in mesh units, view (3x3 rows: world to the picture's camera, which looks
down -Z with Y up, Hi3D's front), budget (scales the release's voxel budgets).
"""

import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # an op the Apple GPU lacks runs on the CPU, with a warning
import numpy as np
import torch
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent
for rel in ("Hi3Dv1.0", "../third_party/Hi3Dv1.0"):  # the Hi3D release beside server/ or in ../third_party
    sys.path.insert(0, str((HERE.parent / rel).resolve()))
sys.path.insert(0, str(HERE))
import aibrush_compat  # noqa: E402

aibrush_compat.install()
from sparc3d import Sparc3DPipeline  # noqa: E402
import sparc3d.pipelines.sparc3d_pipeline as sp  # noqa: E402
from sparc3d.ops import MeshVoxelizer  # noqa: E402
from sparc3d.schedulers import FlowMatchEulerScheduler, FlowMatchHeunScheduler  # noqa: E402

GPU = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps")  # the GPU, either kind
SWAP = GPU.type == "cuda"  # move models on and off the card; a Mac keeps them all on the GPU
VOX = GPU if SWAP else torch.device("cpu")  # the voxelizer's packed integer ops: CPU on a Mac
BUDGETS = dict(zip(sp.STRUCTURE_RESOLUTIONS, sp.PASS_BUDGETS))


def gb(x):
    return round(x / 1024 ** 3, 2)


def sync():
    (torch.cuda.synchronize if SWAP else torch.mps.synchronize)()


def reset_peak():
    if SWAP:
        torch.cuda.reset_peak_memory_stats()


def peak_gb():
    return gb(torch.cuda.max_memory_allocated() if SWAP else torch.mps.driver_allocated_memory())


def empty_cache():
    (torch.cuda.empty_cache if SWAP else torch.mps.empty_cache)()


def gpu_name():
    if SWAP:
        return torch.cuda.get_device_name(0)
    return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()


def lean_load_transformer(root, artifact_name):
    """Build a transformer straight from its weight file. The release builds it in full precision first, about
    11 GB in passing per model, which pages a 32 GB machine once the other model is loaded (seen 20 Nov)."""
    from safetensors.torch import load_file
    from sparc3d.models.transformers.config import Sparc3DTransformerConfig
    from sparc3d.models.transformers.sparc3d_transformer import Sparc3DTransformer
    from sparc3d.nn.rope import RotaryPositionEmbedder
    art = Path(root) / artifact_name
    cfg = Sparc3DTransformerConfig.from_dict(json.loads((art / "config.json").read_text()))
    with torch.inference_mode(False), torch.device("meta"):
        model = Sparc3DTransformer(cfg)
    want = {n: p.dtype for n, p in model.named_parameters()}  # the release's mixed precision
    with torch.inference_mode(False):
        model.load_state_dict(load_file(str(art / "model.safetensors"), device="cpu"), strict=True, assign=True)
        for n, p in model.named_parameters():
            if p.dtype != want[n]:
                p.data = p.data.to(want[n])
        for m in model.modules():  # the one buffer the file does not hold
            if isinstance(m, RotaryPositionEmbedder):
                m.freqs = 1.0 / (10000 ** (torch.arange(m.freq_dim, dtype=torch.float32) / m.freq_dim))
    return model.eval()


import sparc3d.pipelines.loader as sp_loader  # noqa: E402
sp_loader.load_transformer = lean_load_transformer


def model_root(snap):
    """The cached snapshot, or where its files are links into the cache (Mac, Linux) a folder of hard links to them
    beside it: the release refuses any symlink but its required files (official issue 3)."""
    if not any(p.is_symlink() for p in snap.rglob("*")):
        return snap  # Windows copies the files
    out = Path.home() / ".cache" / "aibrush" / "Hi3Dv1.0" / snap.name
    for p in snap.rglob("*"):
        dst = out / p.relative_to(snap)
        if p.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(p.resolve(), dst)  # same disk: no copy
    return out


class Runner:
    """The pipeline with one model on the GPU at a time, and a log of every stage."""

    def __init__(self):
        t = time.time()
        from huggingface_hub import snapshot_download
        # Load from the cached snapshot folder: as a hub id the release expects transformer_1024 to be absent until
        # first use and refuses the cache's links to it.
        self.root = model_root(Path(snapshot_download("hi3d-official/Hi3Dv1.0", local_files_only=True)))
        self.pipe = Sparc3DPipeline.from_pretrained(str(self.root), local_files_only=True)
        self.pipe._device = GPU  # tensors go to the GPU; modules move in the hooks below
        self.sched_cfg = self._scheduler_config()
        self.log = []
        self._hook()
        # Load the 1024 transformer now, outside inference mode: loaded lazily inside a run, its weights become
        # inference tensors that break once they move between the CPU and the GPU.
        _ = self.pipe.transformer_1024
        print(f"[refine] pipeline loaded on CPU in {time.time() - t:.1f}s")  # debug

    def _scheduler_config(self):
        cfg = json.loads((self.root / "scheduler" / "scheduler_config.json").read_text())
        cfg.pop("_class_name", None)
        return cfg

    def _place(self, *on_gpu):
        """Move the named modules to the GPU and every other model to the CPU."""
        p = self.pipe
        mods = {"t512": p.transformer_512, "vae": p.vae, "cond": p.conditioner_module}
        if p._transformer_1024 is not None:
            mods["t1024"] = p._transformer_1024
        if not SWAP:  # a Mac: every model on the GPU but the decoder, which runs on the CPU (see _decode)
            on_gpu = tuple(k for k in mods if k != "vae")
        with torch.inference_mode(False), torch.no_grad():  # weights must not become inference tensors
            for k, m in mods.items():
                if k not in on_gpu:
                    m.to("cpu")
            empty_cache()
            for k in on_gpu:
                mods[k].to(GPU)

    def _stage(self, name, fn, *a, **kw):
        sync()
        reset_peak()
        t = time.time()
        out = fn(*a, **kw)
        sync()
        self.log.append({"stage": name, "seconds": round(time.time() - t, 2), "peak_gb": peak_gb()})
        return out

    def _hook(self):
        p = self.pipe
        cond, sample, decode, extract, vox, post = (p.conditioner, p._sample_latents, p._decode_latents,
                                                    p._extract_mesh, p._adaptive_voxelize, p._postprocess_mesh)

        class Cond:  # the pipeline calls self.conditioner(image)
            def __call__(_, image):
                self._place("cond")
                return self._stage("encode picture", cond, image)
        p.conditioner_module = cond
        p.conditioner = Cond()

        def _sample(transformer, condition, coords, structure, *a, **kw):
            self._place("t512" if structure == 64 else "t1024")
            self.log.append({"stage": f"voxels {structure}", "count": int(coords.shape[0])})
            return self._stage(f"generate {structure}", sample, transformer, condition, coords, structure, *a, **kw)

        def _decode(latents, structure):
            self._place("vae")
            if not SWAP:  # the decoder on the Apple GPU gave NaN and a GPU fault (22 Nov); on the CPU 9 s at 512
                latents = types.SimpleNamespace(coords=latents.coords.cpu(), feats=latents.feats.cpu())
            return self._stage(f"decode {structure}", decode, latents, structure)

        def _extract(decoded):
            m = self._stage("extract", extract, decoded)
            self.log.append({"stage": "extracted faces", "count": int(len(m.faces))})
            return m

        def _vox(mesh, structure, budget):
            return self._stage(f"voxelize {structure}", vox, mesh, structure, int(budget * self.budget_scale))

        def _post(mesh, target_face_count):
            self.pre_post = mesh  # the mesh before the release re-centres it, kept for the fit
            return self._stage("simplify", post, mesh, target_face_count=target_face_count)

        p._sample_latents, p._decode_latents, p._extract_mesh = _sample, _decode, _extract
        p._adaptive_voxelize, p._postprocess_mesh = _vox, _post
        # The lazy 1024 transformer moves itself to the pipeline device on first use: keep it on the CPU until needed.
        orig = sp.Sparc3DPipeline.transformer_1024.fget

        def t1024(pipe):
            dev, pipe._device = pipe._device, torch.device("cpu")
            try:
                return orig(pipe)
            finally:
                pipe._device = dev
        sp.Sparc3DPipeline.transformer_1024 = property(t1024)

    def run(self, job, base):
        self.log, self.budget_scale = [], float(job.get("budget", 1.0))
        p = self.pipe
        p.scheduler = (FlowMatchEulerScheduler if job.get("sampler") == "euler" else FlowMatchHeunScheduler)(
            **self.sched_cfg)
        mesh = trimesh.load(base / job["mesh"], force="mesh", process=False)
        R = np.array(job.get("view", np.eye(3)), dtype=np.float64)
        rot = trimesh.Trimesh(np.asarray(mesh.vertices) @ R.T, np.asarray(mesh.faces), process=False)
        image = Image.open(base / job["image"])
        res, steps, seed = int(job.get("resolution", 1024)), int(job.get("steps", 25)), int(job.get("seed", 0))
        mode = job.get("mode", "full")
        reset_peak()
        t0 = time.time()
        if mode == "full":
            out = p(image, rot, resolution=res, num_inference_steps=steps, seed=seed)
        else:
            start = int(job.get("start", 128))
            if mode == "start":
                coords = p._adaptive_voxelize(rot, start, BUDGETS[start])
            else:  # region: the voxels of the whole mesh inside the sphere, on the same grid as the whole object
                v = torch.tensor(rot.vertices, dtype=torch.float32, device=VOX)
                f = torch.tensor(rot.faces, dtype=torch.int32, device=VOX)
                vx = MeshVoxelizer(v, f, resolution=start)
                coords = vx.voxelize()["voxel_coords"].to(torch.int32).long()
                c = vx.vertex_to_voxel(torch.tensor(np.asarray(job["region"]["center"]) @ R.T, dtype=torch.float32,
                                                    device=VOX)[None])[0]
                r = float(job["region"]["radius"]) * float(vx.scale)
                keep = ((coords.float() + 0.5 - c).norm(dim=1) <= r)
                self.log.append({"stage": "region", "kept": int(keep.sum()), "of": int(len(coords))})
                coords = coords[keep]
            out = p.refine_voxels(image, coords.int().cpu(), structure_resolution=start, resolution=res,
                                  num_inference_steps=steps, seed=seed)
        total = time.time() - t0
        peak = max([s.get("peak_gb", 0) for s in self.log] + [0])
        name = job["name"]
        folder = base / name
        folder.mkdir(parents=True, exist_ok=True)
        out.mesh.export(folder / f"{name}_raw.ply")
        world, fit = fit_back(out.mesh, mesh, R, job)
        world.export(folder / f"{name}_world.ply")
        info = {"job": job, "seconds": round(total, 1), "peak_gb_total": peak, "faces": int(len(out.mesh.faces)),
                "stages": self.log, "fit": fit, "gpu": gpu_name()}
        (folder / f"{name}.json").write_text(json.dumps(info, indent=2))
        print(f"[refine] {name}: {total:.1f}s, peak {peak} GB, {len(out.mesh.faces)} faces, "
              f"residual {fit['median_rel']:.4f}")  # debug
        return info


def fit_back(raw, src, R, job, iters=40):
    """Undo the view rotation, then fit a uniform scale and an offset onto the input surface (trimmed ICP)."""
    from scipy.spatial import cKDTree
    v = np.asarray(raw.vertices, dtype=np.float64) @ R  # back to world orientation
    tgt_mesh = src
    if job.get("mode") == "region":  # match against the input around the region only
        c, r = np.asarray(job["region"]["center"]), float(job["region"]["radius"]) * 1.25
        keep = np.linalg.norm(src.triangles_center - c, axis=1) <= r
        tgt_mesh = src.submesh([np.nonzero(keep)[0]], append=True)
    tgt = trimesh.sample.sample_surface(tgt_mesh, 300_000, seed=0)[0]
    tree = cKDTree(tgt)
    rng = np.random.default_rng(0)
    p = v[rng.choice(len(v), min(len(v), 120_000), replace=False)]
    lo, hi, tlo, thi = p.min(0), p.max(0), tgt.min(0), tgt.max(0)
    s = np.linalg.norm(thi - tlo) / np.linalg.norm(hi - lo)  # start from the bounding boxes
    t = (tlo + thi) / 2 - s * (lo + hi) / 2
    for _ in range(iters):
        q_d, q_i = tree.query(s * p + t)
        keep = q_d <= np.quantile(q_d, 0.8)  # trim: hidden sides and crop edges are not the input
        a, b = p[keep], tgt[q_i[keep]]
        am, bm = a.mean(0), b.mean(0)
        s = ((a - am) * (b - bm)).sum() / ((a - am) ** 2).sum()
        t = bm - s * am
    d, _ = tree.query(s * p + t)
    diag = float(np.linalg.norm(thi - tlo))
    world = trimesh.Trimesh(s * v + t, np.asarray(raw.faces), process=False)
    return world, {"scale": float(s), "offset": t.tolist(), "median_rel": float(np.median(d) / diag),
                   "p90_rel": float(np.quantile(d, 0.9) / diag), "diag": diag}


def main():
    jobs_path = Path(sys.argv[1]).resolve()
    spec = json.loads(jobs_path.read_text())
    runner = Runner()
    results = []
    for job in spec["jobs"]:
        try:
            results.append(runner.run(job, jobs_path.parent))
        except Exception as e:  # one failed job must not stop the batch; the error is the result
            import traceback
            traceback.print_exc()
            results.append({"job": job, "error": f"{type(e).__name__}: {e}"})
            empty_cache()
        (jobs_path.parent / "summary.json").write_text(json.dumps(results, indent=2))
    print("[refine] batch done")  # debug


if __name__ == "__main__":
    main()
