# AI Brush

A sculptor keeps authorship: the AI proposes a surface, the artist decides where it lands, stroke by stroke, on their
own topology, in their own Blender.

![The idea in five steps](images/aibrush_steps.jpg)

1. **Your sculpt and a picture of it**: a clay view, the same view with detail added by an image model, or your own
   concept or paint-over.
2. **Turned to the picture**: the mesh is rotated into the view's frame, so the detail lands where the picture shows it.
3. **Hi3D refines it**: the mesh becomes voxels, a flow model grows a detailed surface guided by the picture, in one to
   three passes (512, 1024, 1536).
4. **Put back exactly**: the result is fitted back onto the sculpt's position and scale.
5. **Painted on**: Blender's Scene Project brush pulls the sculpt's own vertices onto the result, only where you paint.

![Before, the generated target, and after painting the front half](images/aibrush_before_target_after.jpg)

![The brush in use](images/aibrush_brush_demo.gif)

It also works as an iteration pass on generated models: a whole pass at 512 removes the faint stair-step lines a
generated surface can carry, and a close-up pass refines a small part on its own.

## Layout

| Path | What |
|---|---|
| `addon/aibrush_addon.py` | The add-on: Generate Target, Paint with Target, Done, Show Target, Remesh Finer |
| `server/aibrush_server.py` | Keeps Hi3D loaded on a GPU and refines on request (the add-on starts it locally) |
| `server/aibrush_refine.py` | Batch runs from a `jobs.json`, with timings, memory and the fit back |
| `server/aibrush_compat.py` | Plain PyTorch stand-ins where Hi3D's pinned kernels do not reach (Blackwell on Windows, Apple GPUs) |
| `server/aibrush_selftest.py` | Checks the GPU stack before a run |
| `server/aibrush_setup_windows.ps1`, `aibrush_models.ps1`, `aibrush_server_windows.ps1` | Environment, models and server on a Windows NVIDIA machine |
| `tools/` | Test subjects from a blockout or a finished model, the AI-enhanced picture, a close-up crop, voxel pictures, form drift, an end-to-end server check |

## Run it

- Get the Hi3D v1.0 release into `ai_brush/third_party/Hi3Dv1.0` ([github.com/hi3d-official/Hi3Dv1.0](https://github.com/hi3d-official/Hi3Dv1.0));
  the models (about 11 GB with DINOv2 and CLIP) come from Hugging Face on first use.
- A Python 3.12 environment with torch 2.9.1, transformers 4.x, trimesh, scipy, pillow (and spconv on NVIDIA). Point
  `AIBRUSH_PYTHON` at its interpreter, or put it in `ai_brush/env`.
- Open Blender 5.2 with `blender --python ai_brush/addon/aibrush_addon.py`. 3D Viewport sidebar > AI Brush.
- Where: This computer (Apple or NVIDIA GPU, the server starts on first use) or Remote GPU (an NVIDIA machine through
  an SSH tunnel: set `AIBRUSH_SSH_HOST` and start `server/aibrush_server.py` there).
- The AI-enhanced picture is optional and uses the [ArX API](https://arvolve.ai/arx) (`ARX_API_KEY`).

Times we measured: a 1024 target in about 3 minutes on an RTX 5070; the same job about 11 times slower on an Apple
GPU. Paint with the Scene Project brush at minimum distance 0, and give the sculpt enough density (Remesh Finer).

## Limits

- Exploratory. The picture decides the result: a clay view of a stair-stepped model teaches Hi3D the stair-steps.
- 1536 does not fit a 12 GB card without spilling into system memory.
- Spikes can appear at silhouettes.

Powered by [Hi3D 1.0](http://hi3d.ai/) (Hi3D Open License 1.0). Its optional coarse stage is not used: your sculpt is
the coarse mesh.
