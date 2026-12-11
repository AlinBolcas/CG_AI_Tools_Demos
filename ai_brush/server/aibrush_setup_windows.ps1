# AI Brush: the Hi3D environment on a Windows NVIDIA machine (tested on an RTX 5070, compute 12.0).
# Official sources only: PyPI, download.pytorch.org and Hugging Face. Started detached; output goes to the .log beside it.
$ErrorActionPreference = "Continue"
$P = if ($env:AIBRUSH_HOME) { $env:AIBRUSH_HOME } else { "$HOME\ai_brush_gpu" }  # env, models, runs
$C = "$P\cache"
New-Item -ItemType Directory -Force -Path "$P\models", "$P\code", "$P\runs", "$C\pip", "$C\tmp" | Out-Null
$env:PIP_CACHE_DIR = "$C\pip"; $env:TEMP = "$C\tmp"; $env:TMP = "$C\tmp"
$env:HF_HOME = "$P\models"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
function Step($name) { Write-Output ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $name) }

Step "venv"
if (-not (Test-Path "$P\env\Scripts\python.exe")) { & py -3.12 -m venv "$P\env" }
$py = "$P\env\Scripts\python.exe"
& $py --version

Step "pip"
& $py -m pip install --upgrade pip --no-warn-script-location 2>&1 | Select-Object -Last 2

Step "torch (CUDA 12.8 build, has kernels for the 5070)"
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 --no-warn-script-location 2>&1 | Select-Object -Last 3

Step "deps"
& $py -m pip install "transformers>=4.46,<5" "safetensors>=0.4.3" "huggingface-hub>=0.28,<1" "numpy>=1.26,<2" "pillow>=10.3" "trimesh>=4.4,<5" "pyfqmr>=0.4" "accelerate>=0.31,<2" scipy spconv-cu126 --no-warn-script-location 2>&1 | Select-Object -Last 4

Step "check gpu"
& $py -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); print('archs', torch.cuda.get_arch_list())" 2>&1

Step "models (Hi3D runtime files, DINOv2-large, CLIP ViT-L/14: safetensors and configs only)"
& $py -c "from huggingface_hub import snapshot_download as s; print(s('hi3d-official/Hi3Dv1.0', allow_patterns=['model_index.json','scheduler/*','vae/*','transformer_512/*','transformer_1024/*'])); print(s('facebook/dinov2-large', allow_patterns=['config.json','preprocessor_config.json','model.safetensors'])); print(s('openai/clip-vit-large-patch14', allow_patterns=['config.json','preprocessor_config.json','model.safetensors']))" 2>&1

Step "done"
