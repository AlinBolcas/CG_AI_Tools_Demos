# AI Brush: fetch the models into the Hugging Face cache under AIBRUSH_HOME (hf_xet: parallel chunked downloads).
$P = if ($env:AIBRUSH_HOME) { $env:AIBRUSH_HOME } else { "$HOME\ai_brush_gpu" }  # env, models, runs
$env:HF_HOME = "$P\models"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"; $env:HF_XET_HIGH_PERFORMANCE = "1"
$env:TEMP = "$P\cache\tmp"; $env:TMP = $env:TEMP
Write-Output ("[{0}] models" -f (Get-Date -Format "HH:mm:ss"))
& "$P\env\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as s; print(s('hi3d-official/Hi3Dv1.0', allow_patterns=['model_index.json','scheduler/*','vae/*','transformer_512/*','transformer_1024/*'])); print(s('facebook/dinov2-large', allow_patterns=['config.json','preprocessor_config.json','model.safetensors'])); print(s('openai/clip-vit-large-patch14', allow_patterns=['config.json','preprocessor_config.json','model.safetensors'])); print('models ok')" 2>&1
Write-Output ("[{0}] done" -f (Get-Date -Format "HH:mm:ss"))
