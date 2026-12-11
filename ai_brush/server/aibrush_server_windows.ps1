# AI Brush: keep Hi3D loaded on this Windows machine for the add-on (127.0.0.1:8765, reached through an SSH tunnel).
$P = if ($env:AIBRUSH_HOME) { $env:AIBRUSH_HOME } else { "$HOME\ai_brush_gpu" }  # env, models, runs
$env:HF_HOME = "$P\models"; $env:HF_HUB_OFFLINE = "1"; $env:PYTHONUNBUFFERED = "1"
$env:TEMP = "$P\cache\tmp"; $env:TMP = $env:TEMP
& "$P\env\Scripts\python.exe" "$PSScriptRoot\aibrush_server.py" 2>&1 | ForEach-Object { "$_" }
