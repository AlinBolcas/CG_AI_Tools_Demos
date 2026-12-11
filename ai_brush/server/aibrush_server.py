"""aibrush_server.py - keep Hi3D loaded on a GPU (NVIDIA or Apple) and refine on request, for the add-on.

    python aibrush_server.py [port]     listens on 127.0.0.1:<port>, 8765 by default (a remote GPU: reached through an
                                        SSH tunnel, no open port; locally: the add-on starts it on 18766)

POST /refine with JSON {mesh_ply: base64, image_png: base64, job: {...}} (job keys as in aibrush_refine.py, without
mesh, image and name) answers {world_ply: base64, info: {...}}. GET /health answers {"ok": true, "busy": bool,
"gpu": name}. POST /shutdown ends the server. One request runs at a time; each run is kept in runs/live/<time>/.
"""

import base64
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import aibrush_refine  # loads the release with the stand-ins installed

LIVE = Path(aibrush_refine.HERE).parent.parent / "runs" / "live"
LOCK = threading.Lock()
RUNNER = None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True, "busy": LOCK.locked(), "gpu": aibrush_refine.gpu_name()})
        self._send(404, {"error": "unknown route"})

    def do_POST(self):
        if self.path == "/shutdown":  # the add-on's Stop: frees the GPU memory the models hold
            self._send(200, {"ok": True})
            threading.Thread(target=lambda: (time.sleep(0.2), os._exit(0)), daemon=True).start()
            return
        if self.path != "/refine":
            return self._send(404, {"error": "unknown route"})
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with LOCK:
            name = time.strftime("%Y%m%d_%H%M%S")
            base = LIVE / name
            base.mkdir(parents=True, exist_ok=True)
            (base / "mesh.ply").write_bytes(base64.b64decode(req["mesh_ply"]))
            (base / "picture.png").write_bytes(base64.b64decode(req["image_png"]))
            job = {**req.get("job", {}), "name": "result", "mesh": "mesh.ply", "image": "picture.png"}
            try:
                info = RUNNER.run(job, base)
            except Exception as e:  # the error goes back to Blender as the answer
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            world = (base / "result" / "result_world.ply").read_bytes()
        self._send(200, {"world_ply": base64.b64encode(world).decode(), "info": info})

    def log_message(self, fmt, *args):
        print("[server]", fmt % args)  # debug


if __name__ == "__main__":
    PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    RUNNER = aibrush_refine.Runner()
    print(f"[server] ready on 127.0.0.1:{PORT} ({aibrush_refine.gpu_name()})", flush=True)  # debug
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
